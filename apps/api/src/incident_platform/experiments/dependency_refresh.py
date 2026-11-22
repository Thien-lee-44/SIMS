"""Explicit new-capability source closure; legacy common/role producers do not opt in."""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.experiments.source_tool_profile import state_source_profile
from incident_platform.experiments.state_tool_application import (
    StateSourcesFactory,
    StateToolSources,
)
from incident_platform.persistence.dependency_refresh_history import RefreshHistory
from incident_platform.persistence.dependency_refresh_records import (
    DependencySelection,
    RefreshCompleted,
    RefreshInterrupted,
    RefreshObserved,
    RefreshReserved,
)
from incident_platform.persistence.dependency_refresh_store import DependencyRefreshStore, same
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.loader import dump_incident_state, parse_incident_state


@dataclass(frozen=True)
class DependencyRefreshResult:
    history: RefreshHistory
    current_view: VerifiedObservationView | None
    owned_production_count: int
    # Receipt recovery proves completed production, not timing or all internal source reads.
    verification_read_count: None = None
    verification_read_availability: str = "not_instrumented"


def phase_identity(refresh_id: str, ordinal: int, kind: str) -> str:
    return "refresh-" + sha256(f"{refresh_id}/{ordinal}/{kind}".encode()).hexdigest()


class DependencyRefreshKernel:
    def __init__(self, store: DependencyRefreshStore, *, sources: StateSourcesFactory,
                 clock: Callable[[], str], monotonic: Callable[[], float] = time.monotonic) -> None:
        self.store, self.sources = store, sources
        self.clock, self.monotonic = clock, monotonic

    async def _selected(self, history: RefreshHistory) -> StateToolSources:
        state = await self.store.current_state(history.plan.after)
        contexts = []
        for result in history.results:
            receipt = await self.store.sources.receipt(result.receipt_id)
            if receipt is None:
                raise ValueError("completed dependency lost its owning receipt")
            if isinstance(receipt.artifact, DtContext):
                contexts.append(DtContext.model_validate(source_snapshot(receipt.artifact)))
        if contexts:
            await self.store.sources.load_verified_view(
                tuple(r.receipt_id for r in history.results), history.plan.after, position="current")
            await self.store.current_state(history.plan.after)
        selected = await self.sources(parse_incident_state(dump_incident_state(state)), tuple(contexts))
        # The factory reads current canonical missing-item/history bindings. No old input is copied.
        detached = StateToolSources(selected.reader,
            {k: EvaluationInput.model_validate(source_snapshot(v)) for k, v in selected.evaluations.items()},
            selected.context_service,
            {k: ContextQuery.model_validate(source_snapshot(v)) for k, v in selected.queries.items()},
            selected.retain_context)
        if not same(state_source_profile(detached.evaluations, detached.queries),
                    history.plan.profile.sources):
            raise ValueError("current factory changed frozen complete source selector values")
        selectors: tuple[EvaluationInput | ContextQuery, ...] = (
            *detached.evaluations.values(), *detached.queries.values())
        if any(v.state != history.plan.after for v in selectors):
            raise ValueError("factory selectors differ from captured current basis")
        await self.store.current_state(history.plan.after)
        return detached

    async def run(self, refresh_id: str, *, parent_id: str, original_sop_receipt_id: str,
                  sop_resource_id: str, dependencies: tuple[DependencySelection, ...]
                  ) -> DependencyRefreshResult:
        history, created = await self.store.begin(refresh_id, parent_id=parent_id,
            original_sop_receipt_id=original_sop_receipt_id, sop_resource_id=sop_resource_id,
            dependencies=dependencies)
        if not created:
            # A duplicate live invocation must not steal an in-flight result from its producer.
            # Explicit inspect() can reconcile an uncertain receipt once the caller has stopped it.
            history = await self.store.history(refresh_id)
            if history.pending is not None:
                raise CommitOutcomeUnknown()
            view = await self.store.verified(history) if history.completed else None
            return DependencyRefreshResult(history, view, len(history.results))
        resources = (*[d.resource_id for d in history.plan.dependencies], sop_resource_id)
        for ordinal, resource in enumerate(resources):
            selected = await self._selected(history)
            is_dt = ordinal < len(history.plan.dependencies)
            reserved = RefreshReserved(ordinal=ordinal, resource_id=resource,
                receipt_id=phase_identity(refresh_id, ordinal, "receipt"),
                evaluation_id=None if is_dt else phase_identity(refresh_id, ordinal, "evaluation"),
                query=selected.queries[resource] if is_dt else None,
                evaluation=None if is_dt else selected.evaluations[resource], started_at=self.clock())
            history = await self.store.append(history, reserved)
            tick = self.monotonic()
            try:
                self.store.check()
                if reserved.query is not None:
                    receipt = await self.store.sources.observe_dt(reserved.receipt_id,
                        ContextQuery.model_validate(source_snapshot(reserved.query)))
                else:
                    assert reserved.evaluation_id is not None and reserved.evaluation is not None
                    receipt = await self.store.sources.observe_sop(reserved.receipt_id,
                        reserved.evaluation_id, EvaluationInput.model_validate(source_snapshot(reserved.evaluation)))
                self.store.check_receipt(reserved, receipt)
                elapsed = round((self.monotonic() - tick) * 1000)
                observed = RefreshObserved(ordinal=ordinal, receipt_id=reserved.receipt_id,
                    finished_at=self.clock(), duration_ms=elapsed, duration_availability="measured")
                history = await self.store.append(history, observed)
                await self.store.current_state(history.plan.after)
            except (Exception, asyncio.CancelledError) as error:
                try:
                    latest = await self.store.history(refresh_id)
                    if (latest.reservations and latest.reservations[-1].ordinal == ordinal
                            and not latest.interrupted):
                        category: Literal["source_error", "cancelled", "commit_outcome_unknown"] = ("cancelled" if isinstance(error, asyncio.CancelledError)
                                    else "commit_outcome_unknown" if isinstance(error, CommitOutcomeUnknown)
                                    else "source_error")
                        await self.store.append(latest, RefreshInterrupted(ordinal=ordinal,
                            finished_at=self.clock(), duration_ms=round((self.monotonic() - tick) * 1000),
                            failure=category))
                except (Exception, asyncio.CancelledError):  # noqa: BLE001 - Preserve original cancellation/uncertainty.
                    error.add_note("DEPENDENCY_REFRESH_INTERRUPTION_NOT_RECORDED")
                raise
        history = await self.store.append(history, RefreshCompleted(
            receipt_ids=tuple(r.receipt_id for r in history.results)))
        return DependencyRefreshResult(history, await self.store.verified(history), len(history.results))

    async def inspect(self, refresh_id: str) -> DependencyRefreshResult:
        """Fresh current verification/recovery only: never dispatch even an unstarted remainder."""
        history = await self.store.history(refresh_id)
        if history.pending is not None:
            receipt = await self.store.sources.receipt(history.pending.receipt_id)
            if receipt is None:
                raise CommitOutcomeUnknown()
            self.store.check_receipt(history.pending, receipt)
            history = await self.store.append(history, RefreshObserved(
                ordinal=history.pending.ordinal, receipt_id=history.pending.receipt_id,
                finished_at=self.clock(), duration_ms=None,
                duration_availability="not_observed_on_recovery"))
        # A fully produced but unacknowledged closure can be independently resolved.
        if not history.completed and len(history.results) == len(history.plan.dependencies) + 1:
            history = await self.store.append(history, RefreshCompleted(
                receipt_ids=tuple(r.receipt_id for r in history.results)))
        view = await self.store.verified(history) if history.completed else None
        return DependencyRefreshResult(history, view, len(history.results))
