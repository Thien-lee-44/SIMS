"""Installed adaptive owner for policy stops; no submitted verdict or provider work."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import rfc8785
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.agents.router import RoutingFacts, choose_action
from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.policy_handoff import (
    PolicyHandoffObservation,
    PolicyHandoffProfile,
    StopExecutionReference,
    StopReason,
)
from incident_platform.persistence.adaptive_records import (
    AdaptiveHistory,
    RouteAdmitted,
    replay_adaptive,
)
from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import _known
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.schema import incident_heads
from incident_platform.persistence.store import _scope
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.policy_terminal import policy_bytes


@dataclass(frozen=True)
class OwnedPolicyStop:
    state: IncidentState
    observation: PolicyHandoffObservation
    current_guard: Callable[[], None]


class AdaptivePolicyStopOwner:
    """Opt-in installed capability; existing adaptive profile behavior is unchanged."""

    def __init__(self, adaptive: AdaptiveAdmissionStore, profile: PolicyHandoffProfile) -> None:
        self.adaptive = adaptive
        self.profile = PolicyHandoffProfile.model_validate(source_snapshot(profile))
        self._expected = policy_bytes(self.profile)
        self._installed = (adaptive, adaptive.sources, adaptive.sources.engine)

    @property
    def engine(self) -> AsyncEngine:
        return self._installed[2]

    def check(self) -> None:
        if (
            any(
                a is not b
                for a, b in zip(
                    (self.adaptive, self.adaptive.sources, self.adaptive.sources.engine),
                    self._installed,
                    strict=True,
                )
            )
            or policy_bytes(self.profile) != self._expected
        ):
            raise PersistenceError(
                "POLICY_HANDOFF_INSTALLATION", "original stop installation changed"
            )
        self.adaptive.check()

    async def prepare_on(
        self, connection: AsyncConnection, selected: StopExecutionReference
    ) -> OwnedPolicyStop:
        self.check()
        reference = StopExecutionReference.model_validate(source_snapshot(selected))
        expected_selector = policy_bytes(reference)
        store = self.adaptive
        if connection.engine is not self.engine or not connection.in_transaction():
            raise ValueError("policy stop requires the installed owner's transaction")
        history = await store._load(connection, reference.execution_id, lock=True)
        if (
            history.pending is not None
            or (history.verification_started and history.completion is None)
            or history.verification_request is not None
            and history.verification_result is None
        ):
            raise CommitOutcomeUnknown()
        route = history.events[-1].observation if history.events else None
        if (
            reference.owner_id != store.owner_id
            or reference.event_sequence != len(history.events) - 1
            or reference.event_hash != history.last_hash
            or not history.stopped
            or not isinstance(route, RouteAdmitted)
            or route.action != "a7"
            or route.disposition != "handoff_proposal"
            or route.before != route.after
        ):
            raise PersistenceError(
                "POLICY_HANDOFF_SELECTOR", "actual final owned a7 event required"
            )
        # Inspect the head before invoking the exact State1 reader: another terminal family
        # is a stale original basis, not permission to reinterpret it as active State1.
        head = (
            (
                await connection.execute(
                    select(incident_heads)
                    .where(_scope(incident_heads, history.basis.run_id, history.basis.incident_id))
                    .with_for_update()
                )
            )
            .mappings()
            .one_or_none()
        )
        if head is None or head["state_version"] != history.basis.state_version:
            raise PersistenceError("POLICY_HANDOFF_STALE", "original active head changed")
        state = await store.active(connection, history.basis)
        state = parse_incident_state(source_snapshot(state))
        expected_state = rfc8785.dumps(state.model_dump(mode="json"))
        ids = tuple(route.source_receipt_ids)
        view = None
        contexts = []
        if ids:
            view = await store.sources.load_verified_view_on(
                connection, ids, history.basis, position="current"
            )
            for receipt_id in ids:
                receipt = await _known(connection, receipt_id)
                if receipt is None or receipt.basis != history.basis:
                    raise PersistenceError(
                        "POLICY_HANDOFF_SOURCE", "original owned receipt unavailable"
                    )
                if isinstance(receipt.reference, DtContextArtifactRef):
                    contexts.append(
                        DtContextArtifactRef.model_validate(source_snapshot(receipt.reference))
                    )
        prefix = replay_adaptive(history.execution, history.events[:-1])
        expected_facts = exact_bytes(route.facts)
        observation = self._observation(history, route, reference, state)
        expected_observation = policy_bytes(observation)

        def guard() -> None:
            self.check()
            detached = parse_incident_state(source_snapshot(state))
            facts = RoutingFacts.model_validate(source_snapshot(store.deriver.derive(detached)))
            if (
                rfc8785.dumps(detached.model_dump(mode="json")) != expected_state
                or exact_bytes(facts) != expected_facts
            ):
                raise PersistenceError(
                    "POLICY_HANDOFF_DERIVATION", "original current routing facts changed"
                )
            decision = choose_action(
                state,
                facts,
                store.profile.policy,
                agent_calls=prefix.provider_calls,
                steps=prefix.steps,
            )
            if (decision.action, decision.reason) != ("a7", route.reason):
                raise PersistenceError(
                    "POLICY_HANDOFF_ROUTE", "installed policy no longer selects original stop"
                )
            if view is not None and contexts:
                if view.context_service is None:
                    raise PersistenceError(
                        "POLICY_HANDOFF_SOURCE", "current context owner unavailable"
                    )
                for context in contexts:
                    view.context_service.verify_retained(
                        DtContextArtifactRef.model_validate(source_snapshot(context))
                    )
            if (
                rfc8785.dumps(state.model_dump(mode="json")) != expected_state
                or policy_bytes(observation) != expected_observation
                or policy_bytes(reference) != expected_selector
            ):
                raise PersistenceError(
                    "POLICY_HANDOFF_MUTATION", "callback changed original stop material"
                )
            self.check()

        guard()
        return OwnedPolicyStop(state, observation, guard)

    def _observation(
        self,
        history: AdaptiveHistory,
        route: RouteAdmitted,
        reference: StopExecutionReference,
        state: IncidentState,
    ) -> PolicyHandoffObservation:
        profile = PolicyHandoffProfile.model_validate(source_snapshot(self.profile))
        return PolicyHandoffObservation(
            schema_id="system_policy_handoff",
            schema_version="1.0.0",
            observation_id=route.decision_id,
            basis=StateOutputBasis(kind="state", state=bind_incident_state(state)),
            execution=reference,
            profile=profile,
            trigger=cast(StopReason, route.reason),
            producer_profile_json=exact_bytes(history.execution.profile).decode(),
            derivation_inputs_json=exact_bytes(route.facts).decode(),
            source_receipt_ids=tuple(route.source_receipt_ids),
            unresolved_conflict_ids=tuple(
                sorted(c.conflict_id for c in state.conflicts if c.status == "unresolved")
            ),
            mandatory_missing_information_ids=tuple(
                sorted(m.missing_information_id for m in state.mandatory_missing_information)
            ),
            provider_calls=history.provider_calls,
            handler_calls=history.handler_calls,
            candidate_status="not_assessed_by_this_command",
            semantic_assessment_status="not_performed",
            accepted_content=None,
            predecessor_status="retained_in_original_execution",
        )

    async def verify_history_on(
        self,
        connection: AsyncConnection,
        reference: StopExecutionReference,
        state: IncidentState,
        observed: PolicyHandoffObservation,
    ) -> None:
        """Original owned journal joins only: never derive current facts or renew permission."""
        self.check()
        selected = StopExecutionReference.model_validate(source_snapshot(reference))
        retained = PolicyHandoffObservation.model_validate(source_snapshot(observed))
        active = parse_incident_state(source_snapshot(state))
        history = await self.adaptive._load(connection, selected.execution_id, lock=False)
        route = history.events[-1].observation if history.events else None
        if (
            selected.owner_id != history.execution.owner_id
            or selected.event_sequence != len(history.events) - 1
            or selected.event_hash != history.last_hash
            or not history.stopped
            or history.pending is not None
            or (history.verification_started and history.completion is None)
            or (history.verification_request is not None and history.verification_result is None)
            or not isinstance(route, RouteAdmitted)
            or route.action != "a7"
            or route.disposition != "handoff_proposal"
            or route.before != route.after
            or history.basis != bind_incident_state(active)
        ):
            raise PersistenceError("POLICY_HANDOFF_HISTORY", "original owned stop event differs")
        expected = self._observation(history, route, selected, active)
        if policy_bytes(expected) != policy_bytes(retained):
            raise PersistenceError("POLICY_HANDOFF_HISTORY", "original owned stop material differs")
        self.check()
