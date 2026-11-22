"""Append-only owned refresh reservations; retained artifacts never install authority."""

from dataclasses import dataclass
from typing import Protocol, cast

from pydantic import JsonValue
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.experiments.source_tool_profile import state_source_profile
from incident_platform.persistence.associations import artifact_identity
from incident_platform.persistence.dependency_refresh_history import RefreshHistory, replay_refresh
from incident_platform.persistence.dependency_refresh_records import (
    DependencyRefreshEvent,
    DependencyRefreshPlan,
    DependencyRefreshProfile,
    DependencySelection,
    RefreshCompleted,
    RefreshInterrupted,
    RefreshObserved,
    RefreshReserved,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.records import checked_id, storage_digest
from incident_platform.persistence.role_execution_journal import _stored
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.schema import (
    source_dependency_refresh_events,
    source_dependency_refreshes,
)
from incident_platform.persistence.store import PostgresStore
from incident_platform.persistence.terminal_commands import _current
from incident_platform.persistence.tool_commands import resolve_owned_tool_commit
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState


@dataclass(frozen=True)
class RefreshParent:
    before: StateBinding
    after: StateBinding
    source_receipt_ids: tuple[str, ...]


class RefreshParentOwner(Protocol):
    """Installed owning adapter; an archive/caller cannot supply resolved transition values."""

    engine: AsyncEngine
    owner_id: str

    async def resolve(self, parent_id: str) -> RefreshParent: ...


class OwnedSourceToolParent:
    owner_id = "owned-source-tool-command-r1"

    def __init__(self, store: PostgresStore) -> None:
        self.store, self.engine = store, store.engine

    async def resolve(self, parent_id: str) -> RefreshParent:
        owned = await resolve_owned_tool_commit(self.store, checked_id(parent_id))
        return RefreshParent(owned.receipt.before, owned.receipt.after,
                             (owned.production.receipt_id,))


def same(left: object, right: object) -> bool:
    import rfc8785

    return rfc8785.dumps(cast(JsonValue, source_snapshot(left))) == rfc8785.dumps(cast(JsonValue, source_snapshot(right)))


class DependencyRefreshStore:
    def __init__(self, sources: SourceObservationStore, *, parent: RefreshParentOwner,
                 owner_id: str, profile: DependencyRefreshProfile) -> None:
        if parent.engine is not sources.engine:
            raise ValueError("parent and observation owners must share the installed database")
        self.sources, self.parent, self.engine = sources, parent, sources.engine
        self.owner_id = checked_id(owner_id)
        self.profile = DependencyRefreshProfile.model_validate(source_snapshot(profile))
        self._profile_bytes = exact_bytes(self.profile)
        self._parent_id = checked_id(parent.owner_id)
        self._installed_parent = parent

    def check(self) -> None:
        if (self.parent is not self._installed_parent or self.parent.owner_id != self._parent_id
                or self.parent.engine is not self.engine or self.sources.engine is not self.engine
                or exact_bytes(DependencyRefreshProfile.model_validate(source_snapshot(self.profile)))
                != self._profile_bytes):
            raise PersistenceError("DEPENDENCY_REFRESH_DRIFT", "installed owner/profile changed")

    async def _parent(self, parent_id: str) -> RefreshParent:
        self.check()
        value = await self.parent.resolve(checked_id(parent_id))
        result = RefreshParent(StateBinding.model_validate(source_snapshot(value.before)),
                               StateBinding.model_validate(source_snapshot(value.after)),
                               tuple(checked_id(v) for v in value.source_receipt_ids))
        self.check()
        if not result.source_receipt_ids or len(set(result.source_receipt_ids)) != len(result.source_receipt_ids):
            raise ValueError("actual parent source selection required")
        return result

    async def _originals(self, connection: AsyncConnection, parent: RefreshParent,
                         original_id: str, resource: str,
                         dependencies: tuple[DependencySelection, ...]) -> None:
        ids = (original_id, *[d.receipt_id for d in dependencies])
        if len(set(ids)) != len(ids) or not set(parent.source_receipt_ids).issubset(ids):
            raise ValueError("parent must own a source in this exact original joint selection")
        original = await _known(connection, original_id)
        if original is None or not isinstance(original.artifact, SopEvaluation) or original.basis != parent.before:
            raise ValueError("selected original SOP production is not owned at the parent basis")
        request = strict_json_loads(original.request_document)
        if not isinstance(request, dict) or request.get("operation") != "sop_evaluate":
            raise ValueError("original owned SOP request required")
        selection = EvaluationInput.model_validate(request.get("input"))
        reconstructed = SopEvaluation.model_validate({**original.artifact.model_dump(mode="json"),
                                                       "input": selection.model_dump(mode="json")})
        if artifact_identity(reconstructed)[0] != artifact_identity(original.artifact)[0]:
            raise ValueError("original ordered request differs from owned SOP material")
        receipts = []
        for dependency in dependencies:
            receipt = await _known(connection, dependency.receipt_id)
            if receipt is None or not isinstance(receipt.artifact, DtContext) or receipt.basis != parent.before:
                raise ValueError("original DT dependency is absent or belongs to another basis")
            receipts.append(receipt)
        if not same(tuple(r.reference for r in receipts), selection.dt_contexts):
            raise ValueError("complete ordered original SOP DT dependencies required; no extra sources")
        selected = state_source_profile({resource: selection}, {
            d.resource_id: r.artifact.query for d, r in zip(dependencies, receipts, strict=True)
            if isinstance(r.artifact, DtContext)
        })
        sop = next((s for s in self.profile.sources.sop if s.resource_id == resource), None)
        if sop is None or not same(selected.sop, (sop,)):
            raise ValueError("selected original SOP differs from frozen source scope")
        for selector in selected.digital_twin:
            frozen = next((s for s in self.profile.sources.digital_twin
                           if s.resource_id == selector.resource_id), None)
            if frozen is None or not same(selector, frozen):
                raise ValueError("original DT query differs from frozen resource scope")
        await self.sources.load_verified_view_on(connection, ids, parent.before,
                                                position="historical")

    async def verified_noop(self, *, parent_id: str, original_sop_receipt_id: str,
                            sop_resource_id: str, dependencies: tuple[DependencySelection, ...]
                            ) -> VerifiedObservationView:
        original, resource = checked_id(original_sop_receipt_id), checked_id(sop_resource_id)
        detached = tuple(DependencySelection.model_validate(source_snapshot(v)) for v in dependencies)
        parent = await self._parent(parent_id)
        if parent.before != parent.after:
            raise ValueError("a genuine parent no-op is required; new-State refresh cannot be skipped")
        async with read_transaction(self.engine) as connection:
            await self._originals(connection, parent, original, resource, detached)
            view = await self.sources.load_verified_view_on(connection,
                (original, *[d.receipt_id for d in detached]), parent.after, position="current")
        await self.current_state(parent.after)
        return view

    async def begin(self, refresh_id: str, *, parent_id: str, original_sop_receipt_id: str,
                    sop_resource_id: str, dependencies: tuple[DependencySelection, ...]
                    ) -> tuple[RefreshHistory, bool]:
        identity, parent_id, original, resource = map(checked_id, (
            refresh_id, parent_id, original_sop_receipt_id, sop_resource_id))
        detached = tuple(DependencySelection.model_validate(source_snapshot(v)) for v in dependencies)
        parent = await self._parent(parent_id)
        plan = DependencyRefreshPlan(schema_id="source_dependency_refresh_plan", schema_version="1.0.0", refresh_id=identity, owner_id=self.owner_id,
            parent_owner_id=self._parent_id, parent_id=parent_id, before=parent.before,
            after=parent.after, original_sop_receipt_id=original, sop_resource_id=resource,
            dependencies=detached, profile=self.profile)
        async with write_transaction(self.engine) as connection:
            # All creators serialize on the actual State head, not a supplied hash.
            current = await _current(connection, parent.after.run_id, parent.after.incident_id, lock=True)
            if not isinstance(current, IncidentState) or bind_incident_state(current) != parent.after:
                raise ValueError("parent target is no longer the actual active State")
            await self._originals(connection, parent, original, resource, detached)
            row = (await connection.execute(select(source_dependency_refreshes).where(
                source_dependency_refreshes.c.refresh_id == identity))).mappings().one_or_none()
            if row is not None:
                history = await self._load(connection, identity, lock=True)
                if exact_bytes(history.plan) != exact_bytes(plan):
                    raise ValueError("refresh identity already belongs to another selection")
                return history, False
            raw = exact_bytes(plan)
            await connection.execute(insert(source_dependency_refreshes).values(
                refresh_id=identity, parent_owner_id=self._parent_id, parent_id=parent_id,
                original_sop_receipt_id=original, run_id=parent.after.run_id, incident_id=parent.after.incident_id,
                state_version=parent.after.state_version, document=raw, storage_sha256=storage_digest(raw)))
            self.check()
            return replay_refresh(plan, ()), True

    async def _load(self, connection: AsyncConnection, identity: str, *, lock: bool) -> RefreshHistory:
        self.check()
        query = select(source_dependency_refreshes).where(source_dependency_refreshes.c.refresh_id == identity)
        row = (await connection.execute(query.with_for_update() if lock else query)).mappings().one_or_none()
        if row is None:
            raise ValueError("owned refresh plan required")
        plan = _stored(row, DependencyRefreshPlan)
        if (plan.parent_owner_id, plan.parent_id, plan.original_sop_receipt_id) != (
            row["parent_owner_id"], row["parent_id"], row["original_sop_receipt_id"]
        ):
            raise ValueError("parent/source index differs from owned plan")
        if ((plan.refresh_id, plan.after.run_id, plan.after.incident_id, plan.after.state_version)
                != (row["refresh_id"], row["run_id"], row["incident_id"], row["state_version"])
                or plan.owner_id != self.owner_id or plan.parent_owner_id != self._parent_id
                or exact_bytes(plan.profile) != self._profile_bytes):
            raise ValueError("retained plan differs from installed owner/profile/index")
        rows = (await connection.execute(select(source_dependency_refresh_events).where(
            source_dependency_refresh_events.c.refresh_id == identity).order_by(
                source_dependency_refresh_events.c.sequence))).mappings().all()
        events = tuple(_stored(r, DependencyRefreshEvent) for r in rows)
        if any((e.refresh_id, e.sequence) != (r["refresh_id"], r["sequence"])
               for e, r in zip(events, rows, strict=True)):
            raise ValueError("refresh event index mismatch")
        history = replay_refresh(plan, events)
        for index, event in enumerate(events):
            if isinstance(event.observation, RefreshReserved):
                await self._check_selector(connection, replay_refresh(plan, events[:index]), event.observation)
        for reservation in history.reservations[:len(history.results)]:
            receipt = await _known(connection, reservation.receipt_id)
            self.check_receipt(reservation, receipt)
        return history

    @staticmethod
    def check_receipt(reserved: RefreshReserved, receipt: SourceObservationReceipt | None) -> None:
        if receipt is None or receipt.receipt_id != reserved.receipt_id:
            raise ValueError("production result requires its actual owned receipt")
        candidate = receipt.artifact.model_dump(mode="json")
        if reserved.query is not None and isinstance(receipt.artifact, DtContext):
            candidate["query"] = reserved.query.model_dump(mode="json")
        elif reserved.evaluation is not None and isinstance(receipt.artifact, SopEvaluation):
            candidate["input"] = reserved.evaluation.model_dump(mode="json")
            candidate["evaluation_id"] = reserved.evaluation_id
        else:
            raise ValueError("production receipt family differs from reservation")
        reconstructed = type(receipt.artifact).model_validate(candidate)
        if artifact_identity(reconstructed)[0] != artifact_identity(receipt.artifact)[0]:
            raise ValueError("owned production selectors differ from original reservation")

    async def history(self, identity: str) -> RefreshHistory:
        async with read_transaction(self.engine) as connection:
            history = await self._load(connection, checked_id(identity), lock=False)
        parent = await self._parent(history.plan.parent_id)
        if parent.before != history.plan.before or parent.after != history.plan.after:
            raise ValueError("actual parent transition differs from retained plan")
        async with read_transaction(self.engine) as connection:
            await self._originals(connection, parent, history.plan.original_sop_receipt_id,
                                  history.plan.sop_resource_id, history.plan.dependencies)
        return history

    async def current_state(self, basis: StateBinding) -> IncidentState:
        state = await PostgresStore(self.engine).current_state(basis.run_id, basis.incident_id)
        if state is None or bind_incident_state(state) != basis:
            raise ValueError("refresh captured State is no longer current")
        self.check()
        return state

    async def append(self, history: RefreshHistory,
                     observation: RefreshReserved | RefreshObserved | RefreshInterrupted | RefreshCompleted
                     ) -> RefreshHistory:
        observed = type(observation).model_validate(source_snapshot(observation))
        async with write_transaction(self.engine) as connection:
            inspected = await self._load(connection, history.plan.refresh_id, lock=False)
            current = await _current(connection, inspected.plan.after.run_id,
                                     inspected.plan.after.incident_id, lock=True)
            actual = await self._load(connection, history.plan.refresh_id, lock=True)
            if actual.last_hash != history.last_hash or len(actual.events) != len(history.events):
                raise ValueError("refresh reservation/result raced another owner operation")
            event = DependencyRefreshEvent(schema_id="source_dependency_refresh_event", schema_version="1.0.0", refresh_id=actual.plan.refresh_id, sequence=len(actual.events),
                previous_hash=actual.last_hash, observation=observed)
            result = replay_refresh(actual.plan, (*actual.events, event))
            if isinstance(observed, RefreshReserved):
                if not isinstance(current, IncidentState) or bind_incident_state(current) != actual.plan.after:
                    raise ValueError("production reservation is stale")
                await self._check_selector(connection, actual, observed)
            if isinstance(observed, RefreshObserved):
                assert actual.pending is not None
                self.check_receipt(actual.pending, await _known(connection, observed.receipt_id))
            if isinstance(observed, RefreshCompleted):
                await self.sources.load_verified_view_on(connection, observed.receipt_ids,
                                                         actual.plan.after, position="current")
            raw = exact_bytes(event)
            await connection.execute(insert(source_dependency_refresh_events).values(
                refresh_id=event.refresh_id, sequence=event.sequence, document=raw,
                storage_sha256=storage_digest(raw)))
            self.check()
            return result

    async def _check_selector(self, connection: AsyncConnection, history: RefreshHistory,
                              observed: RefreshReserved) -> None:
        plan = history.plan
        if observed.query is not None:
            expected = next(s.query for s in plan.profile.sources.digital_twin
                            if s.resource_id == observed.resource_id)
            if not same(expected, observed.query.to_graph_query()):
                raise ValueError("dependency reservation differs from frozen query")
        else:
            assert observed.evaluation is not None
            selected = state_source_profile({plan.sop_resource_id: observed.evaluation}, {})
            expected_sop = next(s for s in plan.profile.sources.sop
                                if s.resource_id == plan.sop_resource_id)
            if not same(selected.sop, (expected_sop,)):
                raise ValueError("SOP reservation differs from frozen targets/source")
            dependencies = [await _known(connection, r.receipt_id) for r in history.results]
            if any(r is None for r in dependencies) or not same(
                observed.evaluation.dt_contexts, tuple(r.reference for r in dependencies if r is not None)
            ):
                raise ValueError("SOP reservation requires exactly its fresh owned dependencies")

    async def verified(self, history: RefreshHistory) -> VerifiedObservationView:
        selected = history
        history = await self.history(selected.plan.refresh_id)
        if (exact_bytes(history.plan) != exact_bytes(selected.plan)
                or tuple(exact_bytes(e) for e in history.events)
                != tuple(exact_bytes(e) for e in selected.events)):
            raise ValueError("caller history differs from actual owned closure")
        if not history.completed:
            raise ValueError("incomplete/uncertain closure cannot expose current joint material")
        ids = tuple(r.receipt_id for r in history.results)
        view = await self.sources.load_verified_view(ids, history.plan.after, position="current")
        await self.current_state(history.plan.after)
        return view
