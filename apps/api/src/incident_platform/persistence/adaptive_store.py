"""Durable adaptive route/admission using original owners and shared immutable tables."""

import asyncio
from collections.abc import Callable
from typing import Literal

import rfc8785
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.capture import cancel_action, failure
from incident_platform.agents.router import RoutingDeriver, RoutingFacts, choose_action
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.inference.port import InferenceAdapter
from incident_platform.persistence.adaptive_child import (
    OwnedSingleRoleProducer,
    child_outcome,
    child_profile,
)
from incident_platform.persistence.adaptive_child_records import (
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.adaptive_records import (
    AdaptiveAcceptance,
    AdaptiveAdmissionProfile,
    AdaptiveEvent,
    AdaptiveExecution,
    AdaptiveHistory,
    EpisodeObserved,
    RouteAdmitted,
    VerificationEntry,
    VerificationObserved,
    VerificationReserved,
    VerificationStarted,
    replay_adaptive,
)
from incident_platform.persistence.associations import AuditArtifact
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.records import checked_id, storage_digest
from incident_platform.persistence.role_episode_records import EpisodeAdmitted
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_journal import _stored
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.schema import role_episode_events, role_episode_executions
from incident_platform.persistence.store import PostgresStore, _state, _version
from incident_platform.persistence.terminal_commands import _current
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.delta import (
    DeltaActor,
    DeltaReferences,
    IncrementRoutingCounter,
    StateDelta,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import TRANSITION_RULES_VERSION, apply_state_delta
from incident_platform.tracing.model import (
    ComponentActor,
    RoutingOperation,
    RoutingResult,
    StateBasis,
    TraceRecordV7,
)
from incident_platform.tracing.session import TraceSession


class AdaptiveAdmissionStore:
    def __init__(self, sources: SourceObservationStore, *, owner_id: str,
                 profile: AdaptiveAdmissionProfile, deriver: RoutingDeriver,
                 children: Callable[[SingleRoleProfile], OwnedSingleRoleProducer], verifier_adapter: InferenceAdapter, verifier_trace: TraceSession, clock: Callable[[], str]) -> None:
        self.sources, self.owner_id = sources, checked_id(owner_id)
        self.profile = AdaptiveAdmissionProfile.model_validate(source_snapshot(profile))
        self.deriver, self.children, self.clock = deriver, children, clock
        self.verifier_adapter = verifier_adapter
        self.verifier_trace = verifier_trace
        self._profile_bytes = exact_bytes(self.profile)
        self._installed = (sources, sources.engine, deriver, children, verifier_adapter, verifier_trace)
        self._state = PostgresStore(sources.engine)

    def check(self) -> None:
        if (exact_bytes(AdaptiveAdmissionProfile.model_validate(source_snapshot(self.profile))) != self._profile_bytes
            or any(a is not b for a, b in zip(self._installed, (self.sources, self.sources.engine, self.deriver, self.children, self.verifier_adapter, self.verifier_trace), strict=True))):
            raise PersistenceError("ADAPTIVE_INSTALLATION_DRIFT", "original adaptive installation changed")
        if self.verifier_adapter.provider != self.profile.episode.model.provider or self.verifier_trace.snapshot().limits != self.profile.episode.trace_limits:
            raise PersistenceError("ADAPTIVE_INSTALLATION_DRIFT", "actual verifier resources differ")

    async def active(self, connection: AsyncConnection, basis: StateBinding) -> IncidentState:
        state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
        if not isinstance(state, IncidentState) or bind_incident_state(state) != basis:
            raise PersistenceError("ADAPTIVE_STALE", "original active State required")
        return state

    def _child(self, profile: SingleRoleProfile) -> OwnedSingleRoleProducer:
        self.check()
        expected = exact_bytes(profile)
        producer = self.children(SingleRoleProfile.model_validate(source_snapshot(profile)))
        if (not isinstance(producer, OwnedSingleRoleProducer) or producer._store.sources is not self.sources
            or producer._store.owner_id != self.owner_id or exact_bytes(producer._store.profile) != expected):
            raise PersistenceError("ADAPTIVE_CHILD_OWNER", "actual installed child differs from parent reservation")
        producer._check()
        self.check()
        return producer

    async def start(self, execution_id: str, run_id: str, incident_id: str, trace_id: str,
                    source_receipt_ids: tuple[str, ...] = ()) -> AdaptiveHistory:
        self._start_scope(execution_id, run_id, incident_id, trace_id, source_receipt_ids)
        async with write_transaction(self.sources.engine) as connection:
            return await self._start_on(connection, execution_id, run_id, incident_id, trace_id, source_receipt_ids)

    def _start_scope(self, execution_id: str, run_id: str, incident_id: str, trace_id: str,
                     source_receipt_ids: tuple[str, ...]) -> tuple[str, str, tuple[str, ...]]:
        self.check()
        if self.verifier_trace.context_ids != (run_id, trace_id, incident_id):
            raise ValueError("verifier trace differs from original execution scope")
        execution_id, trace_id = checked_id(execution_id), checked_id(trace_id)
        ids = tuple(checked_id(i) for i in source_receipt_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate source receipt selection")
        return execution_id, trace_id, ids

    async def _start_on(self, connection: AsyncConnection, execution_id: str, run_id: str,
                        incident_id: str, trace_id: str, source_receipt_ids: tuple[str, ...]) -> AdaptiveHistory:
        """Same original admission, composable with an owned immutable workflow binding."""
        execution_id, trace_id, ids = self._start_scope(execution_id, run_id, incident_id, trace_id, source_receipt_ids)
        state = await _current(connection, checked_id(run_id), checked_id(incident_id), lock=True)
        row = (await connection.execute(select(role_episode_executions).where(
            role_episode_executions.c.execution_id == execution_id))).mappings().one_or_none()
        if row is not None:
            history = await self._load(connection, execution_id, lock=False)
            if (history.execution.initial_basis.run_id, history.execution.initial_basis.incident_id,
                history.execution.trace_id, history.execution.initial_receipt_ids) != (run_id, incident_id, trace_id, ids):
                raise PersistenceError("ADAPTIVE_ID_CONFLICT", "original execution scope differs")
            return history
        if not isinstance(state, IncidentState) or state.routing_metadata.retrieval_count or state.routing_metadata.replan_count:
            raise PersistenceError("ADAPTIVE_INITIAL_STATE", "fresh active zero-episode State required")
        basis = bind_incident_state(state)
        await self._sources(connection, ids, basis)
        header = AdaptiveExecution(schema_id="adaptive_admission_execution", schema_version="1.0.0",
            execution_id=execution_id, owner_id=self.owner_id, trace_id=trace_id, initial_basis=basis,
            initial_receipt_ids=ids, profile=self.profile, profile_hash=digest(self._profile_bytes))
        raw = exact_bytes(header)
        await connection.execute(insert(role_episode_executions).values(execution_id=execution_id,
            run_id=run_id, incident_id=incident_id, state_version=state.state_version,
            document=raw, storage_sha256=storage_digest(raw)))
        self.check()
        return replay_adaptive(header, ())

    async def _sources(self, connection: AsyncConnection, ids: tuple[str, ...], basis: StateBinding) -> None:
        if ids:
            await self.sources.load_verified_view_on(connection, ids, basis, position="current")
        self.check()

    async def _load(self, connection: AsyncConnection, execution_id: str, *, lock: bool) -> AdaptiveHistory:
        self.check()
        query = select(role_episode_executions).where(role_episode_executions.c.execution_id == checked_id(execution_id))
        row = (await connection.execute(query.with_for_update() if lock else query)).mappings().one_or_none()
        if row is None:
            raise PersistenceError("ADAPTIVE_MISSING", "actual owned adaptive execution required")
        header = _stored(row, AdaptiveExecution)
        if ((header.execution_id, header.initial_basis.run_id, header.initial_basis.incident_id, header.initial_basis.state_version)
            != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])
            or header.owner_id != self.owner_id or exact_bytes(header.profile) != self._profile_bytes):
            raise PersistenceError("ADAPTIVE_OWNER", "indexed execution differs from installed owner/profile")
        rows = (await connection.execute(select(role_episode_events).where(role_episode_events.c.execution_id == execution_id)
            .order_by(role_episode_events.c.sequence))).mappings().all()
        events = tuple(_stored(r, AdaptiveEvent) for r in rows)
        if any((e.execution_id, e.sequence) != (r["execution_id"], r["sequence"]) for e, r in zip(events, rows, strict=True)):
            raise PersistenceError("ADAPTIVE_INDEX", "event index differs from original document")
        history = replay_adaptive(header, events)
        for index, event in enumerate(events):
            prefix = replay_adaptive(header, events[:index])
            observed = event.observation
            if isinstance(observed, RouteAdmitted):
                state = _state(await _version(connection, observed.before))
                decision = choose_action(state, observed.facts, self.profile.policy, agent_calls=prefix.provider_calls, steps=prefix.steps)
                if (decision.action, decision.reason) != (observed.action, observed.reason):
                    raise PersistenceError("ADAPTIVE_ROUTE", "retained route differs from exact original policy")
                if observed.counter_receipt_id is not None:
                    receipt = await self._state._receipt(connection, observed.counter_receipt_id)
                    expected_counter: Literal["retrieval", "replan"] = "retrieval" if observed.action == "a3" else "replan"
                    if (receipt is None or receipt.before != observed.before or receipt.after != observed.after
                        or receipt.delta.actor.kind != "service" or receipt.delta.actor.actor_id != self.owner_id
                        or receipt.delta.changes != (IncrementRoutingCounter(op="increment_routing_counter", counter=expected_counter),)):
                        raise PersistenceError("ADAPTIVE_COUNTER", "actual original admission counter required")
                if observed.child_execution_id is not None:
                    child = self._child(child_profile(prefix, observed, observed.source_receipt_ids))
                    actual = await child._store.load(connection, observed.child_execution_id, lock=False)
                    if (actual.execution.initial_basis != observed.after or not isinstance(actual.execution, SingleRoleExecution)
                        or actual.execution.profile_hash != observed.child_profile_hash):
                        raise PersistenceError("ADAPTIVE_CHILD", "actual child differs from reserved basis/profile")
            elif isinstance(observed, EpisodeObserved):
                pending = prefix.pending
                assert pending is not None
                before_route = replay_adaptive(header, events[:index - 1])
                child = self._child(child_profile(before_route, pending, pending.source_receipt_ids))
                actual = await child._store.load(connection, observed.child_execution_id, lock=False)
                if (actual.last_hash, actual.basis, actual.provider_calls, actual.handler_calls, child_outcome(actual)) != (
                    observed.child_last_hash, observed.after, observed.provider_calls, observed.handler_calls, observed.outcome):
                    raise PersistenceError("ADAPTIVE_COMPLETION", "original owned child completion required")
            elif isinstance(observed, VerificationEntry):
                from incident_platform.persistence.adaptive_acceptance import prepare_entry
                expected = await prepare_entry(self, connection, prefix)
                expected = expected.model_copy(update={"entry": expected.entry.model_copy(update={"source_material": observed.entry.source_material})})
                if exact_bytes(expected) != exact_bytes(observed):
                    raise PersistenceError("ADAPTIVE_PLANNING_OWNER", "original planning child scope/candidate differs")
        if history.verification is not None:
            from incident_platform.persistence.adaptive_acceptance import check_retained_tail
            check_retained_tail(history, _state(await _version(connection, history.basis)))
        self.check()
        return history

    async def _append(self, connection: AsyncConnection, history: AdaptiveHistory,
                      observation: RouteAdmitted | EpisodeObserved | VerificationEntry | VerificationStarted | VerificationReserved | VerificationObserved | AdaptiveAcceptance) -> AdaptiveHistory:
        event = AdaptiveEvent(schema_id="adaptive_admission_event", schema_version="1.0.0",
            execution_id=history.execution.execution_id, sequence=len(history.events), previous_hash=history.last_hash,
            observation=observation)
        result = replay_adaptive(history.execution, (*history.events, event))
        raw = exact_bytes(event)
        await connection.execute(insert(role_episode_events).values(execution_id=event.execution_id,
            sequence=event.sequence, document=raw, storage_sha256=storage_digest(raw)))
        self.check()
        return result

    async def inspect(self, execution_id: str) -> AdaptiveHistory:
        async with read_transaction(self.sources.engine) as connection:
            return await self._load(connection, execution_id, lock=False)

    async def route(self, execution_id: str, *, expected_history: StateHashRef | None = None) -> AdaptiveHistory:
        """Capture actual native-v7 routing lifecycle around the original owner.

        Start happens before the authoritative transaction; success is recorded
        only after its commit returns. A commit uncertainty is never emitted as
        success. Existing v6/unversioned owners retain their original path.
        The trace is an action observation, *not* a source or State receipt.
        """
        trace = self.verifier_trace
        if not isinstance(trace.snapshot(), TraceRecordV7):
            return await self._route_owner(execution_id, expected_history=expected_history)
        history = await self.inspect(execution_id)
        if history.pending is not None or history.stopped:
            return await self._route_owner(execution_id, expected_history=expected_history)
        if (
            trace.context_ids != (
                history.execution.initial_basis.run_id,
                history.execution.trace_id,
                history.execution.initial_basis.incident_id,
            )
        ):
            raise PersistenceError(
                "ADAPTIVE_TRACE_SCOPE", "native routing trace differs from original owner"
            )
        decision_id = identity("adaptive-decision", execution_id, history.steps)
        handle = trace.begin(
            actor=ComponentActor(kind="component", component_id="adaptive-router"),
            basis=StateBasis(kind="incident_state", state=history.basis),
            operation=RoutingOperation(
                kind="routing",
                policy_id=self.profile.policy.policy_id,
                policy_version=self.profile.policy.policy_version,
                decision_id=decision_id,
            ),
        )
        try:
            actual = await self._route_owner(execution_id, expected_history=expected_history)
            last = actual.events[-1].observation if actual.events else None
            if not isinstance(last, (RouteAdmitted, VerificationEntry)):
                raise PersistenceError("ADAPTIVE_TRACE_ROUTE", "original route not committed")
            admitted = (
                last if isinstance(last, RouteAdmitted)
                else actual.events[-2].observation
            )
            if not isinstance(admitted, RouteAdmitted) or admitted.decision_id != decision_id:
                raise PersistenceError("ADAPTIVE_TRACE_ROUTE", "route decision identity drift")
        except asyncio.CancelledError as cancelled:
            cancel_action(trace, handle, "routing", cancelled)
            raise
        except Exception:
            failure(trace, handle, "routing", status="error", code="OPERATION_ERROR")
            raise
        decision: Literal["retrieve", "replan", "terminal_candidate", "invoke_role"] = (
            "retrieve" if admitted.action == "a3"
            else "replan" if admitted.reason == "replan_needed"
            else "terminal_candidate" if admitted.action in ("a6", "a7")
            else "invoke_role"
        )
        reason: Literal[
            "policy_limit", "uncertainty", "conflict", "missing_information",
            "verification_needed", "policy_terminal",
        ] = (
            "policy_limit" if admitted.reason.endswith("limit")
            else "uncertainty" if admitted.reason == "unknown"
            else "conflict" if admitted.reason == "unchecked_conflict"
            else "missing_information" if admitted.reason == "retrieval_needed"
            else "verification_needed" if admitted.reason == "verification_needed"
            else "policy_terminal"
        )
        trace.finish(
            handle, status="succeeded",
            result=RoutingResult(
                kind="routing", observation="available",
                decision=decision, reason_codes=(reason,),
                related_action_ids=(),
            ),
        )
        return actual

    async def _route_owner(self, execution_id: str, *, expected_history: StateHashRef | None = None) -> AdaptiveHistory:
        async with write_transaction(self.sources.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if expected_history is not None and history.last_hash != expected_history:
                raise PersistenceError("ADAPTIVE_ROUTE_CHANGED", "original workflow progression changed")
            if history.pending is not None:
                raise CommitOutcomeUnknown()
            if history.stopped:
                return history
            state = await _current(connection, history.basis.run_id, history.basis.incident_id, lock=True)
            if not isinstance(state, IncidentState) or bind_incident_state(state) != history.basis:
                raise PersistenceError("ADAPTIVE_STALE", "route requires its original active State")
            ids = history.execution.initial_receipt_ids
            if history.completion is not None:
                assert history.verification is not None
                ids = history.verification.entry.source_receipt_ids
            elif history.events:
                previous = history.events[-1].observation
                assert isinstance(previous, EpisodeObserved)
                prior_route = history.events[-2].observation
                assert isinstance(prior_route, RouteAdmitted)
                child = self._child(child_profile(replay_adaptive(history.execution, history.events[:-2]), prior_route, prior_route.source_receipt_ids))
                actual = await child._store.load(connection, previous.child_execution_id, lock=False)
                ids = await child._receipt_ids(connection, actual)
            current_ids = []
            for rid in ids:
                receipt = await _known(connection, rid)
                if receipt is None:
                    raise PersistenceError("ADAPTIVE_SOURCE_MISSING", "owned source selection unavailable")
                if receipt.basis == history.basis:
                    current_ids.append(rid)
            ids = tuple(current_ids)
            await self._sources(connection, ids, history.basis)
            detached = parse_incident_state(source_snapshot(state))
            before = rfc8785.dumps(detached.model_dump(mode="json"))
            facts = RoutingFacts.model_validate(source_snapshot(self.deriver.derive(detached)))
            if rfc8785.dumps(detached.model_dump(mode="json")) != before:
                raise PersistenceError("ADAPTIVE_DERIVER_MUTATION", "deriver mutated its State observation")
            self.check()
            decision = choose_action(state, facts, self.profile.policy, agent_calls=history.provider_calls, steps=history.steps)
            await self._sources(connection, ids, history.basis)
            decision_id = identity("adaptive-decision", execution_id, history.steps)
            selected = decision.action in ("a1", "a2", "a3", "a4")
            counter: Literal["retrieval", "replan"] | None = "retrieval" if decision.action == "a3" else "replan" if decision.reason == "replan_needed" else None
            receipt_id = identity("adaptive-counter", execution_id, history.steps) if counter else None
            after = history.basis
            if counter is not None:
                assert receipt_id is not None
                delta = StateDelta(schema_id="state_delta", schema_version="1.0.0", delta_id=receipt_id,
                    run_id=state.run_id, incident_id=state.incident_id, from_state_version=state.state_version,
                    to_state_version=state.state_version + 1, actor=DeltaActor(kind="service", actor_id=self.owner_id, role=None),
                    cause="Owned adaptive " + counter + " episode admission.", created_at=self.clock(),
                    transition_rules_version=TRANSITION_RULES_VERSION,
                    references=DeltaReferences(evidence_refs=(), sop_refs=(), digital_twin_refs=()),
                    changes=(IncrementRoutingCounter(op="increment_routing_counter", counter=counter),))
                async def transition(conn: AsyncConnection, current: IncidentState) -> tuple[IncidentState, AuditArtifact | None]:
                    return apply_state_delta(current, delta), None
                committed = await self._state._commit_on(connection, history.basis, delta, receipt_id, transition, lambda row: row is None)
                after = committed.after
            route = RouteAdmitted(kind="route_admitted", decision_id=decision_id, before=history.basis, after=after,
                facts=facts, action=decision.action, reason=decision.reason,
                child_execution_id=identity("adaptive-child", execution_id, history.steps) if selected else None,
                child_profile_hash=None, counter_receipt_id=receipt_id, source_receipt_ids=ids,
                remaining_calls=self.profile.policy.max_agent_calls - history.provider_calls,
                remaining_handlers=self.profile.max_handler_calls - history.handler_calls,
                disposition="episode_pending" if selected else "handoff_proposal" if decision.action == "a7" else "verification_pending" if decision.action == "a5" else "terminal_candidate" if history.completion is not None and history.completion.completed.decision is not None else "acceptance_required")
            if selected:
                profile = child_profile(history, route, ids)
                child = self._child(profile)
                assert route.child_execution_id is not None
                header = SingleRoleExecution(schema_id="owned_role_episode_execution", schema_version="5.0.0",
                    execution_id=route.child_execution_id, owner_id=self.owner_id,
                    trace_id=identity("adaptive-trace", decision_id, 0), initial_basis=after,
                    profile=profile, profile_hash=digest(exact_bytes(profile)))
                raw = exact_bytes(header)
                await connection.execute(insert(role_episode_executions).values(execution_id=header.execution_id,
                    run_id=after.run_id, incident_id=after.incident_id, state_version=after.state_version,
                    document=raw, storage_sha256=storage_digest(raw)))
                await child._store.append(connection, child._store.replay(header, ()), EpisodeAdmitted(
                    kind="episode_admitted", episode_id=identity("episode", header.execution_id, 0), ordinal=0,
                    before=after, after=after, counter_receipt_id=None))
                route = route.model_copy(update={"child_profile_hash": header.profile_hash})
            result = await self._append(connection, history, route)
            if route.action == "a5":
                from dataclasses import replace

                from incident_platform.persistence.adaptive_acceptance import (
                    prepare_entry,
                    source_request,
                )
                from incident_platform.persistence.terminal_sources import load_terminal_sources
                entry = await prepare_entry(self, connection, result)
                provisional = replace(result, verification=entry)
                request = source_request(provisional)
                loaded = await load_terminal_sources(self.sources, connection, request)
                material = loaded.material(request)
                entry = entry.model_copy(update={"entry": entry.entry.model_copy(update={"source_material": material.decode()})})
                result = await self._append(connection, result, entry)
                fresh = await load_terminal_sources(self.sources, connection, request)
                if fresh.material(request) != material:
                    raise PersistenceError("ADAPTIVE_SOURCE_DRIFT", "source changed during original entry")
            self.check()
            return result

    async def resolve(self, execution_id: str, *, decision_id: str | None = None) -> AdaptiveHistory:
        """Reconcile actual child outcomes without a model/tool dispatch or caller verdict."""
        async with write_transaction(self.sources.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            route = history.pending
            if route is None:
                return history
            if decision_id is not None and route.decision_id != decision_id:
                raise PersistenceError("ADAPTIVE_ROUTE_CHANGED", "original admitted decision required")
            if route.action == "a5":
                raise CommitOutcomeUnknown()
            prefix = replay_adaptive(history.execution, history.events[:-1])
            child = self._child(child_profile(prefix, route, route.source_receipt_ids))
            assert route.child_execution_id is not None
            actual = await child._store.load(connection, route.child_execution_id, lock=True)
            outcome = child_outcome(actual)
            if outcome is None:
                raise CommitOutcomeUnknown()
            return await self._append(connection, history, EpisodeObserved(kind="episode_observed",
                child_execution_id=route.child_execution_id, child_last_hash=actual.last_hash,
                after=actual.basis, provider_calls=actual.provider_calls, handler_calls=actual.handler_calls, outcome=outcome))

    async def run_pending(self, execution_id: str, *, decision_id: str | None = None) -> AdaptiveHistory:
        """Execute only a fresh reserved child; recovery never repeats an observed call."""
        history = await self.inspect(execution_id)
        route = history.pending
        if route is None:
            return history
        if decision_id is not None and route.decision_id != decision_id:
            raise PersistenceError("ADAPTIVE_ROUTE_CHANGED", "original admitted decision required")
        if route.action == "a5":
            from incident_platform.persistence.adaptive_acceptance import accept
            return await accept(self, execution_id)
        prefix = replay_adaptive(history.execution, history.events[:-1])
        child = self._child(child_profile(prefix, route, route.source_receipt_ids))
        assert route.child_execution_id is not None
        actual = await child.inspect(route.child_execution_id)
        if len(actual.events) != 1:
            # An owned partial invocation may already have produced effects.
            return await self.resolve(execution_id, decision_id=decision_id)
        while True:
            observed = await child.invoke(route.child_execution_id)
            current_child = await child.inspect(route.child_execution_id)
            if child_outcome(current_child) is not None:
                break
            if observed.tool_requests:
                await child.execute_tool(route.child_execution_id, observed.call_id)
                await child.commit_tool(route.child_execution_id, observed.call_id)
                refreshed = await child.refresh(route.child_execution_id, observed.call_id)
                if child_outcome(refreshed) is not None:
                    break
            else:
                await child.consume(route.child_execution_id, observed.call_id,
                    identity("adaptive-response", observed.call_id, 0))
                break
        return await self.resolve(execution_id, decision_id=decision_id)
