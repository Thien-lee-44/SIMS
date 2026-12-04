"""Save routing choices and step reservations for adaptive runs."""

from collections.abc import Callable
from typing import Literal

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.route_choices import (
    ROUTE_ASSESS,
    ROUTE_CHECK_EVIDENCE,
    ROUTE_HANDOFF,
    ROUTE_PLAN,
    ROUTE_READ_SOURCES,
    ROUTE_VERIFY,
)
from incident_platform.agents.router import RoutingFacts, RoutingRules, choose_action
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.inference.port import InferenceAdapter
from incident_platform.persistence.adaptive.adaptive_role_call import (
    SingleRoleStore,
    child_outcome,
    child_profile,
)
from incident_platform.persistence.adaptive.adaptive_role_records import (
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.adaptive.adaptive_run_records import (
    ROUTE_FINISH_CANDIDATE,
    ROUTE_HANDOFF_PROPOSAL,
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
from incident_platform.persistence.decisions.final_decision_commands import _current
from incident_platform.persistence.errors import (
    ADAPTIVE_INSTALLATION_DRIFT,
    ADAPTIVE_SOURCE_DRIFT,
    ADAPTIVE_SOURCE_MISSING,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.observation_records import read_observation
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import checked_id
from incident_platform.persistence.roles.role_episode_records import EpisodeAdmitted
from incident_platform.persistence.roles.role_execution_records import digest, role_record_id
from incident_platform.persistence.roles.role_history_store import _stored
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_producer import RoleEpisodeRunner
from incident_platform.persistence.schema import role_episode_events, role_episode_executions
from incident_platform.persistence.state_rows import read_state_row, state_from_row
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.delta import (
    INCREMENT_ROUTING_COUNTER,
    REPLAN_COUNTER,
    RETRIEVAL_COUNTER,
    STATE_DELTA_KIND,
    DeltaActor,
    DeltaReferences,
    IncrementRoutingCounter,
    StateDelta,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE, apply_state_delta
from incident_platform.tracing.session import TraceSession


class AdaptiveAdmissionStore:
    def __init__(self, sources: SourceObservationStore, *, service_id: str,
                 profile: AdaptiveAdmissionProfile, routing_rules: RoutingRules,
                 children: Callable[[SingleRoleProfile], RoleEpisodeRunner], verifier_adapter: InferenceAdapter, verifier_trace: TraceSession, clock: Callable[[], str]) -> None:
        self.sources, self.service_id = sources, checked_id(service_id)
        self.profile = AdaptiveAdmissionProfile.model_validate(copy_source_values(profile))
        self.routing_rules, self.children, self.clock = routing_rules, children, clock
        self.verifier_adapter = verifier_adapter
        self.verifier_trace = verifier_trace
        self._profile_bytes = write_model_json(self.profile)
        self._installed = (sources, sources.engine, routing_rules, children, verifier_adapter, verifier_trace)
        self._state = PostgresStore(sources.engine)

    def check(self) -> None:
        if (write_model_json(AdaptiveAdmissionProfile.model_validate(copy_source_values(self.profile))) != self._profile_bytes
            or any(a is not b for a, b in zip(self._installed, (self.sources, self.sources.engine, self.routing_rules, self.children, self.verifier_adapter, self.verifier_trace), strict=True))):
            raise PersistenceError(ADAPTIVE_INSTALLATION_DRIFT, "original adaptive installation changed")
        if self.verifier_adapter.provider != self.profile.episode.model.provider or self.verifier_trace.read_trace().limits != self.profile.episode.trace_limits:
            raise PersistenceError(ADAPTIVE_INSTALLATION_DRIFT, "actual verifier resources differ")

    def matches_profile(self, profile: AdaptiveAdmissionProfile) -> bool:
        return write_model_json(profile) == self._profile_bytes

    async def active(self, connection: AsyncConnection, basis: StateBinding) -> IncidentState:
        state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
        if not isinstance(state, IncidentState) or bind_incident_state(state) != basis:
            raise PersistenceError("ADAPTIVE_STALE", "original active State required")
        return state

    def _child(self, profile: SingleRoleProfile) -> RoleEpisodeRunner:
        self.check()
        expected = write_model_json(profile)
        producer = self.children(SingleRoleProfile.model_validate(copy_source_values(profile)))
        if (not isinstance(producer, RoleEpisodeRunner) or not isinstance(producer._store, SingleRoleStore)
            or producer._store.sources is not self.sources
            or producer._store.service_id != self.service_id or write_model_json(producer._store.profile) != expected):
            raise PersistenceError("ADAPTIVE_CHILD_RESERVATION_MISMATCH", "actual installed child differs from parent reservation")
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
        """Keep the original admission with its permanent workflow reference."""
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
            raise PersistenceError("ADAPTIVE_INITIAL_STATE", "Start with an active incident without earlier routing steps.")
        basis = bind_incident_state(state)
        await self._sources(connection, ids, basis)
        header = AdaptiveExecution(schema_id=RoleRecordKind.ADAPTIVE_RUN,
            execution_id=execution_id, service_id=self.service_id, trace_id=trace_id, initial_basis=basis,
            initial_receipt_ids=ids, profile=self.profile, profile_hash=digest(self._profile_bytes))
        raw = write_model_json(header)
        await connection.execute(insert(role_episode_executions).values(execution_id=execution_id,
            run_id=run_id, incident_id=incident_id, state_version=state.state_version,
            document=raw, storage_sha256=hash_bytes(raw)))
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
            raise PersistenceError("ADAPTIVE_MISSING", "The adaptive run record is missing.")
        header = _stored(row, AdaptiveExecution)
        if ((header.execution_id, header.initial_basis.run_id, header.initial_basis.incident_id, header.initial_basis.state_version)
            != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])
            or header.service_id != self.service_id or write_model_json(header.profile) != self._profile_bytes):
            raise PersistenceError("ADAPTIVE_RUN_SETTINGS_MISMATCH", "The indexed run differs from the installed run or profile.")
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
                state = state_from_row(await read_state_row(connection, observed.before))
                decision = choose_action(state, observed.facts, self.profile.policy, agent_calls=prefix.provider_calls, steps=prefix.steps)
                if (decision.action, decision.reason) != (observed.action, observed.reason):
                    raise PersistenceError("ADAPTIVE_ROUTE", "saved route differs from exact original policy")
                if observed.counter_receipt_id is not None:
                    receipt = await self._state._receipt(connection, observed.counter_receipt_id)
                    expected_counter: Literal["retrieval", "replan"] = RETRIEVAL_COUNTER if observed.action == ROUTE_READ_SOURCES else REPLAN_COUNTER
                    if (receipt is None or receipt.before != observed.before or receipt.after != observed.after
                        or receipt.delta.actor.kind != "service" or receipt.delta.actor.actor_id != self.service_id
                        or receipt.delta.changes != (IncrementRoutingCounter(op=INCREMENT_ROUTING_COUNTER, counter=expected_counter),)):
                        raise PersistenceError("ADAPTIVE_COUNTER", "actual original admission counter required")
                if observed.child_execution_id is not None:
                    child = self._child(child_profile(prefix, observed, observed.source_receipt_ids))
                    actual = await child._store.load(connection, observed.child_execution_id, lock=False)
                    if (actual.execution.initial_basis != observed.after or not isinstance(actual.execution, SingleRoleExecution)
                        or actual.execution.profile_hash != observed.child_profile_hash):
                        raise PersistenceError("ADAPTIVE_CHILD", "actual child differs from reserved basis/profile")
            elif isinstance(observed, EpisodeObserved):
                step = prefix.step_to_finish
                assert step is not None
                before_route = replay_adaptive(header, events[:index - 1])
                child = self._child(child_profile(before_route, step, step.source_receipt_ids))
                actual = await child._store.load(connection, observed.child_execution_id, lock=False)
                if (actual.last_hash, actual.basis, actual.provider_calls, actual.handler_calls, child_outcome(actual)) != (
                    observed.child_last_hash, observed.after, observed.provider_calls, observed.handler_calls, observed.outcome):
                    raise PersistenceError("ADAPTIVE_COMPLETION", "The child run is missing its saved result.")
            elif isinstance(observed, VerificationEntry):
                from incident_platform.persistence.adaptive.adaptive_run_acceptance import (
                    prepare_entry,
                )
                expected = await prepare_entry(self, connection, prefix)
                expected = expected.model_copy(update={"entry": expected.entry.model_copy(update={"source_material": observed.entry.source_material})})
                if write_model_json(expected) != write_model_json(observed):
                    raise PersistenceError("ADAPTIVE_PLANNING_RESULT_MISMATCH", "original planning child scope/candidate differs")
        if history.verification is not None:
            from incident_platform.persistence.adaptive.adaptive_run_acceptance import (
                check_saved_verification,
            )
            check_saved_verification(history, state_from_row(await read_state_row(connection, history.basis)))
        self.check()
        return history

    async def _append(self, connection: AsyncConnection, history: AdaptiveHistory,
                      observation: RouteAdmitted | EpisodeObserved | VerificationEntry | VerificationStarted | VerificationReserved | VerificationObserved | AdaptiveAcceptance) -> AdaptiveHistory:
        event = AdaptiveEvent(schema_id=RoleRecordKind.ADAPTIVE_STEP,
            execution_id=history.execution.execution_id, sequence=len(history.events), previous_hash=history.last_hash,
            observation=observation)
        result = replay_adaptive(history.execution, (*history.events, event))
        raw = write_model_json(event)
        await connection.execute(insert(role_episode_events).values(execution_id=event.execution_id,
            sequence=event.sequence, document=raw, storage_sha256=hash_bytes(raw)))
        self.check()
        return result

    async def inspect(self, execution_id: str) -> AdaptiveHistory:
        async with read_transaction(self.sources.engine) as connection:
            return await self._load(connection, execution_id, lock=False)

    async def route(self, execution_id: str, *, expected_history: StateHashRef | None = None) -> AdaptiveHistory:
        async with write_transaction(self.sources.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if expected_history is not None and history.last_hash != expected_history:
                raise PersistenceError("ADAPTIVE_ROUTE_CHANGED", "original workflow progression changed")
            if history.step_to_finish is not None:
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
                receipt = await read_observation(connection, rid)
                if receipt is None:
                    raise PersistenceError(ADAPTIVE_SOURCE_MISSING, "The selected source records are unavailable.")
                if receipt.basis == history.basis:
                    current_ids.append(rid)
            ids = tuple(current_ids)
            await self._sources(connection, ids, history.basis)
            detached = parse_incident_state(copy_source_values(state))
            before = write_stable_json(detached.model_dump(mode="json"))
            facts = RoutingFacts.model_validate(copy_source_values(self.routing_rules.facts_from_state(detached)))
            if write_stable_json(detached.model_dump(mode="json")) != before:
                raise PersistenceError("ROUTING_READER_CHANGED_STATE", "the routing facts reader changed its copy of the incident state")
            self.check()
            decision = choose_action(state, facts, self.profile.policy, agent_calls=history.provider_calls, steps=history.steps)
            await self._sources(connection, ids, history.basis)
            decision_id = role_record_id("adaptive-decision", execution_id, history.steps)
            selected = decision.action in (ROUTE_ASSESS, ROUTE_CHECK_EVIDENCE, ROUTE_READ_SOURCES, ROUTE_PLAN)
            counter: Literal["retrieval", "replan"] | None = RETRIEVAL_COUNTER if decision.action == ROUTE_READ_SOURCES else REPLAN_COUNTER if decision.reason == "replan_needed" else None
            receipt_id = role_record_id("adaptive-counter", execution_id, history.steps) if counter else None
            after = history.basis
            if counter is not None:
                assert receipt_id is not None
                delta = StateDelta(schema_id=STATE_DELTA_KIND, delta_id=receipt_id,
                    run_id=state.run_id, incident_id=state.incident_id, from_state_version=state.state_version,
                    to_state_version=state.state_version + 1, actor=DeltaActor(kind="service", actor_id=self.service_id, role=None),
                    cause="Start the adaptive " + counter + " role step.", created_at=self.clock(),
                    change_rule=OPEN_INCIDENT_CHANGE_RULE,
                    references=DeltaReferences(evidence_refs=(), sop_refs=(), digital_twin_refs=()),
                    changes=(IncrementRoutingCounter(op=INCREMENT_ROUTING_COUNTER, counter=counter),))
                async def transition(conn: AsyncConnection, current: IncidentState) -> tuple[IncidentState, AuditArtifact | None]:
                    return apply_state_delta(current, delta), None
                committed = await self._state._commit_on(connection, history.basis, delta, receipt_id, transition, lambda row: row is None)
                after = committed.after
            route = RouteAdmitted(kind="route_admitted", decision_id=decision_id, before=history.basis, after=after,
                facts=facts, action=decision.action, reason=decision.reason,
                child_execution_id=role_record_id("adaptive-child", execution_id, history.steps) if selected else None,
                child_profile_hash=None, counter_receipt_id=receipt_id, source_receipt_ids=ids,
                remaining_calls=self.profile.policy.max_agent_calls - history.provider_calls,
                remaining_handlers=self.profile.max_handler_calls - history.handler_calls,
                disposition="role_ready" if selected else ROUTE_HANDOFF_PROPOSAL if decision.action == ROUTE_HANDOFF else "verify_plan_next" if decision.action == ROUTE_VERIFY else ROUTE_FINISH_CANDIDATE if history.completion is not None and history.completion.completed.decision is not None else "acceptance_required")
            if selected:
                profile = child_profile(history, route, ids)
                child = self._child(profile)
                assert route.child_execution_id is not None
                header = SingleRoleExecution(schema_id=RoleRecordKind.CHILD_RUN,
                    execution_id=route.child_execution_id, service_id=self.service_id,
                    trace_id=role_record_id("adaptive-trace", decision_id, 0), initial_basis=after,
                    profile=profile, profile_hash=digest(write_model_json(profile)))
                raw = write_model_json(header)
                await connection.execute(insert(role_episode_executions).values(execution_id=header.execution_id,
                    run_id=after.run_id, incident_id=after.incident_id, state_version=after.state_version,
                    document=raw, storage_sha256=hash_bytes(raw)))
                await child._store.append(connection, child._store.replay(header, ()), EpisodeAdmitted(
                    kind="episode_admitted", episode_id=role_record_id("episode", header.execution_id, 0), ordinal=0,
                    before=after, after=after, counter_receipt_id=None))
                route = route.model_copy(update={"child_profile_hash": header.profile_hash})
            result = await self._append(connection, history, route)
            if route.action == ROUTE_VERIFY:
                from dataclasses import replace

                from incident_platform.persistence.adaptive.adaptive_run_acceptance import (
                    prepare_entry,
                    source_request,
                )
                from incident_platform.persistence.decisions.final_decision_sources import (
                    load_decision_sources,
                )
                entry = await prepare_entry(self, connection, result)
                provisional = replace(result, verification=entry)
                request = source_request(provisional)
                loaded = await load_decision_sources(self.sources, connection, request)
                material = loaded.material(request)
                entry = entry.model_copy(update={"entry": entry.entry.model_copy(update={"source_material": material.decode()})})
                result = await self._append(connection, result, entry)
                checked_sources = await load_decision_sources(self.sources, connection, request)
                if checked_sources.material(request) != material:
                    raise PersistenceError(ADAPTIVE_SOURCE_DRIFT, "source changed during original entry")
            self.check()
            return result

    async def resolve(self, execution_id: str, *, decision_id: str | None = None) -> AdaptiveHistory:
        """Read the saved result of the selected role and update the routing history."""
        async with write_transaction(self.sources.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            route = history.step_to_finish
            if route is None:
                return history
            if decision_id is not None and route.decision_id != decision_id:
                raise PersistenceError("ADAPTIVE_ROUTE_CHANGED", "original admitted decision required")
            if route.action == ROUTE_VERIFY:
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

    async def run_reserved_step(self, execution_id: str, *, decision_id: str | None = None) -> AdaptiveHistory:
        """Execute a newly reserved child run. Recovery reads calls already made."""
        history = await self.inspect(execution_id)
        route = history.step_to_finish
        if route is None:
            return history
        if decision_id is not None and route.decision_id != decision_id:
            raise PersistenceError("ADAPTIVE_ROUTE_CHANGED", "original admitted decision required")
        if route.action == ROUTE_VERIFY:
            from incident_platform.persistence.adaptive.adaptive_run_acceptance import accept
            return await accept(self, execution_id)
        prefix = replay_adaptive(history.execution, history.events[:-1])
        child = self._child(child_profile(prefix, route, route.source_receipt_ids))
        assert route.child_execution_id is not None
        actual = await child.inspect(route.child_execution_id)
        if len(actual.events) != 1:
            # An interrupted call may already have made changes.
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
                    role_record_id("adaptive-response", observed.call_id, 0))
                break
        return await self.resolve(execution_id, decision_id=decision_id)
