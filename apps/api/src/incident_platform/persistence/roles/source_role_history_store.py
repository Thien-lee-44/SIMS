"""Keep role progress and accepted state changes together in PostgreSQL."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from sqlalchemy import insert, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.responses import DomainGate, RoleProposal
from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
    RoleId,
)
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.route_choices import ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF
from incident_platform.agents.router import (
    AdaptivePolicy,
    RoutingFacts,
    RoutingRules,
    choose_action,
    role_for_route,
)
from incident_platform.agents.state_session import role_actor
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B3, B4
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.runs.check_attempt_output import CaseOutputCheck
from incident_platform.experiments.runs.model_calls import CaseModelCalls
from incident_platform.experiments.sources.source_reads import CaseSourceReader
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.output.check_source_claims import parse_observed_verifier_result
from incident_platform.output.check_source_read_proofs import validate_observed_output
from incident_platform.output.full_model import FullRecord
from incident_platform.output.model import OutputKind
from incident_platform.output.planning_evidence import read_planning_candidate
from incident_platform.output.source_output_checks import _claim_material
from incident_platform.persistence.adaptive.routing_progress import write_route_progress
from incident_platform.persistence.associations import AuditArtifact
from incident_platform.persistence.decisions.final_decision_commands import _current
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import checked_bytes, checked_id
from incident_platform.persistence.roles.role_execution_records import digest, role_record_id
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.source_output_check_records import (
    observed_acceptance_record,
)
from incident_platform.persistence.roles.source_role_records import (
    ObservedAcceptanceCompleted,
    ObservedRoleEvent,
    ObservedRoleExecution,
    ObservedRoleProfile,
    ObservedRoleReserved,
    ObservedRoleRound,
    ObservedRouting,
    load_observed_role_response,
    roles_for_saved_settings,
)
from incident_platform.persistence.schema import role_run_events, role_runs
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import (
    INCREMENT_ROUTING_COUNTER,
    REPLAN_COUNTER,
    RETRIEVAL_COUNTER,
    STATE_DELTA_KIND,
    SetRecommendation,
    StateDelta,
)
from incident_platform.state.model import PLAN_UNCERTAIN, IncidentState
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE, apply_state_delta
from incident_platform.tracing.run_logs import LOG_EVENT_ROUTE_CHOSEN, write_run_log


@dataclass(frozen=True)
class ObservedRoleHistory:
    execution: ObservedRoleExecution
    events: tuple[ObservedRoleEvent, ...]

    @property
    def acceptance(self) -> ObservedAcceptanceCompleted | None:
        return next((event.observation for event in reversed(self.events)
                     if isinstance(event.observation, ObservedAcceptanceCompleted)), None)

    @property
    def routing(self) -> ObservedRouting | None:
        return next((event.observation for event in reversed(self.events)
                     if isinstance(event.observation, ObservedRouting)), None)

    @property
    def reserved_role(self) -> ObservedRoleReserved | None:
        reservation = None
        for event in self.events:
            item = event.observation
            if isinstance(item, ObservedRoleReserved):
                reservation = item
            elif isinstance(item, ObservedAcceptanceCompleted) or (
                isinstance(item, ObservedRoleRound) and item.complete
            ):
                reservation = None
        return reservation


class RoutingFactsReader(Protocol):
    async def read_routing_facts(
        self, state: IncidentState, history: ObservedRoleHistory, sources: CaseSourceReader | None,
    ) -> RoutingFacts: ...


@dataclass(frozen=True)
class ReadStateRoutingFacts:
    routing_rules: RoutingRules

    async def read_routing_facts(
        self, state: IncidentState, history: ObservedRoleHistory, sources: CaseSourceReader | None,
    ) -> RoutingFacts:
        return self.routing_rules.facts_from_state(state)


def role_allows_proposal(role: RoleDefinition, proposal: RoleProposal) -> bool:
    if not isinstance(proposal.gate, DomainGate) or proposal.delta.actor != role_actor(role):
        return False
    # The separate verification step decides whether a recommendation has support.
    return all(
        change.op in role.allowed_operations
        and (not isinstance(change, SetRecommendation)
             or change.recommendation_verification.verification_status == PLAN_UNCERTAIN)
        for change in proposal.delta.changes
    )


def _stored[T: FullRecord](row: RowMapping, model: type[T]) -> T:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    value = model.model_validate(strict_json_loads(raw))
    if write_model_json(value) != raw:
        raise PersistenceError("OBSERVED_ROLE_STORAGE", "saved role record does not match its required format")
    return value


class SourceRoleHistoryStore:
    def __init__(self, store: PostgresStore, *, service_id: str,
                 profile: ObservedRoleProfile, calls: CaseModelCalls | None,
                 clock: Callable[[], str]) -> None:
        self.store, self.engine = store, store.engine
        self.service_id = checked_id(service_id)
        self.profile = ObservedRoleProfile.model_validate(profile)
        self._original_model_calls = None if calls is None else calls._calls
        self._resources = None if calls is None else calls.resources
        self._calls = calls
        self.clock = clock
        self._profile_bytes = write_model_json(self.profile)
        self._roles = (
            {role.role_id: role for role in roles_for_saved_settings(self.profile.roles)}
            if self.profile.roles else {}
        )
        if calls is not None and calls.resources.max_calls != self.profile.max_agent_calls:
            raise ValueError("role and model call limits differ")

    def role_for(self, role_id: RoleId) -> RoleDefinition:
        try:
            return self._roles[role_id]
        except KeyError as error:
            raise ValueError("role is missing from the installed settings") from error

    def _original_calls(self, calls: CaseModelCalls | None) -> None:
        if (calls is None or self.store.engine is not self.engine or write_model_json(self.profile) != self._profile_bytes
            or calls._calls is not self._original_model_calls or calls.resources != self._resources or not calls.settled):
            raise ValueError("the next step needs the original model calls to finish")
        self._calls = calls

    async def create(self, execution_id: str, basis: StateBinding, trace_id: str) -> ObservedRoleHistory:
        execution = ObservedRoleExecution(schema_id=RoleRecordKind.COMPARISON_RUN,
            execution_id=checked_id(execution_id), service_id=self.service_id, trace_id=checked_id(trace_id),
            initial_basis=basis, profile=self.profile, profile_hash=digest(write_model_json(self.profile)))
        async with write_transaction(self.engine) as connection:
            await self._active(connection, basis)
            existing = (await connection.execute(select(role_runs).where(
                role_runs.c.execution_id == execution.execution_id))).mappings().one_or_none()
            if existing is not None:
                if _stored(existing, ObservedRoleExecution) != execution:
                    raise ValueError("execution identity already belongs to different original inputs")
                return await self._load(connection, execution.execution_id, lock=False)
            raw = write_model_json(execution)
            await connection.execute(insert(role_runs).values(execution_id=execution.execution_id,
                run_id=basis.run_id, incident_id=basis.incident_id, state_version=basis.state_version,
                document=raw, storage_sha256=hash_bytes(raw)))
        return ObservedRoleHistory(execution, ())

    async def _load(self, connection: AsyncConnection, execution_id: str, *, lock: bool,
                    artifacts: dict[str, bytes] | None = None) -> ObservedRoleHistory:
        query = select(role_runs).where(role_runs.c.execution_id == checked_id(execution_id))
        row = (await connection.execute(query.with_for_update() if lock else query)).mappings().one()
        execution = _stored(row, ObservedRoleExecution)
        if (execution.execution_id, execution.initial_basis.run_id, execution.initial_basis.incident_id,
            execution.initial_basis.state_version) != (
            row["execution_id"], row["run_id"], row["incident_id"], row["state_version"]
        ):
            raise ValueError("execution relational scope differs from original document")
        if execution.service_id != self.service_id or execution.profile != self.profile:
            raise ValueError("the saved run belongs to a different role service")
        rows = (await connection.execute(select(role_run_events).where(
            role_run_events.c.execution_id == execution_id).order_by(role_run_events.c.sequence))).mappings().all()
        events = tuple(_stored(item, ObservedRoleEvent) for item in rows)
        if any((event.execution_id, event.sequence) != (row["execution_id"], row["sequence"])
               for event, row in zip(events, rows, strict=True)):
            raise ValueError("The role history index does not match the saved record.")
        previous = digest(write_model_json(execution))
        for index, event in enumerate(events):
            if (event.execution_id, event.sequence, event.previous_hash) != (execution_id, index, previous):
                raise ValueError("The role history has a missing entry or a hash that does not match.")
            previous = digest(write_model_json(event))
            item = event.observation
            if isinstance(item, ObservedRoleReserved):
                receipts: tuple[str, ...] = () if item.receipt_id is None else (item.receipt_id,)
                position, after = item.before, item.basis
            elif isinstance(item, ObservedRoleRound):
                receipts, position, after = item.receipt_ids, item.before, item.after
            else:
                continue
            for receipt_id in receipts:
                receipt = await self.store._receipt(connection, receipt_id)
                if receipt is None or receipt.before != position:
                    raise ValueError("the recorded role changes are missing")
                position = receipt.after
            if position != after:
                raise ValueError("the role history does not match the saved state changes")
        if artifacts is not None:
            artifacts["role/execution.json"] = checked_bytes(row["document"], row["storage_sha256"])
            artifacts.update({f"role/events/{item['sequence']:08d}.json":
                              checked_bytes(item["document"], item["storage_sha256"]) for item in rows})
        return ObservedRoleHistory(execution, events)

    async def inspect(self, execution_id: str) -> ObservedRoleHistory:
        async with read_transaction(self.engine) as connection:
            return await self._load(connection, execution_id, lock=False)

    async def artifacts(self, execution_id: str) -> dict[str, bytes]:
        """Read the original saved bytes. Exports cannot populate the store."""
        result: dict[str, bytes] = {}
        async with read_transaction(self.engine) as connection:
            await self._load(connection, execution_id, lock=False, artifacts=result)
        return result

    async def _active(self, connection: AsyncConnection, basis: StateBinding) -> IncidentState:
        state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
        if not isinstance(state, IncidentState) or bind_incident_state(state) != basis:
            raise ValueError("original active State changed")
        return state

    async def _append(self, connection: AsyncConnection, history: ObservedRoleHistory,
                      observation: ObservedRoleReserved | ObservedRoleRound | ObservedRouting | ObservedAcceptanceCompleted,
                      ) -> ObservedRoleHistory:
        event = ObservedRoleEvent(schema_id=RoleRecordKind.COMPARISON_STEP,
            execution_id=history.execution.execution_id, sequence=len(history.events),
            previous_hash=digest(write_model_json(history.events[-1] if history.events else history.execution)),
            observation=observation)
        raw = write_model_json(event)
        await connection.execute(insert(role_run_events).values(execution_id=event.execution_id,
            sequence=event.sequence, document=raw, storage_sha256=hash_bytes(raw)))
        return ObservedRoleHistory(history.execution, (*history.events, event))

    async def start_role(self, execution_id: str, role_id: RoleId | None) -> ObservedRoleHistory:
        self._original_calls(self._calls)
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if history.reserved_role is not None or (history.acceptance is not None and self.profile.configuration != B4):
                raise ValueError("A role reservation is still open or the run has finished.")
            route = None
            if self.profile.configuration == B4:
                latest = history.events[-1].observation if history.events else None
                if not isinstance(latest, ObservedRouting):
                    raise ValueError("B4 role must match the last recorded routing decision")
                route = latest
                target = role_for_route(route.action)
                if target is None or role_id != target:
                    raise ValueError("B4 role must match the last recorded routing decision")
            else:
                finished_roles = sum(
                    isinstance(event.observation, ObservedRoleRound) and event.observation.complete
                    for event in history.events
                )
                if self.profile.configuration == B3:
                    if finished_roles >= len(ROLE_SET) or role_id != ROLE_SET[finished_roles].role_id:
                        raise ValueError("B3 must execute exactly the fixed five-role sequence")
                elif finished_roles or role_id is not None:
                    raise ValueError("B2 has exactly one single-agent stage")
            initial = history.execution.initial_basis
            state = await _current(connection, initial.run_id, initial.incident_id, lock=True)
            if not isinstance(state, IncidentState):
                raise ValueError("this role needs an active incident")
            before = bind_incident_state(state)
            if route is not None and route.facts.basis != before:
                raise ValueError("the incident state changed after routing")
            assert self._calls is not None
            if len(self._calls.prefix) >= self.profile.max_agent_calls:
                raise ValueError("the run reached its model call limit")
            counter: Literal["retrieval", "replan"] | None = (
                RETRIEVAL_COUNTER if role_id == ROLE_SOP_CONTEXT_RETRIEVAL else
                REPLAN_COUNTER if route is not None and route.reason == "replan_needed" else None
            )
            receipt_id = None
            if counter is not None:
                current_count = getattr(state.routing_metadata, counter + "_count")
                limit = self.profile.run_limits.max_retrievals if counter == RETRIEVAL_COUNTER else self.profile.run_limits.max_replans
                if current_count >= limit:
                    raise ValueError("original role episode budget exhausted")
                receipt_id = role_record_id("observed-admission", execution_id, len(history.events))
                delta = StateDelta.model_validate({"schema_id": STATE_DELTA_KIND,
                    "delta_id": receipt_id, "run_id": state.run_id, "incident_id": state.incident_id,
                    "from_state_version": state.state_version, "to_state_version": state.state_version + 1,
                    "actor": {"kind": "service", "actor_id": self.service_id, "role": None},
                    "cause": "Start the recorded " + counter + " role step.", "created_at": self.clock(),
                    "change_rule": OPEN_INCIDENT_CHANGE_RULE,
                    "references": {"evidence_refs": (), "sop_refs": (), "digital_twin_refs": ()},
                    "changes": ({"op": INCREMENT_ROUTING_COUNTER, "counter": counter},)})

                async def admission(_connection: AsyncConnection, current: IncidentState) -> tuple[IncidentState, AuditArtifact | None]:
                    return apply_state_delta(current, delta), None

                await self.store._commit_on(connection, before, delta, receipt_id, admission, lambda row: row is None)
                state = apply_state_delta(state, delta)
            return await self._append(connection, history, ObservedRoleReserved(kind="role_reserved",
                role_id=role_id, before=before, basis=bind_incident_state(state), receipt_id=receipt_id,
                call_offset=len(self._calls.prefix)))

    async def consume_response(self, execution_id: str, role_id: RoleId | None, call_id: str, *,
                               calls: CaseModelCalls, sources: CaseSourceReader,
                               receipt_ids: tuple[str, ...] = ()) -> ObservedRoleRound:
        self._original_calls(calls)
        calls.require_current_sources(sources)
        await calls.verify_call_selection(call_id)
        prefix = calls.prefix
        if not prefix or prefix[-1].request.call_id != call_id:
            raise ValueError("use the last reply saved for this role")
        original = prefix[-1]
        result = original.result
        if result is None or result.status != CALL_COMPLETED or result.tool_requests or result.completion_text is None:
            raise ValueError("role completion requires original completed content")
        response, candidate = None, None
        if role_id in (None, ROLE_PLANNING):
            document = strict_json_loads(result.completion_text)
            if isinstance(document, dict) and document.get("schema_id") == OutputKind.WITH_SOURCE_FINDINGS:
                candidate = read_planning_candidate(
                    document, request=original.request, received_evidence=sources.evidence_sources,
                )
            elif role_id is not None:
                response = load_observed_role_response(result.completion_text)
            else:
                raise ValueError("The model reply must have the fields for an output with source findings.")
        else:
            response = load_observed_role_response(result.completion_text)
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            reservation = history.reserved_role
            if reservation is None or reservation.role_id != role_id or (history.acceptance is not None and self.profile.configuration != B4):
                raise ValueError("The reply has no matching open role reservation.")
            reserved_call_ids = {call.request.call_id for call in prefix[reservation.call_offset:]}
            consumed_calls = sum(
                len(item.calls) for event in history.events
                if isinstance(item := event.observation, ObservedRoleRound)
                and item.calls and item.calls[0].request.call_id in reserved_call_ids
            )
            offset = reservation.call_offset + consumed_calls
            role_calls = prefix[offset:]
            if not role_calls or any(call_record.result is None for call_record in role_calls):
                raise ValueError("role response has an unresolved or already consumed call prefix")
            basis = sources.basis
            if basis.kind != "state":
                raise ValueError("The role that uses incident state needs an observation linked to that state.")
            state = await self._active(connection, basis.state)
            before = bind_incident_state(state)
            if (original.request.context.run_id, original.request.context.incident_id,
                original.request.context.trace_id, original.request.context.role,
                original.request.context.state_version) != (
                before.run_id, before.incident_id, history.execution.trace_id, role_id, before.state_version):
                raise ValueError("original role call identity differs from current role State")
            if candidate is not None and candidate.basis != basis:
                raise ValueError("planning candidate differs from original source basis")
            role = self.role_for(role_id) if role_id is not None else None
            policy = self.profile.orchestration
            if role is not None:
                if policy is None or len(prefix) - reservation.call_offset > policy.max_rounds_per_role:
                    raise ValueError("The role reached the call limit in the run settings.")
                if original.request.prompt != role.prompt or any(
                    tool not in role.allowed_tools for tool in original.request.allowed_tools
                ):
                    raise ValueError("The role prompt or tools differ from the saved settings.")
            proposals = () if response is None else response.proposals
            if proposals and not receipt_ids:
                receipt_ids = tuple(role_record_id("observed-proposal-" + str(index), execution_id, len(history.events))
                                    for index in range(len(proposals)))
            if len(receipt_ids) != len(proposals) or len(set(receipt_ids)) != len(receipt_ids):
                raise ValueError("Each recorded proposal needs a distinct state change ID.")
            if response is not None:
                if role is None or response.role_id != role_id or response.basis != before:
                    raise ValueError("role response differs from original request role/basis")
                if policy is None or len(proposals) > policy.max_proposals_per_response:
                    raise ValueError("The role reached the proposal limit in the run settings.")
                for proposal, receipt_id in zip(proposals, receipt_ids, strict=True):
                    delta = proposal.delta
                    if not role_allows_proposal(role, proposal):
                        raise ValueError("role proposal exceeds original domain permissions")

                    async def transition(
                        _connection: AsyncConnection, current: IncidentState, change: StateDelta = delta,
                    ) -> tuple[IncidentState, AuditArtifact | None]:
                        return apply_state_delta(current, change), None

                    await self.store._commit_on(connection, bind_incident_state(state), delta,
                                                checked_id(receipt_id), transition, lambda row: row is None)
                    state = apply_state_delta(state, delta)
            observation = ObservedRoleRound(kind="role_round", role_id=role_id, before=before,
                after=bind_incident_state(state), calls=role_calls, response=response, candidate=candidate,
                receipt_ids=receipt_ids, complete=not proposals)
            await self._append(connection, history, observation)
        return observation

    async def verify_transition(self, execution_id: str, before: StateBinding, after: StateBinding) -> None:
        history = await self.inspect(execution_id)
        item = next((event.observation for event in reversed(history.events)
                     if isinstance(event.observation, ObservedRoleRound)
                     and event.observation.before == before and event.observation.after == after), None)
        admission = next((event.observation for event in reversed(history.events)
                          if isinstance(event.observation, ObservedRoleReserved)
                          and event.observation.before == before and event.observation.basis == after), None)
        receipt_ids = item.receipt_ids if item is not None else (
            (admission.receipt_id,) if admission is not None and admission.receipt_id is not None else ()
        )
        if not receipt_ids:
            raise ValueError("Updating the source links needs the original saved proposals.")
        position = before
        for receipt_id in receipt_ids:
            receipt = await self.store.receipt(receipt_id)
            if receipt is None or receipt.before != position:
                raise ValueError("the saved state changes for this role are missing")
            position = receipt.after
        current = await self.store.current_state(after.run_id, after.incident_id)
        if position != after or current is None or bind_incident_state(current) != after:
            raise ValueError("original role transition no longer names current incident state")

    async def read_routing_facts(
        self, reader: RoutingFactsReader, state: IncidentState, history: ObservedRoleHistory,
        sources: CaseSourceReader | None,
    ) -> RoutingFacts:
        if sources is not None:
            self._original_calls(self._calls)
            assert self._calls is not None
            self._calls.require_current_sources(sources)
        return await reader.read_routing_facts(state, history, sources)

    async def route(
        self, execution_id: str, reader: RoutingFactsReader, *, sources: CaseSourceReader | None = None,
    ) -> ObservedRouting:
        if not isinstance(self.profile.orchestration, AdaptivePolicy):
            raise ValueError("only B4 has adaptive routing")
        self._original_calls(self._calls)
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if history.reserved_role or (history.routing and history.routing.action in (ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF)
                                       and isinstance(history.events[-1].observation, ObservedRouting)):
                raise ValueError("Routing needs an open run with no unfinished role reservation.")
            basis = history.execution.initial_basis
            state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
            if not isinstance(state, IncidentState):
                raise ValueError("routing needs an active incident")
            facts = await self.read_routing_facts(reader, state, history, sources)
            assert self._calls is not None
            count = sum(call_record.result.adapter_invoked for call_record in self._calls.prefix if call_record.result is not None)
            steps = sum(isinstance(event.observation, ObservedRouting) for event in history.events)
            decision = choose_action(state, facts, self.profile.orchestration, agent_calls=count, steps=steps)
            observation = ObservedRouting(kind="routing_observed", facts=facts, action=decision.action,
                                           reason=decision.reason, agent_calls=count, steps=steps)
            await self._append(connection, history, observation)
        write_run_log(
            LOG_EVENT_ROUTE_CHOSEN, route_choice=observation.action, reason=observation.reason,
            state_version=observation.facts.basis.state_version, call_count=observation.agent_calls,
        )
        write_route_progress(observation, self.profile.orchestration, len(state.evidence_refs))
        return observation

    async def finish_acceptance(self, execution_id: str, *, acceptance: CaseOutputCheck,
                                calls: CaseModelCalls, sources: CaseSourceReader) -> ObservedRoleHistory:
        self._original_calls(calls)
        calls.require_current_sources(sources)
        original = acceptance.observation
        if original is None or acceptance._calls is not calls or acceptance._sources is not sources:
            raise ValueError("only the configured output checker can close this run")
        checked = await validate_observed_output(original.candidate, original.context, sources=sources)
        material = _claim_material(checked.claims).decode() if checked.output is not None else ""
        if original.result.outcome in (ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF, INFORMATION_REQUIRED):
            if checked.output is None or original.verifier_call_id is None or original.result.verification is None:
                raise ValueError("final-capable acceptance lacks original independent verification")
            verified_call = next((item for item in calls.prefix
                                  if item.request.call_id == original.verifier_call_id), None)
            if verified_call is None or verified_call.result is None:
                raise ValueError("the saved verifier result is missing")
            checks = parse_observed_verifier_result(verified_call.request, verified_call.result, checked.claims)
            if checks != original.result.verification.claim_checks:
                raise ValueError("The output check differs from the original verifier results.")
            if original.result.outcome == ACCEPTED_RECOMMENDATION and (
                not original.result.verification.all_supported
                or original.result.output != original.candidate
                or original.candidate.recommended_decision != "recommend_action"
            ):
                raise ValueError("accepted output requires exact original all-supported recommendation")
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if history.acceptance is not None and (
                self.profile.configuration != B4 or history.acceptance.planning_call_id == original.planning_call_id
            ):
                raise ValueError("acceptance already sealed; inspect instead of reassessing")
            if original.context.basis.kind != "state":
                raise ValueError("The role history requires an output check for the same incident state.")
            await self._active(connection, original.context.basis.state)
            if self.profile.configuration in (B3, B4):
                reserved_role = history.reserved_role
                if reserved_role is None or reserved_role.role_id != ROLE_VERIFICATION:
                    raise ValueError("acceptance requires the original verification role reservation")
            planning = next((event.observation for event in reversed(history.events)
                             if isinstance(event.observation, ObservedRoleRound)
                             and event.observation.candidate is not None), None)
            if planning is None or planning.candidate != original.candidate or planning.calls[-1].request.call_id != original.planning_call_id:
                raise ValueError("The output check must refer to the saved planning reply.")
            return await self._append(connection, history, ObservedAcceptanceCompleted(kind="acceptance_observed",
                planning_call_id=original.planning_call_id, verifier_call_id=original.verifier_call_id,
                candidate=original.candidate, acceptance=observed_acceptance_record(original.context, original.result),
                calls=calls.prefix, source_material=material))
