"""Original PostgreSQL role progression, source2 reads and canonical domain proposals.

Inference stays outside database transactions. A reserved/uncertain role is never
redispatched by this owner; original owned call capture is required to reconcile it.
"""

from dataclasses import dataclass
from collections.abc import Callable
from typing import Literal, cast

from sqlalchemy import insert, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.responses import DomainGate
from incident_platform.agents.roles import ROLE_SET, RoleId
from incident_platform.agents.router import AdaptivePolicy, RoutingDeriver, choose_action
from incident_platform.agents.state_session import role_actor
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.dev30_source_observations import Dev30ObservedSources
from incident_platform.experiments.observed_acceptance_integration import OwnedObservedAcceptance
from incident_platform.experiments.observed_call_integration import OwnedObservedCalls
from incident_platform.output.full_model import FullRecord
from incident_platform.output.observed_acceptance import _claim_material
from incident_platform.experiments.observed_planning_evidence import parse_owned_planning_candidate
from incident_platform.output.observed_validator import validate_observed_output
from incident_platform.output.observed_verifier import parse_observed_verifier_result
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.associations import AuditArtifact
from incident_platform.persistence.observed_records import observed_acceptance_record
from incident_platform.persistence.observed_route_diagnostics import publish_route_diagnostic
from incident_platform.persistence.observed_role_records import (
    ObservedAcceptanceCompleted, ObservedRoleEvent, ObservedRoleExecution,
    ObservedRoleProfile, ObservedRoleReserved, ObservedRoleRound, ObservedRouting,
    load_observed_role_response, observed_roles_for_frozen,
)
from incident_platform.persistence.records import checked_bytes, checked_id, storage_digest
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.schema import owned_role_events, owned_role_executions
from incident_platform.persistence.store import PostgresStore
from incident_platform.persistence.terminal_commands import _current
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import SetRecommendation, StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import TRANSITION_RULES_VERSION, apply_state_delta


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
    def pending_role(self) -> ObservedRoleReserved | None:
        pending = None
        for event in self.events:
            item = event.observation
            if isinstance(item, ObservedRoleReserved):
                pending = item
            elif isinstance(item, ObservedRoleRound) and item.complete:
                pending = None
            elif isinstance(item, ObservedAcceptanceCompleted):
                pending = None
        return pending


def _stored[T: FullRecord](row: RowMapping, model: type[T]) -> T:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    value = model.model_validate(strict_json_loads(raw))
    if exact_bytes(value) != raw:
        raise PersistenceError("OBSERVED_ROLE_STORAGE", "noncanonical original role artifact")
    return value


class ObservedRoleJournal:
    def __init__(self, store: PostgresStore, *, owner_id: str,
                 profile: ObservedRoleProfile, calls: OwnedObservedCalls | None,
                 clock: Callable[[], str]) -> None:
        self.store, self.engine = store, store.engine
        self.owner_id = checked_id(owner_id)
        self.profile = ObservedRoleProfile.model_validate(profile)
        self._calls_owner = None if calls is None else calls._calls
        self._resources = None if calls is None else calls.resources
        self._calls = calls
        self.clock = clock
        self._profile_bytes = exact_bytes(self.profile)
        if calls is not None and calls.resources.max_calls != self.profile.max_agent_calls:
            raise ValueError("role and actual owned-call reservation bounds differ")

    def _original_calls(self, calls: OwnedObservedCalls | None) -> None:
        if (calls is None or self.store.engine is not self.engine or exact_bytes(self.profile) != self._profile_bytes
            or calls._calls is not self._calls_owner or calls.resources != self._resources or not calls.settled):
            raise ValueError("role progression requires the same settled original call owner")
        self._calls = calls

    async def create(self, execution_id: str, basis: StateBinding, trace_id: str) -> ObservedRoleHistory:
        execution = ObservedRoleExecution(schema_id="owned_role_episode_execution", schema_version="5.0.0",
            execution_id=checked_id(execution_id), owner_id=self.owner_id, trace_id=checked_id(trace_id),
            initial_basis=basis, profile=self.profile, profile_hash=digest(exact_bytes(self.profile)))
        async with write_transaction(self.engine) as connection:
            await self._active(connection, basis)
            existing = (await connection.execute(select(owned_role_executions).where(
                owned_role_executions.c.execution_id == execution.execution_id))).mappings().one_or_none()
            if existing is not None:
                if _stored(existing, ObservedRoleExecution) != execution:
                    raise ValueError("execution identity already belongs to different original inputs")
                return await self._load(connection, execution.execution_id, lock=False)
            raw = exact_bytes(execution)
            await connection.execute(insert(owned_role_executions).values(execution_id=execution.execution_id,
                run_id=basis.run_id, incident_id=basis.incident_id, state_version=basis.state_version,
                document=raw, storage_sha256=storage_digest(raw)))
        return ObservedRoleHistory(execution, ())

    async def _load(self, connection: AsyncConnection, execution_id: str, *, lock: bool,
                    artifacts: dict[str, bytes] | None = None) -> ObservedRoleHistory:
        query = select(owned_role_executions).where(owned_role_executions.c.execution_id == checked_id(execution_id))
        row = (await connection.execute(query.with_for_update() if lock else query)).mappings().one()
        execution = _stored(row, ObservedRoleExecution)
        if (execution.execution_id, execution.initial_basis.run_id, execution.initial_basis.incident_id,
            execution.initial_basis.state_version) != (
            row["execution_id"], row["run_id"], row["incident_id"], row["state_version"]
        ):
            raise ValueError("execution relational scope differs from original document")
        if execution.owner_id != self.owner_id or execution.profile != self.profile:
            raise ValueError("original execution belongs to another installed role owner")
        rows = (await connection.execute(select(owned_role_events).where(
            owned_role_events.c.execution_id == execution_id).order_by(owned_role_events.c.sequence))).mappings().all()
        events = tuple(_stored(item, ObservedRoleEvent) for item in rows)
        if any((event.execution_id, event.sequence) != (row["execution_id"], row["sequence"])
               for event, row in zip(events, rows, strict=True)):
            raise ValueError("role journal relational index differs from original document")
        previous = digest(exact_bytes(execution))
        for index, event in enumerate(events):
            if (event.execution_id, event.sequence, event.previous_hash) != (execution_id, index, previous):
                raise ValueError("original role journal has a gap or changed hash chain")
            previous = digest(exact_bytes(event))
            item = event.observation
            if isinstance(item, ObservedRoleReserved):
                receipts = () if item.receipt_id is None else (item.receipt_id,)
                position, after = item.before, item.basis
            elif isinstance(item, ObservedRoleRound):
                receipts, position, after = item.receipt_ids, item.before, item.after
            else:
                continue
            for receipt_id in receipts:
                receipt = await self.store._receipt(connection, receipt_id)
                if receipt is None or receipt.before != position:
                    raise ValueError("original canonical role receipt chain is unavailable")
                position = receipt.after
            if position != after:
                raise ValueError("role journal State change differs from committed receipt chain")
        if artifacts is not None:
            artifacts["role/execution.json"] = checked_bytes(row["document"], row["storage_sha256"])
            artifacts.update({f"role/events/{item['sequence']:08d}.json":
                              checked_bytes(item["document"], item["storage_sha256"]) for item in rows})
        return ObservedRoleHistory(execution, events)

    async def inspect(self, execution_id: str) -> ObservedRoleHistory:
        async with read_transaction(self.engine) as connection:
            return await self._load(connection, execution_id, lock=False)

    async def artifacts(self, execution_id: str) -> dict[str, bytes]:
        """Read original stored bytes; exported documents cannot populate this owner."""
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
        event = ObservedRoleEvent(schema_id="owned_role_episode_event", schema_version="5.0.0",
            execution_id=history.execution.execution_id, sequence=len(history.events),
            previous_hash=digest(exact_bytes(history.events[-1] if history.events else history.execution)),
            observation=observation)
        raw = exact_bytes(event)
        await connection.execute(insert(owned_role_events).values(execution_id=event.execution_id,
            sequence=event.sequence, document=raw, storage_sha256=storage_digest(raw)))
        return ObservedRoleHistory(history.execution, (*history.events, event))

    async def start_role(self, execution_id: str, role_id: RoleId | None) -> ObservedRoleHistory:
        self._original_calls(self._calls)
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if history.pending_role is not None or (history.acceptance is not None and self.profile.configuration != "B4"):
                raise ValueError("original role is pending or execution already completed")
            completed = [event.observation for event in history.events
                         if isinstance(event.observation, ObservedRoleRound) and event.observation.complete]
            if self.profile.configuration == "B3":
                if len(completed) >= len(ROLE_SET) or role_id != ROLE_SET[len(completed)].role_id:
                    raise ValueError("B3 must execute exactly the fixed five-role sequence")
            elif self.profile.configuration == "B2":
                if completed or role_id is not None:
                    raise ValueError("B2 has exactly one single-agent stage")
            else:
                route = history.routing
                target = None if route is None else {"a1": "situation_assessment", "a2": "evidence_checking",
                    "a3": "sop_context_retrieval", "a4": "planning", "a5": "verification"}.get(route.action)
                if target is None or role_id != target or not isinstance(history.events[-1].observation, ObservedRouting):
                    raise ValueError("B4 stage requires its actual preceding owned router decision")
            initial = history.execution.initial_basis
            state = await _current(connection, initial.run_id, initial.incident_id, lock=True)
            if not isinstance(state, IncidentState):
                raise ValueError("role stage requires active canonical State")
            before = bind_incident_state(state)
            if self.profile.configuration == "B4" and history.routing is not None and history.routing.facts.basis != before:
                raise ValueError("original routing facts no longer name current State")
            assert self._calls is not None
            if len(self._calls.prefix) >= self.profile.max_agent_calls:
                raise ValueError("actual reserved call budget exhausted")
            counter: Literal["retrieval", "replan"] | None = (
                "retrieval" if role_id == "sop_context_retrieval" else
                "replan" if self.profile.configuration == "B4" and history.routing is not None
                and history.routing.reason == "replan_needed" else None
            )
            receipt_id = None
            if counter is not None:
                current_count = getattr(state.routing_metadata, counter + "_count")
                bound = self.profile.bounds.max_retrievals if counter == "retrieval" else self.profile.bounds.max_replans
                if current_count >= bound:
                    raise ValueError("original role episode budget exhausted")
                receipt_id = identity("observed-admission", execution_id, len(history.events))
                delta = StateDelta.model_validate({"schema_id": "state_delta", "schema_version": "1.0.0",
                    "delta_id": receipt_id, "run_id": state.run_id, "incident_id": state.incident_id,
                    "from_state_version": state.state_version, "to_state_version": state.state_version + 1,
                    "actor": {"kind": "service", "actor_id": self.owner_id, "role": None},
                    "cause": "Owned observed " + counter + " episode admission.", "created_at": self.clock(),
                    "transition_rules_version": TRANSITION_RULES_VERSION,
                    "references": {"evidence_refs": (), "sop_refs": (), "digital_twin_refs": ()},
                    "changes": ({"op": "increment_routing_counter", "counter": counter},)})

                async def admission(_connection: AsyncConnection, current: IncidentState) -> tuple[IncidentState, AuditArtifact | None]:
                    return apply_state_delta(current, delta), None

                await self.store._commit_on(connection, before, delta, receipt_id, admission, lambda row: row is None)
                state = apply_state_delta(state, delta)
            return await self._append(connection, history, ObservedRoleReserved(kind="role_reserved",
                role_id=role_id, before=before, basis=bind_incident_state(state), receipt_id=receipt_id,
                call_offset=len(self._calls.prefix)))

    async def consume_response(self, execution_id: str, role_id: RoleId | None, call_id: str, *,
                               calls: OwnedObservedCalls, sources: Dev30ObservedSources,
                               receipt_ids: tuple[str, ...] = ()) -> ObservedRoleRound:
        self._original_calls(calls)
        calls.require_source_owner(sources)
        await calls.verify_call_selection(call_id)
        prefix = calls.prefix
        if not prefix or prefix[-1].request.call_id != call_id:
            raise ValueError("only the original last owned role response can be consumed")
        original = prefix[-1]
        result = original.result
        if result is None or result.status != "completed" or result.tool_requests or result.completion_text is None:
            raise ValueError("role completion requires original completed content")
        response, candidate = None, None
        if role_id in (None, "planning"):
            document = strict_json_loads(result.completion_text)
            if isinstance(document, dict) and document.get("schema_id") == "structured_output":
                candidate = parse_owned_planning_candidate(
                    document, request=original.request, owned_evidence=sources.evidence_sources,
                )
            elif role_id is not None:
                response = load_observed_role_response(result.completion_text)
            else:
                raise ValueError("single-agent completion must use exact output4")
        else:
            response = load_observed_role_response(result.completion_text)
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            reservation = history.pending_role
            if reservation is None or reservation.role_id != role_id or (history.acceptance is not None and self.profile.configuration != "B4"):
                raise ValueError("response has no original pending role reservation")
            prior_rounds = [event.observation for event in history.events
                            if isinstance(event.observation, ObservedRoleRound)]
            offset = reservation.call_offset + sum(len(item.calls) for item in prior_rounds
                if item.calls and item.calls[0].request.call_id in {v.request.call_id for v in prefix[reservation.call_offset:]})
            captures = prefix[offset:]
            if not captures or any(capture.result is None for capture in captures):
                raise ValueError("role response has an unresolved or already consumed call prefix")
            basis = sources.basis
            if basis.kind != "state":
                raise ValueError("State role journal cannot consume a raw observation")
            state = await self._active(connection, basis.state)
            before = bind_incident_state(state)
            if (original.request.context.run_id, original.request.context.incident_id,
                original.request.context.trace_id, original.request.context.role,
                original.request.context.state_version) != (
                before.run_id, before.incident_id, history.execution.trace_id, role_id, before.state_version):
                raise ValueError("original role call identity differs from current role State")
            if candidate is not None and candidate.basis != basis:
                raise ValueError("planning candidate differs from original source basis")
            if role_id is not None:
                selected_role = next(item for item in observed_roles_for_frozen(self.profile.roles)
                                     if item.role_id == role_id)
                selected_policy = self.profile.orchestration
                if selected_policy is None or len(prefix) - reservation.call_offset > selected_policy.max_rounds_per_role:
                    raise ValueError("role invocation rounds exceed frozen policy")
                if original.request.prompt != selected_role.prompt or any(
                    tool not in selected_role.allowed_tools for tool in original.request.allowed_tools
                ):
                    raise ValueError("actual role prompt/tools differ from frozen definition")
            proposals = () if response is None else response.proposals
            if proposals and not receipt_ids:
                receipt_ids = tuple(identity("observed-proposal-" + str(index), execution_id, len(history.events))
                                    for index in range(len(proposals)))
            if len(receipt_ids) != len(proposals) or len(set(receipt_ids)) != len(receipt_ids):
                raise ValueError("each original domain proposal needs its own service receipt identity")
            if response is not None:
                role = next(item for item in observed_roles_for_frozen(self.profile.roles)
                            if item.role_id == role_id)
                if response.role_id != role_id or response.basis != before:
                    raise ValueError("role response differs from original request role/basis")
                policy = self.profile.orchestration
                if policy is None or len(proposals) > policy.max_proposals_per_response:
                    raise ValueError("role proposals exceed frozen policy")
                if len(prefix) - reservation.call_offset > policy.max_rounds_per_role:
                    raise ValueError("role invocation rounds exceed frozen policy")
                if original.request.prompt != role.prompt or any(tool not in role.allowed_tools for tool in original.request.allowed_tools):
                    raise ValueError("actual role prompt/tools differ from frozen definition")
                for proposal, receipt_id in zip(proposals, receipt_ids, strict=True):
                    delta = proposal.delta
                    if not isinstance(proposal.gate, DomainGate) or delta.actor != role_actor(role) or any(
                        change.op not in role.allowed_operations for change in delta.changes
                    ) or any(isinstance(change, SetRecommendation) and change.recommendation_verification.verification_status != "uncertain"
                             for change in delta.changes):
                        raise ValueError("role proposal exceeds original domain permissions")

                    async def transition(_connection: AsyncConnection, current: IncidentState) -> tuple[IncidentState, AuditArtifact | None]:
                        return apply_state_delta(current, delta), None

                    await self.store._commit_on(connection, bind_incident_state(state), delta,
                                                checked_id(receipt_id), transition, lambda row: row is None)
                    state = apply_state_delta(state, delta)
            observation = ObservedRoleRound(kind="role_round", role_id=role_id, before=before,
                after=bind_incident_state(state), calls=captures, response=response, candidate=candidate,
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
            raise ValueError("source rebinding requires original journaled canonical proposals")
        position = before
        for receipt_id in receipt_ids:
            receipt = await self.store.receipt(receipt_id)
            if receipt is None or receipt.before != position:
                raise ValueError("original role commit receipt chain is unavailable")
            position = receipt.after
        current = await self.store.current_state(after.run_id, after.incident_id)
        if position != after or current is None or bind_incident_state(current) != after:
            raise ValueError("original role transition no longer names current canonical State")

    async def route(
        self, execution_id: str, deriver: RoutingDeriver, *, sources: Dev30ObservedSources | None = None,
    ) -> ObservedRouting:
        if not isinstance(self.profile.orchestration, AdaptivePolicy):
            raise ValueError("only B4 has adaptive routing")
        self._original_calls(self._calls)
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if history.pending_role or (history.routing and history.routing.action in ("a6", "a7")
                                       and isinstance(history.events[-1].observation, ObservedRouting)):
                raise ValueError("routing cannot bypass pending or terminal work")
            basis = history.execution.initial_basis
            state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
            if not isinstance(state, IncidentState):
                raise ValueError("routing requires actual active State")
            from incident_platform.experiments.b4_sandbox_routing import B4SandboxRoutingDeriver

            if isinstance(deriver, B4SandboxRoutingDeriver):
                if self._calls is None or sources is None:
                    raise ValueError("synthetic routing requires the original installed source owner")
                self._calls.require_source_owner(sources)
                facts = await deriver.derive_for_journal(state, history, sources)
            else:
                facts = deriver.derive(state)
            assert self._calls is not None
            count = sum(capture.result.adapter_invoked for capture in self._calls.prefix if capture.result is not None)
            steps = sum(isinstance(event.observation, ObservedRouting) for event in history.events)
            decision = choose_action(state, facts, self.profile.orchestration, agent_calls=count, steps=steps)
            observation = ObservedRouting(kind="routing_observed", facts=facts, action=decision.action,
                                           reason=decision.reason, agent_calls=count, steps=steps)
            await self._append(connection, history, observation)
        publish_route_diagnostic(observation, self.profile.orchestration, len(state.evidence_refs))
        return observation

    async def finish_acceptance(self, execution_id: str, *, acceptance: OwnedObservedAcceptance,
                                calls: OwnedObservedCalls, sources: Dev30ObservedSources) -> ObservedRoleHistory:
        self._original_calls(calls)
        calls.require_source_owner(sources)
        original = acceptance.observation
        if original is None or acceptance._calls is not calls or acceptance._sources is not sources:
            raise ValueError("only the original installed acceptance owner can seal execution")
        checked = await validate_observed_output(original.candidate, original.context, sources=sources)
        material = _claim_material(checked.claims).decode() if checked.output is not None else ""
        if original.result.outcome in ("accepted_recommendation", "human_handoff", "information_required"):
            if checked.output is None or original.verifier_call_id is None or original.result.verification is None:
                raise ValueError("terminal-capable acceptance lacks original independent verification")
            verified_call = next((item for item in calls.prefix
                                  if item.request.call_id == original.verifier_call_id), None)
            if verified_call is None or verified_call.result is None:
                raise ValueError("original owned verifier result unavailable")
            judgments = parse_observed_verifier_result(verified_call.request, verified_call.result, checked.claims)
            if judgments != original.result.verification.judgments:
                raise ValueError("acceptance differs from original verifier judgments")
            if original.result.outcome == "accepted_recommendation" and (
                not original.result.verification.all_supported
                or original.result.output != original.candidate
                or original.candidate.recommended_decision != "recommend_action"
            ):
                raise ValueError("accepted output requires exact original all-supported recommendation")
        async with write_transaction(self.engine) as connection:
            history = await self._load(connection, execution_id, lock=True)
            if history.acceptance is not None and (
                self.profile.configuration != "B4" or history.acceptance.planning_call_id == original.planning_call_id
            ):
                raise ValueError("acceptance already sealed; inspect instead of reassessing")
            if original.context.basis.kind != "state":
                raise ValueError("State role journal requires State acceptance")
            await self._active(connection, original.context.basis.state)
            if self.profile.configuration in ("B3", "B4"):
                if history.pending_role is None or history.pending_role.role_id != "verification":
                    raise ValueError("acceptance requires the original verification role reservation")
            planning = next((event.observation for event in reversed(history.events)
                             if isinstance(event.observation, ObservedRoleRound)
                             and event.observation.candidate is not None), None)
            if planning is None or planning.candidate != original.candidate or planning.calls[-1].request.call_id != original.planning_call_id:
                raise ValueError("acceptance must bind original journaled planning output")
            return await self._append(connection, history, ObservedAcceptanceCompleted(kind="acceptance_observed",
                planning_call_id=original.planning_call_id, verifier_call_id=original.verifier_call_id,
                candidate=original.candidate, acceptance=observed_acceptance_record(original.context, original.result),
                calls=calls.prefix, source_material=material))
