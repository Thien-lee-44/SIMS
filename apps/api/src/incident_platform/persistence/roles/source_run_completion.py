"""Save a checked final decision and its delivery event in one transaction."""

from collections.abc import Callable
from typing import Final, Literal, Self, get_args

from pydantic import model_validator
from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.route_choices import ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF
from incident_platform.agents.router import AdaptivePolicy, choose_action
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.sources.source_reads import CaseSourceReader
from incident_platform.output.check_source_read_proofs import validate_observed_output
from incident_platform.output.full_model import FullRecord
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.output.source_output_checks import _claim_material
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_NOT_FINISHED,
)
from incident_platform.persistence.records import checked_bytes, checked_id
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.roles.source_output_check_records import ObservedAcceptanceRecord
from incident_platform.persistence.roles.source_role_history_store import (
    ObservedRoleHistory,
    RoutingFactsReader,
    SourceRoleHistoryStore,
    _stored,
)
from incident_platform.persistence.roles.source_role_records import (
    ObservedRoleRound,
    ObservedRouting,
)
from incident_platform.persistence.schema import (
    commit_receipts,
    decision_commands,
    decision_outbox,
    decision_outcomes,
    decision_preparations,
    incident_heads,
    state_deltas,
    state_versions,
)
from incident_platform.persistence.state_rows import incident_scope
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.delta import DeltaActor
from incident_platform.state.model import CONFLICT_OPEN, IncidentState
from incident_platform.state.run_completion import (
    RUN_COMPLETION_ASSESSMENT,
    RUN_COMPLETION_CHANGE_KIND,
    RUN_COMPLETION_RULE,
    RunCompletionAssessmentKind,
    RunCompletionAssessmentRef,
    RunCompletionChange,
    RunCompletionDecision,
    RunCompletionState,
    RunCompletionStateRef,
    apply_run_completion,
    bind_run_completion_state,
    run_completion_json_bytes,
)


class RunCompletionAssessment(FullRecord):
    schema_id: RunCompletionAssessmentKind
    assessment_id: StableId
    acceptance: ObservedAcceptanceRecord | None
    candidate: ObservedStructuredOutput | None
    policy_stop: ObservedRouting | None

    @model_validator(mode="after")
    def incident_scope(self) -> Self:
        if self.policy_stop is not None:
            if self.policy_stop.action != ROUTE_HANDOFF or self.acceptance is not None or self.candidate is not None:
                raise ValueError("A handoff after a stop uses the recorded stop without a candidate or review.")
        elif self.acceptance is None or self.candidate is None:
            raise ValueError("The run assessment needs the original candidate and its review.")
        return self


RunCompletionRequestKind = Literal["run_completion_request"]
RUN_COMPLETION_REQUEST: Final = get_args(RunCompletionRequestKind)[0]


class SourceRunCompletionRequest(FullRecord):
    schema_id: RunCompletionRequestKind
    command_id: StableId
    execution_id: StableId
    service_id: StableId
    completion_hash: StateHashRef
    before: StateBinding
    created_at: UtcTimestamp


PreparedRunCompletionKind = Literal["prepared_run_completion"]
PREPARED_RUN_COMPLETION: Final = get_args(PreparedRunCompletionKind)[0]


class SourceRunCompletionPreparation(FullRecord):
    schema_id: PreparedRunCompletionKind
    command_id: StableId
    request_hash: StateHashRef
    assessment: RunCompletionAssessment
    delta: RunCompletionChange | None


RunCompletionResultKind = Literal["run_completion_result"]
RUN_COMPLETION_RESULT: Final = get_args(RunCompletionResultKind)[0]


class SourceRunCompletionResult(FullRecord):
    schema_id: RunCompletionResultKind
    command_id: StableId
    request_hash: StateHashRef
    disposition: Literal["committed", "not_finished"]
    state: RunCompletionState | None

    @model_validator(mode="after")
    def _committed(self) -> Self:
        if (self.disposition == DECISION_COMMITTED) != (self.state is not None):
            raise ValueError("Only a confirmed state change can include a final decision.")
        return self


RunCompletionEventKind = Literal["run_completion_event"]
RUN_COMPLETION_EVENT: Final = get_args(RunCompletionEventKind)[0]


class SourceRunDeliveryEvent(FullRecord):
    schema_id: RunCompletionEventKind
    event_id: StableId
    command_id: StableId
    state: RunCompletionStateRef
    delivery_status: Literal["waiting_for_delivery"]


def build_run_completion_change(
    state: IncidentState, request: SourceRunCompletionRequest, assessment: RunCompletionAssessment,
) -> RunCompletionChange | None:
    """Use the checked completion to build a delta, or keep the incident open."""
    result = None if assessment.acceptance is None else assessment.acceptance.result
    if assessment.policy_stop is not None:
        outcome: Literal["accepted_recommendation", "human_handoff"] = HUMAN_HANDOFF
        reason = "The run stopped under its rules: " + assessment.policy_stop.reason
    else:
        if result is None or result.outcome not in (ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF):
            return None
        outcome = result.outcome
        assert assessment.candidate is not None
        if outcome == HUMAN_HANDOFF and result.output is None:
            if result.operator_decision_requested is None:
                raise ValueError("verifier fallback lacks its original operator decision request")
            reason = "Independent acceptance requires operator review: " + result.operator_decision_requested
        else:
            reason = assessment.candidate.outcome.reason

    unverified_claims = () if result is None or result.verification is None else tuple(sorted(
        check.claim_id for check in result.verification.claim_checks if check.status != CLAIM_SUPPORTED
    ))
    decision = RunCompletionDecision(
        decision_id=request.command_id, basis=request.before, outcome=outcome, reason=reason,
        assessment=RunCompletionAssessmentRef(
            schema_id=assessment.schema_id,
            assessment_id=assessment.assessment_id, artifact_hash=digest(write_model_json(assessment)),
        ),
        unresolved_conflict_ids=tuple(sorted(
            item.conflict_id for item in state.conflicts if item.status == CONFLICT_OPEN
        )),
        mandatory_missing_information_ids=tuple(sorted(
            item.missing_information_id for item in state.mandatory_missing_information
        )),
        unverified_claim_ids=unverified_claims,
    )
    basis = request.before
    return RunCompletionChange(
        schema_id=RUN_COMPLETION_CHANGE_KIND, delta_id=request.command_id,
        run_id=basis.run_id, incident_id=basis.incident_id, before=basis,
        from_state_version=basis.state_version, to_state_version=basis.state_version + 1,
        actor=DeltaActor(kind="service", actor_id=request.service_id, role=None),
        cause=decision.reason, created_at=request.created_at, decision=decision,
        change_rule=RUN_COMPLETION_RULE, operation="finalize_incident",
    )


class SourceRunCompletionStore:
    def __init__(self, role_history_store: SourceRoleHistoryStore, *, sources: CaseSourceReader | None,
                 clock: Callable[[], str], routing_rules: RoutingFactsReader | None = None) -> None:
        self.role_history_store, self.sources, self.clock, self.routing_rules = role_history_store, sources, clock, routing_rules

    def _completion(self, history: ObservedRoleHistory) -> tuple[StateBinding, RunCompletionAssessment]:
        completed = history.acceptance
        if self.role_history_store.profile.configuration == B4:
            routing = history.routing
            if routing is None or routing.action not in (ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF) or history.reserved_role is not None or not isinstance(
                history.events[-1].observation, ObservedRouting
            ):
                raise ValueError("B4 final publication requires an actual final a6/a7 router decision")
            if routing.action == ROUTE_HANDOFF:
                return routing.facts.basis, RunCompletionAssessment(schema_id=RUN_COMPLETION_ASSESSMENT,
                    assessment_id=history.execution.execution_id,
                    acceptance=None, candidate=None, policy_stop=routing)
            if completed is None or completed.acceptance.context.basis.kind != "state" or completed.acceptance.context.basis.state != routing.facts.basis:
                raise ValueError("B4 a6 requires original verified completion at the same current State")
            latest = next((event.observation for event in reversed(history.events)
                           if isinstance(event.observation, ObservedRoleRound)
                           and event.observation.candidate is not None), None)
            if latest is None or latest.calls[-1].request.call_id != completed.planning_call_id:
                raise ValueError("B4 a6 cannot finalize a superseded planning candidate")
        if completed is not None:
            context = completed.acceptance.context
            if context.basis.kind != "state":
                raise ValueError("Saving a final decision requires the original incident state.")
            return context.basis.state, RunCompletionAssessment(schema_id=RUN_COMPLETION_ASSESSMENT,
                assessment_id=history.execution.execution_id,
                acceptance=completed.acceptance, candidate=completed.candidate, policy_stop=None)
        routing = history.routing
        if routing is None or routing.action != ROUTE_HANDOFF or history.reserved_role is not None:
            raise ValueError("the saved final decision or routing stop is missing")
        return routing.facts.basis, RunCompletionAssessment(schema_id=RUN_COMPLETION_ASSESSMENT,
            assessment_id=history.execution.execution_id,
            acceptance=None, candidate=None, policy_stop=routing)

    async def _source_check(self, history: ObservedRoleHistory) -> None:
        if self.sources is None:
            raise ValueError("read-only final inspector cannot publish a final transition")
        if self.role_history_store.profile.configuration == B4 and history.routing is not None and history.routing.action == ROUTE_HANDOFF:
            return
        completed = history.acceptance
        if completed is None:
            return
        if completed.acceptance.result.outcome not in (ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF):
            return
        current = await validate_observed_output(completed.candidate, completed.acceptance.context,
                                                 sources=self.sources)
        if current.output is None or _claim_material(current.claims).decode() != completed.source_material:
            raise ValueError("original acceptance source/permission material changed before final publication")

    async def _check_current_completion(
        self, history: ObservedRoleHistory, state: IncidentState,
    ) -> None:
        await self._source_check(history)
        if self.role_history_store.profile.configuration != B4:
            return
        policy = self.role_history_store.profile.orchestration
        if self.routing_rules is None or not isinstance(policy, AdaptivePolicy):
            raise ValueError("publishing this stop requires the recorded routing decision")
        routing = history.routing
        assert routing is not None
        facts = await self.role_history_store.read_routing_facts(self.routing_rules, state, history, self.sources)
        decision = choose_action(
            state, facts, policy, agent_calls=routing.agent_calls, steps=routing.steps,
        )
        if facts != routing.facts or (decision.action, decision.reason) != (routing.action, routing.reason):
            raise ValueError("current installed policy no longer establishes original stop")

    async def _outcome(self, connection: AsyncConnection, request: SourceRunCompletionRequest) -> SourceRunCompletionResult | None:
        row = (await connection.execute(select(decision_outcomes).where(
            decision_outcomes.c.command_id == request.command_id))).mappings().one_or_none()
        if row is None:
            return None
        outcome = _stored(row, SourceRunCompletionResult)
        if outcome.command_id != request.command_id or outcome.request_hash != digest(write_model_json(request)):
            raise ValueError("final outcome differs from original request")
        if (row["disposition"], row["receipt_id"]) != (
            outcome.disposition, request.command_id if outcome.state is not None else None
        ):
            raise ValueError("The final outcome index differs from the saved document.")
        if outcome.state is not None:
            state = outcome.state
            saved = (await connection.execute(select(state_versions).where(
                incident_scope(state_versions, state.run_id, state.incident_id),
                state_versions.c.state_version == state.state_version))).mappings().one()
            receipt = (await connection.execute(select(commit_receipts).where(
                commit_receipts.c.receipt_id == request.command_id))).mappings().one()
            if _stored(saved, RunCompletionState) != state or (
                receipt["run_id"], receipt["incident_id"], receipt["to_state_version"], receipt["delta_id"]
            ) != (state.run_id, state.incident_id, state.state_version, request.command_id):
                raise ValueError("the final result needs the saved state and its change record")
        return outcome

    async def outcome(self, execution_id: str) -> SourceRunCompletionResult | None:
        async with read_transaction(self.role_history_store.engine) as connection:
            history = await self.role_history_store._load(connection, execution_id, lock=False)
            row = (await connection.execute(select(decision_commands).where(
                decision_commands.c.command_id == checked_id(execution_id)))).mappings().one_or_none()
            if row is None:
                return None
            request = _stored(row, SourceRunCompletionRequest)
            basis, _ = self._completion(history)
            if request.completion_hash != digest(write_model_json(history.events[-1])) or (
                request.command_id, request.execution_id, request.service_id, request.before
            ) != (execution_id, execution_id, self.role_history_store.service_id, basis):
                raise ValueError("the state change record belongs to a different final result")
            return await self._outcome(connection, request)

    async def submit(self, execution_id: str) -> SourceRunCompletionResult:
        if self.sources is None:
            raise ValueError("read-only final inspector cannot submit commands")
        existing = await self.outcome(execution_id)
        if existing is not None:
            return existing
        history = await self.role_history_store.inspect(execution_id)
        async with write_transaction(self.role_history_store.engine) as connection:
            original = await self.role_history_store._load(connection, execution_id, lock=True)
            if original != history:
                raise ValueError("the run changed before saving its final result")
            basis, assessment = self._completion(original)
            # Another call may save the same decision while this one waits for the lock.
            # Return that saved decision before reading the active state.
            prior = (await connection.execute(select(decision_commands).where(
                decision_commands.c.command_id == checked_id(execution_id)))).mappings().one_or_none()
            if prior is not None:
                known = _stored(prior, SourceRunCompletionRequest)
                if (known.execution_id, known.service_id, known.before, known.completion_hash) != (
                    execution_id, self.role_history_store.service_id, basis, digest(write_model_json(original.events[-1]))
                ):
                    raise ValueError("final command identity belongs to another completion")
                saved_result = await self._outcome(connection, known)
                if saved_result is None:
                    raise ValueError("original final transaction is incomplete; inspect rather than recreate")
                return saved_result
            state = await self.role_history_store._active(connection, basis)
            await self._check_current_completion(original, state)
            request = SourceRunCompletionRequest(schema_id=RUN_COMPLETION_REQUEST,
                command_id=checked_id(execution_id), execution_id=execution_id, service_id=self.role_history_store.service_id,
                completion_hash=digest(write_model_json(original.events[-1])), before=basis, created_at=self.clock())
            collision = (await connection.execute(select(decision_commands).where(
                decision_commands.c.command_id == request.command_id))).mappings().one_or_none()
            if collision is not None:
                old = _stored(collision, SourceRunCompletionRequest)
                if old.model_copy(update={"created_at": request.created_at}) != request:
                    raise ValueError("final command identity already belongs to another execution")
                request = old
                found = await self._outcome(connection, request)
                if found is not None:
                    return found
                raise ValueError("original final transaction is incomplete; inspect rather than recreate")
            raw = write_model_json(request)
            await connection.execute(insert(decision_commands).values(command_id=request.command_id,
                run_id=basis.run_id, incident_id=basis.incident_id, state_version=basis.state_version,
                created_at=request.created_at, document=raw, storage_sha256=hash_bytes(raw)))
            delta = build_run_completion_change(state, request, assessment)
            finished_state = None if delta is None else apply_run_completion(state, delta)
            preparation = SourceRunCompletionPreparation(schema_id=PREPARED_RUN_COMPLETION,
                command_id=request.command_id, request_hash=digest(write_model_json(request)), assessment=assessment, delta=delta)
            raw = write_model_json(preparation)
            await connection.execute(insert(decision_preparations).values(command_id=request.command_id,
                document=raw, storage_sha256=hash_bytes(raw)))
            await self._source_check(original)
            if finished_state is not None and delta is not None:
                await self._publish(connection, request, delta, finished_state)
            outcome = SourceRunCompletionResult(schema_id=RUN_COMPLETION_RESULT,
                command_id=request.command_id, request_hash=digest(write_model_json(request)),
                disposition=DECISION_COMMITTED if finished_state else DECISION_NOT_FINISHED, state=finished_state)
            raw = write_model_json(outcome)
            await connection.execute(insert(decision_outcomes).values(command_id=request.command_id,
                disposition=outcome.disposition, receipt_id=request.command_id if finished_state else None,
                document=raw, storage_sha256=hash_bytes(raw)))
            if finished_state is not None:
                event = SourceRunDeliveryEvent(schema_id=RUN_COMPLETION_EVENT,
                    event_id=request.command_id, command_id=request.command_id,
                    state=bind_run_completion_state(finished_state), delivery_status="waiting_for_delivery")
                raw = write_model_json(event)
                await connection.execute(insert(decision_outbox).values(event_id=event.event_id,
                    command_id=request.command_id, run_id=basis.run_id, incident_id=basis.incident_id,
                    state_version=finished_state.state_version, document=raw, storage_sha256=hash_bytes(raw)))
        return outcome

    async def artifacts(self, execution_id: str) -> dict[str, bytes]:
        """Return verified original request, preparation, outcome and commit bytes."""
        async with read_transaction(self.role_history_store.engine) as connection:
            history = await self.role_history_store._load(connection, execution_id, lock=False)
            artifacts, _ = await self._inspect_completion(connection, execution_id, history)
            return artifacts

    async def read_recorded_execution(
        self, execution_id: str, *, include_completion: bool,
    ) -> tuple[ObservedRoleHistory, dict[str, bytes], dict[str, bytes], SourceRunCompletionResult | None]:
        """Check the original role records and final result in one database read transaction."""
        role_history_files: dict[str, bytes] = {}
        async with read_transaction(self.role_history_store.engine) as connection:
            history = await self.role_history_store._load(connection, execution_id, lock=False, artifacts=role_history_files)
            finished_state, outcome = (await self._inspect_completion(connection, execution_id, history)
                                 if include_completion else ({}, None))
        return history, role_history_files, finished_state, outcome

    async def _inspect_completion(
        self, connection: AsyncConnection, execution_id: str, history: ObservedRoleHistory,
    ) -> tuple[dict[str, bytes], SourceRunCompletionResult | None]:
        row = (await connection.execute(select(decision_commands).where(
            decision_commands.c.command_id == checked_id(execution_id)))).mappings().one_or_none()
        if row is None:
            return {}, None
        request = _stored(row, SourceRunCompletionRequest)
        basis, assessment = self._completion(history)
        if (request.command_id, request.execution_id, request.service_id, request.before,
            request.completion_hash) != (execution_id, execution_id, self.role_history_store.service_id,
                                        basis, digest(write_model_json(history.events[-1]))):
            raise ValueError("original final request differs from original role completion")
        outcome = await self._outcome(connection, request)
        if outcome is None:
            raise ValueError("original final command remains unsettled")
        result = {"decision/request.json": checked_bytes(row["document"], row["storage_sha256"])}
        prep_row = (await connection.execute(select(decision_preparations).where(
            decision_preparations.c.command_id == execution_id))).mappings().one()
        preparation = _stored(prep_row, SourceRunCompletionPreparation)
        if (preparation.command_id, preparation.request_hash, preparation.assessment) != (
            execution_id, outcome.request_hash, assessment
        ):
            raise ValueError("the saved result differs from the verified final decision")
        outcome_row = (await connection.execute(select(decision_outcomes).where(
            decision_outcomes.c.command_id == execution_id))).mappings().one()
        result["decision/preparation.json"] = checked_bytes(prep_row["document"], prep_row["storage_sha256"])
        result["decision/outcome.json"] = checked_bytes(outcome_row["document"], outcome_row["storage_sha256"])
        if outcome.state is None:
            if preparation.delta is not None:
                raise ValueError("An outcome that leaves the incident open cannot close its state.")
            return result, outcome
        active_row = (await connection.execute(select(state_versions).where(
            incident_scope(state_versions, basis.run_id, basis.incident_id),
            state_versions.c.state_version == basis.state_version))).mappings().one()
        active = IncidentState.model_validate_json(checked_bytes(active_row["document"], active_row["storage_sha256"]))
        delta_row = (await connection.execute(select(state_deltas).where(
            incident_scope(state_deltas, basis.run_id, basis.incident_id),
            state_deltas.c.delta_id == execution_id))).mappings().one()
        delta = _stored(delta_row, RunCompletionChange)
        if preparation.delta != delta or apply_run_completion(active, delta) != outcome.state or (
            delta.decision.assessment.assessment_id != assessment.assessment_id
            or delta.decision.assessment.artifact_hash != digest(write_model_json(assessment))
        ):
            raise ValueError("state with a final decision is not the original prepared transition")
        state_row = (await connection.execute(select(state_versions).where(
            incident_scope(state_versions, basis.run_id, basis.incident_id),
            state_versions.c.state_version == outcome.state.state_version))).mappings().one()
        event_row = (await connection.execute(select(decision_outbox).where(
            decision_outbox.c.command_id == execution_id))).mappings().one()
        event = _stored(event_row, SourceRunDeliveryEvent)
        if (event.command_id, event.event_id, event.state) != (
            execution_id, execution_id, bind_run_completion_state(outcome.state)
        ):
            raise ValueError("final outbox differs from original committed State")
        for name, original in (("state", state_row), ("delta", delta_row), ("outbox", event_row)):
            result[f"decision/{name}.json"] = checked_bytes(original["document"], original["storage_sha256"])
        return result, outcome

    async def _publish(self, connection: AsyncConnection, request: SourceRunCompletionRequest,
                       delta: RunCompletionChange, state: RunCompletionState) -> None:
        raw_delta, raw_state = run_completion_json_bytes(delta), run_completion_json_bytes(state)
        await connection.execute(insert(state_deltas).values(run_id=state.run_id, incident_id=state.incident_id,
            delta_id=delta.delta_id, from_state_version=delta.from_state_version, to_state_version=delta.to_state_version,
            document=raw_delta, storage_sha256=hash_bytes(raw_delta)))
        await connection.execute(insert(state_versions).values(run_id=state.run_id, incident_id=state.incident_id,
            state_version=state.state_version, producing_delta_id=delta.delta_id,
            state_hash=bind_run_completion_state(state).state_hash.value, document=raw_state,
            storage_sha256=hash_bytes(raw_state)))
        updated = await connection.execute(update(incident_heads).where(
            incident_scope(incident_heads, state.run_id, state.incident_id),
            incident_heads.c.state_version == delta.from_state_version).values(state_version=state.state_version))
        if updated.rowcount != 1:
            raise ValueError("final compare-and-swap did not update exactly one original head")
        await connection.execute(insert(commit_receipts).values(receipt_id=request.command_id,
            run_id=state.run_id, incident_id=state.incident_id, to_state_version=state.state_version, delta_id=delta.delta_id))
