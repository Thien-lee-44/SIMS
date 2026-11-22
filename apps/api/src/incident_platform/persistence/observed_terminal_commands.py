"""Owner-only output4/policy-stop finalization, canonical CAS and original outbox.

No public acceptance/preparation importer or model call exists here. Stored old
terminal command families remain exact; these records use their own versions.
"""

from collections.abc import Callable
from typing import Literal, Self

from pydantic import model_validator
from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.router import AdaptivePolicy, RoutingDeriver, choose_action
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.dev30_source_observations import Dev30ObservedSources
from incident_platform.output.full_model import FullRecord
from incident_platform.output.observed_acceptance import _claim_material
from incident_platform.output.observed_model import ObservedStructuredOutput
from incident_platform.output.observed_validator import validate_observed_output
from incident_platform.persistence.observed_records import ObservedAcceptanceRecord
from incident_platform.persistence.observed_role_journal import ObservedRoleHistory, ObservedRoleJournal, _stored
from incident_platform.persistence.observed_role_records import ObservedRoleRound, ObservedRouting
from incident_platform.persistence.records import checked_bytes, checked_id, storage_digest
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.schema import (
    commit_receipts, incident_heads, state_deltas, state_versions,
    terminal_commands, terminal_outcomes, terminal_outbox, terminal_preparations,
)
from incident_platform.persistence.store import _scope
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.model import IncidentState
from incident_platform.state.observed_terminal import (
    ObservedAssessmentReference, ObservedTerminalBinding, ObservedTerminalDecision,
    ObservedTerminalDelta, ObservedTerminalState, apply_observed_terminal,
    bind_observed_terminal, canonical_observed_terminal,
)


class ObservedTerminalAssessment(FullRecord):
    schema_id: Literal["terminal_assessment"]
    schema_version: Literal["2.0.0"]
    assessment_id: StableId
    acceptance: ObservedAcceptanceRecord | None
    candidate: ObservedStructuredOutput | None
    policy_stop: ObservedRouting | None

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if self.policy_stop is not None:
            if self.policy_stop.action != "a7" or self.acceptance is not None or self.candidate is not None:
                raise ValueError("policy handoff retains actual stop facts and no invented candidate")
        elif self.acceptance is None or self.candidate is None:
            raise ValueError("output terminal assessment requires original candidate and acceptance")
        return self


class ObservedTerminalRequest(FullRecord):
    schema_id: Literal["terminal_command_request"]
    schema_version: Literal["2.0.0"]
    command_id: StableId
    execution_id: StableId
    owner_id: StableId
    completion_hash: StateHashRef
    before: StateBinding
    created_at: UtcTimestamp


class ObservedTerminalPreparation(FullRecord):
    schema_id: Literal["terminal_command_preparation"]
    schema_version: Literal["2.0.0"]
    command_id: StableId
    request_hash: StateHashRef
    assessment: ObservedTerminalAssessment
    delta: ObservedTerminalDelta | None


class ObservedTerminalOutcome(FullRecord):
    schema_id: Literal["terminal_command_outcome"]
    schema_version: Literal["2.0.0"]
    command_id: StableId
    request_hash: StateHashRef
    disposition: Literal["committed", "not_terminal"]
    state: ObservedTerminalState | None

    @model_validator(mode="after")
    def _committed(self) -> Self:
        if (self.disposition == "committed") != (self.state is not None):
            raise ValueError("only canonical commit outcomes contain terminal State")
        return self


class ObservedTerminalEvent(FullRecord):
    schema_id: Literal["terminal_outbox_event"]
    schema_version: Literal["2.0.0"]
    event_id: StableId
    command_id: StableId
    state: ObservedTerminalBinding
    delivery_status: Literal["pending"]


class ObservedTerminalStore:
    def __init__(self, journal: ObservedRoleJournal, *, sources: Dev30ObservedSources | None,
                 clock: Callable[[], str], deriver: RoutingDeriver | None = None) -> None:
        self.journal, self.sources, self.clock, self.deriver = journal, sources, clock, deriver

    def _completion(self, history: ObservedRoleHistory) -> tuple[StateBinding, ObservedTerminalAssessment]:
        completed = history.acceptance
        if self.journal.profile.configuration == "B4":
            routing = history.routing
            if routing is None or routing.action not in ("a6", "a7") or history.pending_role is not None or not isinstance(
                history.events[-1].observation, ObservedRouting
            ):
                raise ValueError("B4 terminal publication requires an actual final a6/a7 router decision")
            if routing.action == "a7":
                return routing.facts.basis, ObservedTerminalAssessment(schema_id="terminal_assessment",
                    schema_version="2.0.0", assessment_id=history.execution.execution_id,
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
                raise ValueError("canonical terminal commits require actual State basis")
            return context.basis.state, ObservedTerminalAssessment(schema_id="terminal_assessment",
                schema_version="2.0.0", assessment_id=history.execution.execution_id,
                acceptance=completed.acceptance, candidate=completed.candidate, policy_stop=None)
        routing = history.routing
        if routing is None or routing.action != "a7" or history.pending_role is not None:
            raise ValueError("original completion or owned policy stop is unavailable")
        return routing.facts.basis, ObservedTerminalAssessment(schema_id="terminal_assessment",
            schema_version="2.0.0", assessment_id=history.execution.execution_id,
            acceptance=None, candidate=None, policy_stop=routing)

    async def _source_check(self, history: ObservedRoleHistory) -> None:
        if self.sources is None:
            raise ValueError("read-only terminal inspector cannot publish a terminal transition")
        if self.journal.profile.configuration == "B4" and history.routing is not None and history.routing.action == "a7":
            return
        completed = history.acceptance
        if completed is None:
            return
        if completed.acceptance.result.outcome not in ("accepted_recommendation", "human_handoff"):
            return
        current = await validate_observed_output(completed.candidate, completed.acceptance.context,
                                                 sources=self.sources)
        if current.output is None or _claim_material(current.claims).decode() != completed.source_material:
            raise ValueError("original acceptance source/permission material changed before terminal publication")

    async def _outcome(self, connection: AsyncConnection, request: ObservedTerminalRequest) -> ObservedTerminalOutcome | None:
        row = (await connection.execute(select(terminal_outcomes).where(
            terminal_outcomes.c.command_id == request.command_id))).mappings().one_or_none()
        if row is None:
            return None
        outcome = _stored(row, ObservedTerminalOutcome)
        if outcome.command_id != request.command_id or outcome.request_hash != digest(exact_bytes(request)):
            raise ValueError("terminal outcome differs from original request")
        if (row["disposition"], row["receipt_id"]) != (
            outcome.disposition, request.command_id if outcome.state is not None else None
        ):
            raise ValueError("terminal outcome index differs from canonical document")
        if outcome.state is not None:
            state = outcome.state
            retained = (await connection.execute(select(state_versions).where(
                _scope(state_versions, state.run_id, state.incident_id),
                state_versions.c.state_version == state.state_version))).mappings().one()
            receipt = (await connection.execute(select(commit_receipts).where(
                commit_receipts.c.receipt_id == request.command_id))).mappings().one()
            if _stored(retained, ObservedTerminalState) != state or (
                receipt["run_id"], receipt["incident_id"], receipt["to_state_version"], receipt["delta_id"]
            ) != (state.run_id, state.incident_id, state.state_version, request.command_id):
                raise ValueError("terminal outcome has no original canonical State/receipt")
        return outcome

    async def outcome(self, execution_id: str) -> ObservedTerminalOutcome | None:
        async with read_transaction(self.journal.engine) as connection:
            history = await self.journal._load(connection, execution_id, lock=False)
            row = (await connection.execute(select(terminal_commands).where(
                terminal_commands.c.command_id == checked_id(execution_id)))).mappings().one_or_none()
            if row is None:
                return None
            request = _stored(row, ObservedTerminalRequest)
            basis, _ = self._completion(history)
            if request.completion_hash != digest(exact_bytes(history.events[-1])) or (
                request.command_id, request.execution_id, request.owner_id, request.before
            ) != (execution_id, execution_id, self.journal.owner_id, basis):
                raise ValueError("terminal receipt belongs to a different original completion")
            return await self._outcome(connection, request)

    async def submit(self, execution_id: str) -> ObservedTerminalOutcome:
        if self.sources is None:
            raise ValueError("read-only terminal inspector cannot submit commands")
        existing = await self.outcome(execution_id)
        if existing is not None:
            return existing
        history = await self.journal.inspect(execution_id)
        async with write_transaction(self.journal.engine) as connection:
            original = await self.journal._load(connection, execution_id, lock=True)
            if original != history:
                raise ValueError("owned execution changed before finalization")
            basis, assessment = self._completion(original)
            # A concurrent same-command publisher may have committed while this
            # transaction waited for the execution lock. Reconcile before asking
            # the active-State reader to interpret an already-terminal head.
            prior = (await connection.execute(select(terminal_commands).where(
                terminal_commands.c.command_id == checked_id(execution_id)))).mappings().one_or_none()
            if prior is not None:
                known = _stored(prior, ObservedTerminalRequest)
                if (known.execution_id, known.owner_id, known.before, known.completion_hash) != (
                    execution_id, self.journal.owner_id, basis, digest(exact_bytes(original.events[-1]))
                ):
                    raise ValueError("terminal command identity belongs to another completion")
                reconciled = await self._outcome(connection, known)
                if reconciled is None:
                    raise ValueError("original terminal transaction is incomplete; inspect rather than recreate")
                return reconciled
            state = await self.journal._active(connection, basis)
            await self._source_check(original)
            if self.journal.profile.configuration == "B4":
                policy = self.journal.profile.orchestration
                if self.deriver is None or not isinstance(policy, AdaptivePolicy):
                    raise ValueError("actual routing owner is required to publish a policy stop")
                routing = original.routing
                assert routing is not None
                from incident_platform.experiments.b4_sandbox_routing import B4SandboxRoutingDeriver

                if isinstance(self.deriver, B4SandboxRoutingDeriver):
                    if self.journal._calls is None:
                        raise ValueError("synthetic terminal routing requires the original installed source owner")
                    self.journal._calls.require_source_owner(self.sources)
                    facts = await self.deriver.derive_for_journal(state, original, self.sources)
                else:
                    facts = self.deriver.derive(state)
                decision = choose_action(state, facts, policy, agent_calls=routing.agent_calls, steps=routing.steps)
                if facts != routing.facts or (decision.action, decision.reason) != (routing.action, routing.reason):
                    raise ValueError("current installed policy no longer establishes original stop")
            request = ObservedTerminalRequest(schema_id="terminal_command_request", schema_version="2.0.0",
                command_id=checked_id(execution_id), execution_id=execution_id, owner_id=self.journal.owner_id,
                completion_hash=digest(exact_bytes(original.events[-1])), before=basis, created_at=self.clock())
            collision = (await connection.execute(select(terminal_commands).where(
                terminal_commands.c.command_id == request.command_id))).mappings().one_or_none()
            if collision is not None:
                old = _stored(collision, ObservedTerminalRequest)
                if old.model_copy(update={"created_at": request.created_at}) != request:
                    raise ValueError("terminal command identity already belongs to another execution")
                request = old
                found = await self._outcome(connection, request)
                if found is not None:
                    return found
                raise ValueError("original terminal transaction is incomplete; inspect rather than recreate")
            raw = exact_bytes(request)
            await connection.execute(insert(terminal_commands).values(command_id=request.command_id,
                run_id=basis.run_id, incident_id=basis.incident_id, state_version=basis.state_version,
                created_at=request.created_at, document=raw, storage_sha256=storage_digest(raw)))
            result = None if assessment.acceptance is None else assessment.acceptance.result
            terminal_outcome: Literal["accepted_recommendation", "human_handoff"] | None = None
            if assessment.policy_stop is not None or (result is not None and result.outcome == "human_handoff"):
                terminal_outcome = "human_handoff"
            elif result is not None and result.outcome == "accepted_recommendation":
                terminal_outcome = "accepted_recommendation"
            delta = None
            terminal = None
            if terminal_outcome in ("accepted_recommendation", "human_handoff"):
                unverified = () if result is None or result.verification is None else tuple(sorted(
                    judgment.claim_id for judgment in result.verification.judgments if judgment.status != "supported"))
                if assessment.policy_stop is None:
                    assert assessment.candidate is not None
                    if result is not None and result.outcome == "human_handoff" and result.output is None:
                        if result.operator_decision_requested is None:
                            raise ValueError("verifier fallback lacks its original operator decision request")
                        reason = "Independent acceptance requires operator review: " + result.operator_decision_requested
                    else:
                        reason = assessment.candidate.terminal.reason
                else:
                    reason = "Owned policy stop: " + assessment.policy_stop.reason
                decision_value = ObservedTerminalDecision(decision_id=request.command_id, basis=basis,
                    outcome=terminal_outcome, reason=reason,
                    assessment=ObservedAssessmentReference(schema_id="terminal_assessment", schema_version="2.0.0",
                        assessment_id=assessment.assessment_id, artifact_hash=digest(exact_bytes(assessment))),
                    unresolved_conflict_ids=tuple(sorted(item.conflict_id for item in state.conflicts if item.status == "unresolved")),
                    mandatory_missing_information_ids=tuple(sorted(item.missing_information_id for item in state.mandatory_missing_information)),
                    unverified_claim_ids=unverified)
                delta = ObservedTerminalDelta(schema_id="state_delta", schema_version="3.0.0",
                    delta_id=request.command_id, run_id=basis.run_id, incident_id=basis.incident_id,
                    from_state_version=basis.state_version, to_state_version=basis.state_version + 1, before=basis,
                    actor={"kind": "service", "actor_id":self.journal.owner_id,"role":None},
                    cause=decision_value.reason, created_at=request.created_at,
                    transition_rules_version="observed-terminal-state-transition-r1", operation="finalize_incident",
                    decision=decision_value)
                terminal = apply_observed_terminal(state, delta)
            preparation = ObservedTerminalPreparation(schema_id="terminal_command_preparation", schema_version="2.0.0",
                command_id=request.command_id, request_hash=digest(exact_bytes(request)), assessment=assessment, delta=delta)
            raw = exact_bytes(preparation)
            await connection.execute(insert(terminal_preparations).values(command_id=request.command_id,
                document=raw, storage_sha256=storage_digest(raw)))
            await self._source_check(original)
            if terminal is not None and delta is not None:
                await self._publish(connection, request, delta, terminal)
            outcome = ObservedTerminalOutcome(schema_id="terminal_command_outcome", schema_version="2.0.0",
                command_id=request.command_id, request_hash=digest(exact_bytes(request)),
                disposition="committed" if terminal else "not_terminal", state=terminal)
            raw = exact_bytes(outcome)
            await connection.execute(insert(terminal_outcomes).values(command_id=request.command_id,
                disposition=outcome.disposition, receipt_id=request.command_id if terminal else None,
                document=raw, storage_sha256=storage_digest(raw)))
            if terminal is not None:
                event = ObservedTerminalEvent(schema_id="terminal_outbox_event", schema_version="2.0.0",
                    event_id=request.command_id, command_id=request.command_id,
                    state=bind_observed_terminal(terminal), delivery_status="pending")
                raw = exact_bytes(event)
                await connection.execute(insert(terminal_outbox).values(event_id=event.event_id,
                    command_id=request.command_id, run_id=basis.run_id, incident_id=basis.incident_id,
                    state_version=terminal.state_version, document=raw, storage_sha256=storage_digest(raw)))
        return outcome

    async def artifacts(self, execution_id: str) -> dict[str, bytes]:
        """Return verified original request, preparation, outcome and commit bytes."""
        async with read_transaction(self.journal.engine) as connection:
            history = await self.journal._load(connection, execution_id, lock=False)
            artifacts, _ = await self._inspect_terminal(connection, execution_id, history)
            return artifacts

    async def inspect_owned_execution(
        self, execution_id: str, *, include_terminal: bool,
    ) -> tuple[ObservedRoleHistory, dict[str, bytes], dict[str, bytes], ObservedTerminalOutcome | None]:
        """Read checked original role and terminal artifacts in one database snapshot."""
        journal_artifacts: dict[str, bytes] = {}
        async with read_transaction(self.journal.engine) as connection:
            history = await self.journal._load(connection, execution_id, lock=False, artifacts=journal_artifacts)
            terminal, outcome = (await self._inspect_terminal(connection, execution_id, history)
                                 if include_terminal else ({}, None))
        return history, journal_artifacts, terminal, outcome

    async def _inspect_terminal(
        self, connection: AsyncConnection, execution_id: str, history: ObservedRoleHistory,
    ) -> tuple[dict[str, bytes], ObservedTerminalOutcome | None]:
        row = (await connection.execute(select(terminal_commands).where(
            terminal_commands.c.command_id == checked_id(execution_id)))).mappings().one_or_none()
        if row is None:
            return {}, None
        request = _stored(row, ObservedTerminalRequest)
        basis, assessment = self._completion(history)
        if (request.command_id, request.execution_id, request.owner_id, request.before,
            request.completion_hash) != (execution_id, execution_id, self.journal.owner_id,
                                        basis, digest(exact_bytes(history.events[-1]))):
            raise ValueError("original terminal request differs from original role completion")
        outcome = await self._outcome(connection, request)
        if outcome is None:
            raise ValueError("original terminal command remains unsettled")
        result = {"terminal/request.json": checked_bytes(row["document"], row["storage_sha256"])}
        prep_row = (await connection.execute(select(terminal_preparations).where(
            terminal_preparations.c.command_id == execution_id))).mappings().one()
        preparation = _stored(prep_row, ObservedTerminalPreparation)
        if (preparation.command_id, preparation.request_hash, preparation.assessment) != (
            execution_id, outcome.request_hash, assessment
        ):
            raise ValueError("original terminal preparation differs from owned assessment")
        outcome_row = (await connection.execute(select(terminal_outcomes).where(
            terminal_outcomes.c.command_id == execution_id))).mappings().one()
        result["terminal/preparation.json"] = checked_bytes(prep_row["document"], prep_row["storage_sha256"])
        result["terminal/outcome.json"] = checked_bytes(outcome_row["document"], outcome_row["storage_sha256"])
        if outcome.state is None:
            if preparation.delta is not None:
                raise ValueError("nonterminal original outcome cannot contain terminal delta")
            return result, outcome
        active_row = (await connection.execute(select(state_versions).where(
            _scope(state_versions, basis.run_id, basis.incident_id),
            state_versions.c.state_version == basis.state_version))).mappings().one()
        active = IncidentState.model_validate_json(checked_bytes(active_row["document"], active_row["storage_sha256"]))
        delta_row = (await connection.execute(select(state_deltas).where(
            _scope(state_deltas, basis.run_id, basis.incident_id),
            state_deltas.c.delta_id == execution_id))).mappings().one()
        delta = _stored(delta_row, ObservedTerminalDelta)
        if preparation.delta != delta or apply_observed_terminal(active, delta) != outcome.state or (
            delta.decision.assessment.assessment_id != assessment.assessment_id
            or delta.decision.assessment.artifact_hash != digest(exact_bytes(assessment))
        ):
            raise ValueError("terminal State is not the original prepared transition")
        state_row = (await connection.execute(select(state_versions).where(
            _scope(state_versions, basis.run_id, basis.incident_id),
            state_versions.c.state_version == outcome.state.state_version))).mappings().one()
        event_row = (await connection.execute(select(terminal_outbox).where(
            terminal_outbox.c.command_id == execution_id))).mappings().one()
        event = _stored(event_row, ObservedTerminalEvent)
        if (event.command_id, event.event_id, event.state) != (
            execution_id, execution_id, bind_observed_terminal(outcome.state)
        ):
            raise ValueError("terminal outbox differs from original committed State")
        for name, original in (("state", state_row), ("delta", delta_row), ("outbox", event_row)):
            result[f"terminal/{name}.json"] = checked_bytes(original["document"], original["storage_sha256"])
        return result, outcome

    async def _publish(self, connection: AsyncConnection, request: ObservedTerminalRequest,
                       delta: ObservedTerminalDelta, state: ObservedTerminalState) -> None:
        raw_delta, raw_state = canonical_observed_terminal(delta), canonical_observed_terminal(state)
        await connection.execute(insert(state_deltas).values(run_id=state.run_id, incident_id=state.incident_id,
            delta_id=delta.delta_id, from_state_version=delta.from_state_version, to_state_version=delta.to_state_version,
            document=raw_delta, storage_sha256=storage_digest(raw_delta)))
        await connection.execute(insert(state_versions).values(run_id=state.run_id, incident_id=state.incident_id,
            state_version=state.state_version, producing_delta_id=delta.delta_id,
            state_hash=bind_observed_terminal(state).state_hash.value, document=raw_state,
            storage_sha256=storage_digest(raw_state)))
        updated = await connection.execute(update(incident_heads).where(
            _scope(incident_heads, state.run_id, state.incident_id),
            incident_heads.c.state_version == delta.from_state_version).values(state_version=state.state_version))
        if updated.rowcount != 1:
            raise ValueError("terminal compare-and-swap did not update exactly one original head")
        await connection.execute(insert(commit_receipts).values(receipt_id=request.command_id,
            run_id=state.run_id, incident_id=state.incident_id, to_state_version=state.state_version, delta_id=delta.delta_id))
