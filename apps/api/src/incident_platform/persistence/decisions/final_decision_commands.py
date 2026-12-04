"""Save a final decision and its event to send together.

Check the current state revision under lock. Keep model calls outside the transaction.
Add each request and check to history. Save a decision only from the original work.
"""

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import replace
from typing import cast

from pydantic import TypeAdapter
from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.acceptance import ACCEPTANCE_CANCELLED, ACCEPTANCE_FAILED
from incident_platform.output.check_output_references import CommonSources
from incident_platform.output.final_decision import (
    DecisionAssessment,
    DecisionReviewSetup,
    PreparedDecision,
    decision_assessment_json_bytes,
    prepare_decision_with_state_review,
    prepare_final_decision_with_review,
)
from incident_platform.output.policy import acceptance_policy_hash
from incident_platform.output.reference_acceptance import CommonAcceptanceBinding
from incident_platform.output.reference_output_context import common_policy_hash
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_EVENT,
    DECISION_NOT_FINISHED,
    DECISION_RESULT,
    DECISION_REVIEW_CANCELLED,
    DECISION_REVIEW_FAILED,
    PREPARED_DECISION,
    CommandAcceptance,
    DecisionCommandOutcome,
    DecisionCommandPreparation,
    DecisionCommandRequest,
    DecisionEventToSend,
    FinalDecisionRunCheck,
    OperatorAuthorization,
    OperatorAuthorizationPort,
    OperatorIntent,
    StateReviewIntent,
)
from incident_platform.persistence.decisions.final_decision_sources import load_decision_sources
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    DECISION_EXECUTION_MISMATCH,
    DECISION_SOURCE_DRIFT,
    DECISION_SOURCE_REJECTED,
    INCIDENT_NOT_REGISTERED,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import checked_bytes, checked_id, source_document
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
from incident_platform.persistence.state_rows import incident_scope, state_from_row
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.final_state import (
    DECISION_CHANGE_KIND,
    DECISION_STATE_KIND,
    DecisionRecord,
    FinalDecision,
    IncidentDecisionBinding,
    IncidentDecisionChange,
    IncidentDecisionState,
    OperatorAudit,
    ProposedOutputReference,
    bind_incident_decision_state,
    decision_hash,
    decision_record_json_bytes,
    load_incident_decision_change,
    load_incident_decision_state,
)
from incident_platform.state.finish_incident import apply_incident_decision_change
from incident_platform.state.model import IncidentState


def _wire(value: DecisionRecord) -> bytes:
    return write_stable_json(type(value).model_validate(value).model_dump(mode="json"))


def _digest(raw: bytes) -> StateHashRef:
    return StateHashRef(
        value=hash_bytes(raw),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
    )


def _document[T: DecisionRecord](row: RowMapping, model: type[T]) -> T:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    result = model.model_validate(strict_json_loads(raw))
    if _wire(result) != raw:
        raise PersistenceError(
            "DECISION_STORAGE_MISMATCH", "The saved command differs from its required JSON form."
        )
    return result


def _lifecycle(row: RowMapping) -> IncidentState | IncidentDecisionState:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    document = strict_json_loads(raw)
    if not isinstance(document, dict) or document.get("schema_id") != DECISION_STATE_KIND:
        return state_from_row(row)
    state = load_incident_decision_state(raw)
    binding = bind_incident_decision_state(state)
    if (binding.run_id, binding.incident_id, binding.state_version, binding.state_hash.value) != (
        row["run_id"],
        row["incident_id"],
        row["state_version"],
        row["state_hash"],
    ):
        raise PersistenceError(
            "DECISION_STORAGE_MISMATCH", "The saved state index differs from the document."
        )
    return state


async def _current(
    connection: AsyncConnection, run_id: str, incident_id: str, *, lock: bool
) -> IncidentState | IncidentDecisionState:
    query = select(incident_heads).where(incident_scope(incident_heads, run_id, incident_id))
    head = (
        (await connection.execute(query.with_for_update() if lock else query))
        .mappings()
        .one_or_none()
    )
    if head is None:
        raise PersistenceError(
            INCIDENT_NOT_REGISTERED, "Register the incident before saving a final decision."
        )
    row = (
        (
            await connection.execute(
                select(state_versions).where(
                    incident_scope(state_versions, run_id, incident_id),
                    state_versions.c.state_version == head["state_version"],
                )
            )
        )
        .mappings()
        .one()
    )
    return _lifecycle(row)


def _binding(state: IncidentState | IncidentDecisionState) -> StateBinding | IncidentDecisionBinding:
    return (
        bind_incident_decision_state(state)
        if isinstance(state, IncidentDecisionState)
        else bind_incident_state(state)
    )


class DecisionCommandStore:
    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        service_id: str,
        clock: Callable[[], str],
        completion_check: FinalDecisionRunCheck,
        state_review: DecisionReviewSetup | None = None,
        shared_review: CommonAcceptanceBinding | None = None,
        operators: OperatorAuthorizationPort | None = None,
    ) -> None:
        self._sources, self._engine = sources, sources.engine
        self._service_id, self._clock = checked_id(service_id), clock
        # Only installed policy/assessor are used; all runtime source ports below
        # are independently loaded from the incident database and saved change records.
        self._state_review = None if state_review is None else state_review.checked()
        self._shared_review = None if shared_review is None else shared_review.checked()
        self._operators = operators
        self._completion_check = completion_check

    def uses_installation(
        self,
        *,
        sources: SourceObservationStore,
        clock: Callable[[], str],
        completion_check: FinalDecisionRunCheck,
    ) -> bool:
        return (
            self._sources is sources
            and self._engine is sources.engine
            and self._clock is clock
            and self._completion_check is completion_check
        )

    def _request(self, value: DecisionCommandRequest) -> DecisionCommandRequest:
        request = DecisionCommandRequest.model_validate(source_document(value))
        if request.service_id != self._service_id:
            raise PersistenceError(
                "DECISION_INSTALLATION_MISMATCH", "request names another command service"
            )
        intent = request.intent
        if isinstance(intent, StateReviewIntent):
            if self._state_review is None or acceptance_policy_hash(
                intent.policy
            ) != acceptance_policy_hash(self._state_review.bundle):
                raise PersistenceError(
                    "DECISION_INSTALLATION_MISMATCH",
                    "The state review request differs from the installed policy.",
                )
            if (
                intent.context.policy != intent.policy.policy
                or intent.context.handoff_decision_requested
                != intent.policy.handoff_decision_requested
            ):
                raise PersistenceError(
                    "DECISION_INSTALLATION_MISMATCH",
                    "The state review context differs from the installed policy.",
                )
        elif not isinstance(intent, OperatorIntent):
            if self._shared_review is None or common_policy_hash(
                intent.context.bundle
            ) != common_policy_hash(self._shared_review.bundle):
                raise PersistenceError(
                    "DECISION_INSTALLATION_MISMATCH",
                    "The output review request differs from the shared output policy.",
                )
        elif self._operators is None:
            raise PersistenceError(
                "OPERATOR_AUTHORIZATION_UNAVAILABLE",
                "The service that checks operator identity and permission is not set up.",
            )
        if not isinstance(intent, OperatorIntent):
            limit = (
                intent.policy.policy.max_raw_output_chars
                if isinstance(intent, StateReviewIntent)
                else intent.context.bundle.policy.max_raw_output_chars
            )
            if len(write_stable_json(intent.candidate.model_dump(mode="json"))) > limit:
                raise PersistenceError(
                    "DECISION_CANDIDATE_TOO_LARGE", "The reply exceeds the configured size limit."
                )
        return request

    async def current(self, run_id: str, incident_id: str) -> IncidentState | IncidentDecisionState:
        async with read_transaction(self._engine) as connection:
            return await _current(
                connection, checked_id(run_id), checked_id(incident_id), lock=False
            )

    async def outcome(self, command_id: str) -> DecisionCommandOutcome | None:
        """Read the stored outcome after a commit reply was lost."""
        async with read_transaction(self._engine) as connection:
            return await self._outcome(connection, checked_id(command_id))

    async def find_decision_to_send(self, event_id: str) -> DecisionEventToSend | None:
        async with read_transaction(self._engine) as connection:
            row = (
                (
                    await connection.execute(
                        select(decision_outbox).where(
                            decision_outbox.c.event_id == checked_id(event_id)
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                return None
            event = _document(row, DecisionEventToSend)
            if (
                event.event_id,
                event.command_id,
                event.state.run_id,
                event.state.incident_id,
                event.state.state_version,
            ) != (
                row["event_id"],
                row["command_id"],
                row["run_id"],
                row["incident_id"],
                row["state_version"],
            ):
                raise PersistenceError(
                    "DECISION_STORAGE_MISMATCH", "The outbox index does not match the event to send."
                )
            outcome = await self._outcome(connection, event.command_id)
            if (
                outcome is None
                or outcome.state is None
                or bind_incident_decision_state(outcome.state) != event.state
            ):
                raise PersistenceError(
                    "DECISION_STORAGE_MISMATCH", "outbox has no matching committed State"
                )
            return event

    async def submit(self, value: DecisionCommandRequest) -> DecisionCommandOutcome:
        request = self._request(value)
        existing, created_at = await self._reserve(request)
        if existing is not None:
            return existing
        try:
            prepared = await self._prepare(request, created_at)
            await self._save_preparation(request, prepared)
        except CommitOutcomeUnknown:
            raise
        except asyncio.CancelledError as exc:
            if COMMIT_OUTCOME_UNKNOWN not in getattr(exc, "__notes__", ()):
                try:
                    await self._failure(request, DECISION_REVIEW_CANCELLED, "DECISION_CANCELLED")
                except (PersistenceError, asyncio.CancelledError):
                    exc.add_note("DECISION_CANCELLATION_RETENTION_UNCERTAIN")
            raise
        except Exception as exc:
            try:
                await self._failure(
                    request,
                    DECISION_REVIEW_FAILED,
                    exc.code
                    if isinstance(exc, PersistenceError)
                    else "DECISION_PREPARATION_FAILURE",
                )
            except (PersistenceError, asyncio.CancelledError):
                exc.add_note("DECISION_FAILURE_RETENTION_UNCERTAIN")
            raise
        return await self._finish(request)

    async def resume_prepared(self, value: DecisionCommandRequest) -> DecisionCommandOutcome:
        """Finish the saved command using its earlier assessment."""
        return await self._finish(self._request(value))

    async def _reserve(
        self, request: DecisionCommandRequest
    ) -> tuple[DecisionCommandOutcome | None, str]:
        async with write_transaction(self._engine) as connection:
            return await self._reserve_on(connection, request)

    async def _reserve_on(
        self, connection: AsyncConnection, request: DecisionCommandRequest
    ) -> tuple[DecisionCommandOutcome | None, str]:
        before, raw = request.before, _wire(request)
        current = await _current(connection, before.run_id, before.incident_id, lock=True)
        known = (
            (
                await connection.execute(
                    select(decision_commands).where(
                        decision_commands.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if known is not None:
            saved = _document(known, DecisionCommandRequest)
            if _wire(saved) != raw:
                raise PersistenceError(
                    "DECISION_COMMAND_CONFLICT", "command ID belongs to different intent"
                )
            await self._load_reserved_request(connection, request)
            outcome = await self._outcome(connection, request.command_id)
            if outcome is None:
                raise PersistenceError(
                    "DECISION_RESULT_UNKNOWN",
                    "Check the saved decision request to find out whether it finished.",
                )
            return outcome, cast(str, known["created_at"])
        if _binding(current) != before:
            raise PersistenceError(
                "DECISION_STALE_STATE", "Use the current saved incident state for the decision."
            )
        if (
            await connection.execute(
                select(commit_receipts.c.receipt_id).where(
                    commit_receipts.c.receipt_id == request.command_id
                )
            )
        ).first() is not None:
            raise PersistenceError(
                "DECISION_COMMAND_CONFLICT", "Another command already uses this record ID."
            )
        created = TypeAdapter(UtcTimestamp).validate_python(self._clock())
        await connection.execute(
            insert(decision_commands).values(
                command_id=request.command_id,
                run_id=before.run_id,
                incident_id=before.incident_id,
                state_version=before.state_version,
                created_at=created,
                document=raw,
                storage_sha256=hash_bytes(raw),
            )
        )
        return None, created

    async def _prepare(
        self, request: DecisionCommandRequest, created: str
    ) -> DecisionCommandPreparation:
        intent = request.intent
        if isinstance(intent, OperatorIntent):
            return await self._prepare_operator(request, created)
        async with write_transaction(self._engine) as connection:
            current = await _current(
                connection, request.before.run_id, request.before.incident_id, lock=True
            )
            if _binding(current) != request.before:
                raise PersistenceError(
                    "DECISION_STALE_STATE", "active basis changed before assessment"
                )
            loaded = await load_decision_sources(self._sources, connection, request)
            material = loaded.material(request)
            await connection.run_sync(self._verify_execution_on, request)
        # No database connection/transaction remains open during model assessment.
        if isinstance(intent, StateReviewIntent):
            assert self._state_review is not None
            binding = replace(
                self._state_review,
                sources=loaded.reader,
                evaluations=loaded.evaluations,
                contexts=loaded.contexts,
            )
            proposal = await prepare_decision_with_state_review(
                intent.candidate,
                loaded.state,
                intent.context,
                binding=binding,
                assessment_id=request.command_id,
                decision_id=request.command_id,
                reason=request.reason,
            )
        else:
            assert self._shared_review is not None
            common = replace(
                self._shared_review,
                sources=CommonSources(
                    state_sources=loaded.reader,
                    state_evaluation_reader=loaded.evaluations,
                    state_context=loaded.contexts,
                ),
            )
            proposal = await prepare_final_decision_with_review(
                intent.candidate,
                loaded.state,
                intent.context,
                binding=common,
                assessment_id=request.command_id,
                decision_id=request.command_id,
                reason=request.reason,
            )
        return self._prepared_acceptance(request, created, proposal, material)

    def _prepared_acceptance(
        self,
        request: DecisionCommandRequest,
        created: str,
        proposal: PreparedDecision,
        material: bytes,
    ) -> DecisionCommandPreparation:
        intent = request.intent
        assert not isinstance(intent, OperatorIntent)
        result = proposal.result
        observation: dict[str, object] = {
            "kind": intent.kind,
            "context": intent.context,
            "candidate": intent.candidate,
            "output": result.output,
            "claim_checks": () if result.verification is None else result.verification.claim_checks,
        }
        if isinstance(intent, StateReviewIntent):
            observation["policy"] = intent.policy
        acceptance = CommandAcceptance.model_validate(
            {
                "outcome": result.outcome,
                "observation": observation,
                "violations": [v.to_dict() for v in result.violations],
                "operator_decision_requested": result.operator_decision_requested,
            }
        )
        return self._observed_preparation(
            request, created, proposal.assessment, acceptance, proposal.decision, material
        )

    def _observed_preparation(
        self, request: DecisionCommandRequest, created: str,
        assessment: DecisionAssessment | None, acceptance: CommandAcceptance,
        decision: FinalDecision | None, material: bytes,
    ) -> DecisionCommandPreparation:
        """Build a saved preparation from the producer's review result."""
        delta = None
        if decision is not None:
            delta = IncidentDecisionChange.model_validate(
                {
                    "schema_id": DECISION_CHANGE_KIND,
                    "delta_id": request.delta_id,
                    "run_id": request.before.run_id,
                    "incident_id": request.before.incident_id,
                    "from_state_version": request.before.state_version,
                    "to_state_version": request.before.state_version + 1,
                    "before": request.before,
                    "actor": {"kind": "service", "actor_id": self._service_id, "role": None},
                    "cause": request.reason,
                    "created_at": created,
                    "change_rule": "record_incident_decision",
                    "change": {"operation": "finalize_incident", "decision": decision},
                }
            )
        return DecisionCommandPreparation(
            schema_id=PREPARED_DECISION,
            command_id=request.command_id,
            request_hash=_digest(_wire(request)),
            delta=delta,
            assessment=assessment,
            acceptance=acceptance,
            authorization=None,
            source_material=material.decode(),
        )

    async def _prepare_operator(
        self, request: DecisionCommandRequest, created: str
    ) -> DecisionCommandPreparation:
        assert isinstance(request.intent, OperatorIntent) and self._operators is not None
        async with read_transaction(self._engine) as connection:
            current = await _current(
                connection, request.before.run_id, request.before.incident_id, lock=False
            )
        if not isinstance(current, IncidentDecisionState) or bind_incident_decision_state(current) != request.before:
            raise PersistenceError(
                "DECISION_STALE_STATE", "operator command requires the exact final head"
            )
        authorization = OperatorAuthorization.model_validate(
            source_document(
                self._operators.authorize(
                    DecisionCommandRequest.model_validate(source_document(request))
                )
            )
        )
        self._authorization(request, authorization)
        proposed = request.intent.proposed_revision
        reference = None
        if proposed is not None:
            if proposed.basis.kind != "state" or proposed.basis.state != current.active_basis:
                raise PersistenceError(
                    "OPERATOR_REVISION_BASIS",
                    "The change must use the original incident state for the final decision.",
                )
            reference = ProposedOutputReference(
                schema_id=proposed.schema_id,
                artifact_hash=_digest(write_stable_json(proposed.model_dump(mode="json"))),
            )
        audit = OperatorAudit(
            schema_id="operator_decision_audit",
            audit_id=request.command_id,
            before=request.intent.before,
            decision_id=current.final_decision.decision_id,
            actor_id=authorization.actor_id,
            authorization_id=authorization.authorization_id,
            authorization_source=authorization.source_id,
            authorization_policy_version=authorization.policy_version,
            decision=request.intent.decision,
            reason=request.reason,
            created_at=created,
            proposed_revision=reference,
        )
        delta = IncidentDecisionChange.model_validate(
            {
                "schema_id": DECISION_CHANGE_KIND,
                "delta_id": request.delta_id,
                "run_id": request.before.run_id,
                "incident_id": request.before.incident_id,
                "from_state_version": request.before.state_version,
                "to_state_version": request.before.state_version + 1,
                "before": request.before,
                "actor": {"kind": "operator", "actor_id": authorization.actor_id, "role": None},
                "cause": request.reason,
                "created_at": created,
                "change_rule": "record_incident_decision",
                "change": {"operation": "record_operator_decision", "audit": audit},
            }
        )
        return DecisionCommandPreparation(
            schema_id=PREPARED_DECISION,
            command_id=request.command_id,
            request_hash=_digest(_wire(request)),
            delta=delta,
            assessment=None,
            acceptance=None,
            authorization=authorization,
            source_material="",
        )

    def _authorization(
        self, request: DecisionCommandRequest, authorization: OperatorAuthorization
    ) -> None:
        if self._operators is None or authorization.request_hash != _digest(_wire(request)):
            raise PersistenceError(
                "OPERATOR_AUTHORIZATION_MISMATCH",
                "installed authorization differs from exact command intent",
            )

    def _verify_execution_on(self, connection: Connection, request: DecisionCommandRequest) -> None:
        selected = DecisionCommandRequest.model_validate(source_document(request))
        expected = _wire(selected)
        checked = self._completion_check.verify_on(connection, selected)
        if inspect.iscoroutine(checked):
            checked.close()
        if checked is not None or _wire(selected) != expected:
            raise PersistenceError(
                DECISION_EXECUTION_MISMATCH,
                "The run service changed the context or call counts.",
            )

    def _verify_operator_on(
        self,
        connection: Connection,
        request: DecisionCommandRequest,
        authorization: OperatorAuthorization,
    ) -> None:
        assert self._operators is not None
        selected_request = DecisionCommandRequest.model_validate(source_document(request))
        selected_authorization = OperatorAuthorization.model_validate(
            source_document(authorization)
        )
        checked = self._operators.verify_on(connection, selected_authorization, selected_request)
        if inspect.iscoroutine(checked):
            checked.close()
        if (
            checked is not None
            or _wire(selected_request) != _wire(request)
            or _wire(selected_authorization) != _wire(authorization)
        ):
            raise PersistenceError(
                "OPERATOR_AUTHORIZATION_MISMATCH",
                "The service that checks permission changed the requested scope.",
            )

    async def _save_preparation(
        self, request: DecisionCommandRequest, prepared: DecisionCommandPreparation
    ) -> None:
        async with write_transaction(self._engine) as connection:
            await self._save_preparation_on(connection, request, prepared)

    async def _save_preparation_on(
        self, connection: AsyncConnection, request: DecisionCommandRequest,
        prepared: DecisionCommandPreparation,
    ) -> None:
        raw = _wire(prepared)
        await self._load_reserved_request(connection, request)
        await connection.execute(
            insert(decision_preparations).values(
                command_id=request.command_id, document=raw, storage_sha256=hash_bytes(raw)
            )
        )

    async def _load_reserved_request(
        self, connection: AsyncConnection, request: DecisionCommandRequest
    ) -> RowMapping:
        row = (
            (
                await connection.execute(
                    select(decision_commands).where(
                        decision_commands.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None or _wire(_document(row, DecisionCommandRequest)) != _wire(request):
            raise PersistenceError(
                "FINAL_COMMAND_RESERVATION_MISSING", "original exact command reservation is unavailable"
            )
        if (row["run_id"], row["incident_id"], row["state_version"]) != (
            request.before.run_id,
            request.before.incident_id,
            request.before.state_version,
        ):
            raise PersistenceError(
                "DECISION_STORAGE_MISMATCH", "command index differs from original basis"
            )
        TypeAdapter(UtcTimestamp).validate_python(row["created_at"])
        return row

    async def _finish(self, request: DecisionCommandRequest) -> DecisionCommandOutcome:
        try:
            return await self._finish_transaction(request)
        except CommitOutcomeUnknown:
            raise
        except asyncio.CancelledError as exc:
            if COMMIT_OUTCOME_UNKNOWN not in getattr(exc, "__notes__", ()):
                try:
                    await self._failure(request, DECISION_REVIEW_CANCELLED, "DECISION_CANCELLED")
                except (PersistenceError, asyncio.CancelledError):
                    exc.add_note("DECISION_CANCELLATION_RETENTION_UNCERTAIN")
            raise
        except PersistenceError as exc:
            # Missing/uncertain preparation and storage integrity failures are not
            # evidence that a command still in progress definitively failed.
            if exc.code in {
                "DECISION_STALE_STATE",
                DECISION_SOURCE_DRIFT,
                DECISION_SOURCE_REJECTED,
                DECISION_EXECUTION_MISMATCH,
                "OPERATOR_DENIED",
                "OPERATOR_AUTHORIZATION_MISMATCH",
                "OPERATOR_AUTHORIZATION_UNAVAILABLE",
            }:
                try:
                    await self._failure(
                        request,
                        DECISION_REVIEW_FAILED,
                        exc.code
                        if isinstance(exc, PersistenceError)
                        else "DECISION_PREPARATION_FAILURE",
                    )
                except (PersistenceError, asyncio.CancelledError):
                    exc.add_note("DECISION_FAILURE_RETENTION_UNCERTAIN")
            raise

    async def _finish_transaction(self, request: DecisionCommandRequest) -> DecisionCommandOutcome:
        before = request.before
        async with write_transaction(self._engine) as connection:
            current = await _current(connection, before.run_id, before.incident_id, lock=True)
            reservation = await self._load_reserved_request(connection, request)
            known = await self._outcome(connection, request.command_id)
            if known is not None:
                return known
            row = (
                (
                    await connection.execute(
                        select(decision_preparations).where(
                            decision_preparations.c.command_id == request.command_id
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise PersistenceError(
                    "DECISION_PREPARATION_UNAVAILABLE",
                    "The saved decision request has no completed preparation.",
                )
            prepared = _document(row, DecisionCommandPreparation)
            if prepared.command_id != request.command_id or prepared.request_hash != _digest(
                _wire(request)
            ):
                raise PersistenceError(
                    "DECISION_STORAGE_MISMATCH", "preparation belongs to another exact command"
                )
            if prepared.delta is not None:
                delta = prepared.delta
                if (delta.delta_id, delta.before, delta.cause, delta.created_at) != (
                    request.delta_id,
                    before,
                    request.reason,
                    reservation["created_at"],
                ):
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH", "prepared delta differs from original intent"
                    )
            if prepared.delta is None:
                if prepared.acceptance is None or prepared.acceptance.outcome in {
                    ACCEPTED_RECOMMENDATION,
                    HUMAN_HANDOFF,
                }:
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH",
                        "final acceptance requires its produced delta",
                    )
                if prepared.acceptance.outcome in {ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED}:
                    return await self._append_outcome(
                        connection,
                        request,
                        prepared.acceptance.outcome,
                        None,
                        "DECISION_ACCEPTANCE_FAILED"
                        if prepared.acceptance.outcome == ACCEPTANCE_FAILED
                        else "DECISION_CANCELLED",
                    )
                return await self._append_outcome(connection, request, DECISION_NOT_FINISHED, None)
            if _binding(current) != before:
                raise PersistenceError(
                    "DECISION_STALE_STATE", "The latest incident state changed while preparing the decision."
                )
            if isinstance(request.intent, OperatorIntent):
                if prepared.authorization is None:
                    raise PersistenceError(
                        "OPERATOR_AUTHORIZATION_UNAVAILABLE",
                        "The original saved permission check is required.",
                    )
                self._authorization(request, prepared.authorization)
                change = prepared.delta.change
                if change.operation != "record_operator_decision" or (
                    change.audit.audit_id,
                    change.audit.actor_id,
                    change.audit.authorization_id,
                    change.audit.authorization_source,
                    change.audit.authorization_policy_version,
                    change.audit.decision,
                ) != (
                    request.command_id,
                    prepared.authorization.actor_id,
                    prepared.authorization.authorization_id,
                    prepared.authorization.source_id,
                    prepared.authorization.policy_version,
                    request.intent.decision,
                ):
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH",
                        "The operator record differs from the saved permission and request.",
                    )
                revision = request.intent.proposed_revision
                expected_revision = (
                    None
                    if revision is None
                    else ProposedOutputReference(
                        schema_id=revision.schema_id,
                        artifact_hash=_digest(write_stable_json(revision.model_dump(mode="json"))),
                    )
                )
                if change.audit.proposed_revision != expected_revision:
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH",
                        "operator revision differs from original intent",
                    )
            else:
                if prepared.assessment is None or prepared.acceptance is None:
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH", "The original saved output check is required."
                    )
                loaded = await load_decision_sources(self._sources, connection, request)
                if loaded.material(request).decode() != prepared.source_material:
                    raise PersistenceError(
                        DECISION_SOURCE_DRIFT,
                        "The original claim or permission changed before the decision was saved.",
                    )
                if (
                    prepared.acceptance.outcome != prepared.assessment.outcome
                    or write_stable_json(prepared.acceptance.observation.model_dump(mode="json"))
                    != write_stable_json(prepared.assessment.observation.model_dump(mode="json"))
                    or prepared.assessment.assessment_id != request.command_id
                    or prepared.assessment.observation.candidate != request.intent.candidate
                    or prepared.assessment.observation.context != request.intent.context
                ):
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH",
                        "original acceptance differs from requested candidate/context",
                    )
                change = prepared.delta.change
                if (
                    change.operation != "finalize_incident"
                    or change.decision.assessment.artifact_hash
                    != _digest(decision_assessment_json_bytes(prepared.assessment))
                ):
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH",
                        "final decision differs from original acceptance",
                    )
                if (
                    change.decision.decision_id,
                    change.decision.outcome,
                    change.decision.reason,
                    prepared.delta.actor.actor_id,
                ) != (
                    request.command_id,
                    prepared.assessment.outcome,
                    request.reason,
                    self._service_id,
                ):
                    raise PersistenceError(
                        "DECISION_STORAGE_MISMATCH",
                        "The final decision differs from the checked output.",
                    )
            state = apply_incident_decision_change(current, prepared.delta)
            await self._publish(connection, request, prepared.delta, state)
            outcome = await self._append_outcome(connection, request, DECISION_COMMITTED, state)
            audit = (
                prepared.delta.change.audit
                if prepared.delta.change.operation == "record_operator_decision"
                else None
            )
            event = DecisionEventToSend(
                schema_id=DECISION_EVENT,
                event_id=request.event_id,
                command_id=request.command_id,
                state=bind_incident_decision_state(state),
                decision_id=state.final_decision.decision_id,
                operator_audit=audit,
                delivery_status="waiting_for_delivery",
            )
            raw = _wire(event)
            await connection.execute(
                insert(decision_outbox).values(
                    event_id=event.event_id,
                    command_id=request.command_id,
                    run_id=state.run_id,
                    incident_id=state.incident_id,
                    state_version=state.state_version,
                    document=raw,
                    storage_sha256=hash_bytes(raw),
                )
            )
            # Last publication guard after all awaited DB preparation. An installed
            # operator permission checker must check and lock authorization on this same
            # transaction; no detached string/hash is an authorization capability.
            if isinstance(request.intent, OperatorIntent):
                assert self._operators is not None and prepared.authorization is not None
                await connection.run_sync(self._verify_operator_on, request, prepared.authorization)
            else:
                await connection.run_sync(self._verify_execution_on, request)
                if loaded.material(request).decode() != prepared.source_material:
                    raise PersistenceError(
                        DECISION_SOURCE_DRIFT, "source authority changed before publication"
                    )
                # Material callbacks must not change installed execution/profile
                # the installed values after the first check, while rollback is possible.
                await connection.run_sync(self._verify_execution_on, request)
        return outcome

    async def _publish(
        self,
        connection: AsyncConnection,
        request: DecisionCommandRequest,
        delta: IncidentDecisionChange,
        state: IncidentDecisionState,
    ) -> None:
        raw_delta, raw_state = decision_record_json_bytes(delta), decision_record_json_bytes(state)
        await connection.execute(
            insert(state_deltas).values(
                run_id=state.run_id,
                incident_id=state.incident_id,
                delta_id=delta.delta_id,
                from_state_version=delta.from_state_version,
                to_state_version=delta.to_state_version,
                document=raw_delta,
                storage_sha256=hash_bytes(raw_delta),
            )
        )
        await connection.execute(
            insert(state_versions).values(
                run_id=state.run_id,
                incident_id=state.incident_id,
                state_version=state.state_version,
                producing_delta_id=delta.delta_id,
                state_hash=decision_hash(state).value,
                document=raw_state,
                storage_sha256=hash_bytes(raw_state),
            )
        )
        updated = await connection.execute(
            update(incident_heads)
            .where(
                incident_scope(incident_heads, state.run_id, state.incident_id),
                incident_heads.c.state_version == delta.from_state_version,
            )
            .values(state_version=state.state_version)
        )
        if updated.rowcount != 1:
            raise PersistenceError(
                "DECISION_STALE_STATE", "Saving the decision should update one incident state."
            )
        await connection.execute(
            insert(commit_receipts).values(
                receipt_id=request.command_id,
                run_id=state.run_id,
                incident_id=state.incident_id,
                to_state_version=state.state_version,
                delta_id=delta.delta_id,
            )
        )

    async def _failure(
        self, request: DecisionCommandRequest, disposition: str, failure_code: str
    ) -> None:
        async with write_transaction(self._engine) as connection:
            await _current(connection, request.before.run_id, request.before.incident_id, lock=True)
            await self._load_reserved_request(connection, request)
            if await self._outcome(connection, request.command_id) is None:
                await self._append_outcome(connection, request, disposition, None, failure_code)

    async def _append_outcome(
        self,
        connection: AsyncConnection,
        request: DecisionCommandRequest,
        disposition: str,
        state: IncidentDecisionState | None,
        failure_code: str | None = None,
    ) -> DecisionCommandOutcome:
        result = DecisionCommandOutcome.model_validate(
            {
                "schema_id": DECISION_RESULT,
                "command_id": request.command_id,
                "request_hash": _digest(_wire(request)),
                "disposition": disposition,
                "state": state,
                "failure_code": failure_code,
            }
        )
        raw = _wire(result)
        await connection.execute(
            insert(decision_outcomes).values(
                command_id=request.command_id,
                disposition=disposition,
                receipt_id=request.command_id if state is not None else None,
                document=raw,
                storage_sha256=hash_bytes(raw),
            )
        )
        return result

    async def _outcome(
        self, connection: AsyncConnection, command_id: str
    ) -> DecisionCommandOutcome | None:
        row = (
            (
                await connection.execute(
                    select(decision_outcomes).where(decision_outcomes.c.command_id == command_id)
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        result = _document(row, DecisionCommandOutcome)
        if result.command_id != command_id or result.disposition != row["disposition"]:
            raise PersistenceError(
                "DECISION_STORAGE_MISMATCH", "outcome index differs from original command"
            )
        saved_request = (
            (
                await connection.execute(
                    select(decision_commands).where(decision_commands.c.command_id == command_id)
                )
            )
            .mappings()
            .one()
        )
        request = _document(saved_request, DecisionCommandRequest)
        await self._load_reserved_request(connection, request)
        if request.command_id != command_id or result.request_hash != _digest(_wire(request)):
            raise PersistenceError(
                "DECISION_STORAGE_MISMATCH", "outcome differs from original request"
            )
        if result.state is not None:
            receipt = (
                (
                    await connection.execute(
                        select(commit_receipts).where(commit_receipts.c.receipt_id == command_id)
                    )
                )
                .mappings()
                .one()
            )
            delta_row = (
                (
                    await connection.execute(
                        select(state_deltas).where(
                            incident_scope(state_deltas, result.state.run_id, result.state.incident_id),
                            state_deltas.c.delta_id == receipt["delta_id"],
                        )
                    )
                )
                .mappings()
                .one()
            )
            delta = load_incident_decision_change(
                checked_bytes(
                    cast(bytes, delta_row["document"]), cast(str, delta_row["storage_sha256"])
                )
            )
            if delta.delta_id != request.delta_id or delta.before != request.before:
                raise PersistenceError(
                    "DECISION_STORAGE_MISMATCH", "committed delta differs from original command"
                )
            if (
                receipt["run_id"],
                receipt["incident_id"],
                receipt["to_state_version"],
                receipt["delta_id"],
            ) != (
                delta.run_id,
                delta.incident_id,
                delta.to_state_version,
                delta.delta_id,
            ) or (
                delta_row["run_id"],
                delta_row["incident_id"],
                delta_row["from_state_version"],
                delta_row["to_state_version"],
            ) != (
                delta.run_id,
                delta.incident_id,
                delta.from_state_version,
                delta.to_state_version,
            ):
                raise PersistenceError(
                    "DECISION_STORAGE_MISMATCH",
                    "The state change index differs from the saved change.",
                )
            prior_row = (
                (
                    await connection.execute(
                        select(state_versions).where(
                            incident_scope(state_versions, delta.run_id, delta.incident_id),
                            state_versions.c.state_version == delta.from_state_version,
                        )
                    )
                )
                .mappings()
                .one()
            )
            state_row = (
                (
                    await connection.execute(
                        select(state_versions).where(
                            incident_scope(state_versions, delta.run_id, delta.incident_id),
                            state_versions.c.state_version == delta.to_state_version,
                        )
                    )
                )
                .mappings()
                .one()
            )
            if (
                apply_incident_decision_change(_lifecycle(prior_row), delta) != result.state
                or _lifecycle(state_row) != result.state
            ):
                raise PersistenceError(
                    "DECISION_STORAGE_MISMATCH", "The saved outcome differs from the recorded state change."
                )
        return result
