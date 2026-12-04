"""Save state changes and read incident history from PostgreSQL."""

from collections.abc import Awaitable, Callable
from typing import Literal, cast
from uuid import uuid4

from sqlalchemy import and_, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import RowMapping, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.errors import (
    INPUT_IDENTITY_MISMATCH,
    RUN_ID_MISMATCH,
    ContractViolation,
)
from incident_platform.contracts.procedure_check_codes import SOURCE_POLICY_UNAVAILABLE
from incident_platform.contracts.source_state_changes import (
    SAVE_DIGITAL_TWIN_CONTEXT,
    SAVE_SOP_APPLICABILITY,
    SAVE_SOP_MISSING,
)
from incident_platform.digital_twin.map_hash import dt_map_hash_bytes
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.ingestion.service import (
    REGISTRATION_ACCEPTED,
    REGISTRATION_DUPLICATE,
    AcceptedEvidence,
    EvidenceRegistration,
)
from incident_platform.persistence.artifacts import inspect_artifact, saved_record_kind
from incident_platform.persistence.associations import (
    AcceptedAuditArtifact,
    AuditArtifact,
    DatabaseSopSources,
    DtVerificationDependencies,
    SopResolverIdentity,
    apply_dt_transition,
    artifact_identity,
    association_from_row,
    association_row,
    registered_source,
    save_association,
    sop_sources,
)
from incident_platform.persistence.errors import (
    INCIDENT_NOT_REGISTERED,
    INITIAL_STATE_REQUIRED,
    PRACTICE_REPORT_CONFLICT,
    PRACTICE_REPORT_ORDER,
    SOURCE_READ_RECORD_MISMATCH,
    STORAGE_INTEGRITY_MISMATCH,
    PersistenceError,
    PracticeReportError,
)
from incident_platform.persistence.evidence import evidence_from_row, register_evidence
from incident_platform.persistence.history import PostgresHistoryView
from incident_platform.persistence.observation_records import observation_from_row
from incident_platform.persistence.observed_contexts import observed_context_service
from incident_platform.persistence.records import (
    SavedArtifact,
    StateCommitReceipt,
    checked_bytes,
    checked_id,
    document_bytes,
    source_document,
)
from incident_platform.persistence.schema import (
    commit_receipts,
    incident_heads,
    operator_decision_refs,
    saved_artifacts,
    saved_incident_states,
    source_observations,
    source_versions,
    state_deltas,
    state_evidence_refs,
    state_source_refs,
    state_versions,
    stored_evidence,
)
from incident_platform.persistence.state_rows import (
    build_state_rows,
    delta_from_row,
    incident_scope,
    lock_incident_head,
    read_state_row,
    state_from_row,
)
from incident_platform.persistence.tool_commands import (
    SavedToolResult,
    apply_tool_state_change,
    read_saved_tool_call,
    read_saved_tool_result,
    tool_change_cause,
)
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.definition_hash import sop_definition_json_bytes
from incident_platform.sop.definition_model import SopDefinition
from incident_platform.sop.evaluation import parse_sop_evaluation, sop_evaluation_json_bytes
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.state_updates import apply_sop_missing_information_delta
from incident_platform.state.binding import StateBinding, bind_incident_state, parse_state_binding
from incident_platform.state.change_error_codes import (
    DUPLICATE_DELTA_ID,
    SAVED_STATE_CHECKPOINT_MISMATCH,
    STALE_DELTA,
)
from incident_platform.state.delta import (
    DeltaActor,
    ResolveConflict,
    ResolveMissingInformation,
    StateDelta,
    parse_state_delta,
)
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.model import EvidenceReference, IncidentState, OperatorResolutionBasis
from incident_platform.state.rebuild import (
    CommittedSavedState,
    StateRebuilder,
)
from incident_platform.state.saved_state import (
    DeltaStateCheckpoint,
    InitialStateCheckpoint,
    SavedIncidentState,
    load_saved_state_json,
    parse_saved_state,
)
from incident_platform.state.saved_state_hash import hash_saved_state
from incident_platform.state.transition import (
    StateVersionConflictError,
    apply_state_delta,
    evidence_registration_delta,
)


def _check_commit_input(
    expected: StateBinding, delta: StateDelta, receipt_id: str
) -> tuple[StateBinding, StateDelta, str]:
    before = parse_state_binding(expected)
    checked = parse_state_delta(source_document(delta))
    receipt_id = checked_id(receipt_id)
    if (before.run_id, before.incident_id, before.state_version) != (
        checked.run_id,
        checked.incident_id,
        checked.from_state_version,
    ):
        raise PersistenceError(
            INPUT_IDENTITY_MISMATCH, "command basis differs from Delta scope/version"
        )
    return before, checked, receipt_id


async def _insert_version(
    connection: AsyncConnection, state: IncidentState, delta_id: str | None
) -> None:
    version, evidence, sources = build_state_rows(state, delta_id)
    await connection.execute(insert(state_versions).values(**version))
    if evidence:
        await connection.execute(insert(state_evidence_refs), evidence)
    if sources:
        await connection.execute(insert(state_source_refs), sources)


class PostgresStore:
    """Use the installed engine and open a separate transaction for each command."""

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        sop_resolver: SopResolverIdentity | None = None,
        dt_verification: DtVerificationDependencies | None = None,
    ) -> None:
        if engine.dialect.name != "postgresql" or engine.dialect.driver != "asyncpg":
            raise ValueError("PostgresStore requires PostgreSQL with asyncpg")
        self.engine = engine
        self._sop_resolver = sop_resolver
        self._dt_verification = dt_verification

    @classmethod
    def from_url(cls, database_url: str) -> "PostgresStore":
        try:
            url = make_url(database_url)
        except (ArgumentError, ValueError):
            raise ValueError("database URL must select PostgreSQL with asyncpg") from None
        if url.drivername != "postgresql+asyncpg":
            raise ValueError("database URL must select PostgreSQL with asyncpg")
        return cls(create_async_engine(url, hide_parameters=True))

    async def close(self) -> None:
        await self.engine.dispose()

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        async with write_transaction(self.engine) as connection:
            return await register_evidence(connection, accepted, identity)

    async def register_practice_report(
        self, start: SavedIncidentState, accepted: AcceptedEvidence, identity: str, actor: DeltaActor,
        *, save_report_context: Callable[[AsyncConnection, AcceptedEvidence], Awaitable[None]] | None = None,
    ) -> EvidenceRegistration:
        """Save the exercise, report and state change together."""
        delivery, record = accepted.delivery, accepted.record
        parsed, raw = self._read_saved_state(start)
        binding = parsed.state_binding
        if binding.run_id != delivery.run_id or binding.state_version != 0:
            raise ValueError("The state must be the first one for this exercise.")
        reference = EvidenceReference(run_id=delivery.run_id, evidence_id=record.evidence_id)
        async with write_transaction(self.engine) as connection:
            await self._lock_incident_registration(connection, binding)
            state = await self._current_state_on(connection, binding.run_id, binding.incident_id)
            if state is None:
                if delivery.sequence != 1:
                    raise PracticeReportError(PRACTICE_REPORT_ORDER, "Send the first report before later reports.")
                await self._register_incident_on(connection, parsed, raw)
                state = parsed.state
            if state.routing_metadata.rule_set != parsed.state.routing_metadata.rule_set:
                raise PracticeReportError(PRACTICE_REPORT_CONFLICT, "This incident belongs to another workflow.")
            saved_count = len(state.evidence_refs)
            if delivery.sequence <= saved_count:
                saved = await self._evidence_on(connection, reference.run_id, reference.evidence_id)
                if reference not in state.evidence_refs or saved != accepted:
                    raise PracticeReportError(PRACTICE_REPORT_CONFLICT, "The saved report has different details.")
                return EvidenceRegistration(REGISTRATION_DUPLICATE, accepted)
            if delivery.sequence != saved_count + 1:
                raise PracticeReportError(PRACTICE_REPORT_ORDER, "Send the reports in order.")
            if saved_count:
                previous = await self._last_practice_report(connection, state)
                if previous.delivery.scenario_id != delivery.scenario_id or record.received_at < previous.record.received_at:
                    raise PracticeReportError(PRACTICE_REPORT_ORDER, "Keep the exercise and report times in order.")
            registered = await register_evidence(connection, accepted, identity)
            if registered.status != REGISTRATION_ACCEPTED:
                raise PracticeReportError(PRACTICE_REPORT_CONFLICT, "This report ID is already in use.")
            delta = evidence_registration_delta(
                state, actor, reference, delta_id=f"change_{uuid4().hex}", created_at=record.received_at,
            )

            async def transition(
                _connection: AsyncConnection, current: IncidentState,
            ) -> tuple[IncidentState, AuditArtifact | None]:
                return apply_state_delta(current, delta), None

            await self._commit_on(
                connection, bind_incident_state(state), delta, f"commit_{uuid4().hex}", transition, lambda row: row is None,
            )
            if save_report_context is not None:
                await save_report_context(connection, accepted)
            return registered

    async def _last_practice_report(self, connection: AsyncConnection, state: IncidentState) -> AcceptedEvidence:
        # The state lists references by ID. The last change identifies the last report received.
        row = (await connection.execute(
            select(state_deltas).where(
                incident_scope(state_deltas, state.run_id, state.incident_id),
                state_deltas.c.to_state_version == state.state_version,
            )
        )).mappings().one_or_none()
        references = delta_from_row(row).references.evidence_refs if row is not None else ()
        if len(references) == 1 and references[0] in state.evidence_refs:
            previous = await self._evidence_on(connection, state.run_id, references[0].evidence_id)
            if previous is not None and previous.delivery.sequence == len(state.evidence_refs):
                return previous
        raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The previous exercise report is missing.")

    async def evidence(self, run_id: str, evidence_id: str) -> AcceptedEvidence | None:
        async with read_transaction(self.engine) as connection:
            return await self._evidence_on(connection, run_id, evidence_id)

    @staticmethod
    async def _evidence_on(
        connection: AsyncConnection, run_id: str, evidence_id: str,
    ) -> AcceptedEvidence | None:
        row = (
            (
                await connection.execute(
                    select(stored_evidence).where(
                        stored_evidence.c.run_id == checked_id(run_id),
                        stored_evidence.c.evidence_id == checked_id(evidence_id),
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        return evidence_from_row(row) if row is not None else None

    async def evidence_many(
        self, run_id: str, evidence_ids: tuple[str, ...],
    ) -> tuple[AcceptedEvidence | None, ...]:
        """Read one run's immutable evidence in one query; keep the input order and mark missing records."""
        run = checked_id(run_id)
        wanted = tuple(checked_id(evidence_id) for evidence_id in evidence_ids)
        if not wanted:
            return ()
        async with read_transaction(self.engine) as connection:
            rows = (await connection.execute(select(stored_evidence).where(
                stored_evidence.c.run_id == run,
                stored_evidence.c.evidence_id.in_(tuple(dict.fromkeys(wanted))),
            ))).mappings().all()
            results = {}
            for row in rows:
                key = row["evidence_id"]
                if key in results or key not in wanted or row["run_id"] != run:
                    raise ValueError("batched saved evidence row identity mismatch")
                results[key] = evidence_from_row(row)
            return tuple(results.get(key) for key in wanted)

    async def register_incident(self, saved_state: SavedIncidentState | bytes) -> StateBinding:
        parsed, raw = self._read_saved_state(saved_state)
        if parsed.state.state_version != 0:
            raise PersistenceError(
                INITIAL_STATE_REQUIRED, "incident registration requires version zero"
            )
        async with write_transaction(self.engine) as connection:
            await self._lock_incident_registration(connection, parsed.state_binding)
            await self._register_incident_on(connection, parsed, raw)
        return parsed.state_binding

    @staticmethod
    async def _lock_incident_registration(connection: AsyncConnection, binding: StateBinding) -> None:
        # Serialize first registration and report order even across separate API processes.
        await connection.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:identity, 0))"),
            {"identity": f"{binding.run_id}:{binding.incident_id}"},
        )

    async def _register_incident_on(
        self, connection: AsyncConnection, parsed: SavedIncidentState, raw: bytes,
    ) -> None:
        binding = parsed.state_binding
        known = (
            (
                await connection.execute(
                    select(state_versions).where(
                        incident_scope(state_versions, binding.run_id, binding.incident_id),
                        state_versions.c.state_version == 0,
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if known is None:
            await _insert_version(connection, parsed.state, None)
            await connection.execute(
                insert(incident_heads).values(
                    run_id=binding.run_id,
                    incident_id=binding.incident_id,
                    state_version=0,
                )
            )
        elif incident_state_json_bytes(state_from_row(known)) != incident_state_json_bytes(
            parsed.state
        ):
            raise PersistenceError(
                "INITIAL_STATE_CONFLICT", "incident has another committed initial State"
            )
        await self._save_state(connection, parsed, raw)

    async def commit_delta(
        self, expected: StateBinding, delta: StateDelta, *, receipt_id: str
    ) -> StateCommitReceipt:
        async def transition(
            connection: AsyncConnection, state: IncidentState
        ) -> tuple[IncidentState, AuditArtifact | None]:
            return apply_state_delta(state, checked), None

        checked = parse_state_delta(source_document(delta))
        return await self._commit(
            expected, checked, receipt_id, transition, lambda row: row is None
        )

    async def read_saved_tool_result(self, receipt_id: str) -> SavedToolResult:
        """Read the saved history through the store."""
        return await read_saved_tool_result(self, receipt_id)

    async def read_tool_audit_id(self, artifact: AuditArtifact) -> str:
        """Find the saved source receipt that matches the original artifact."""
        raw, _reference, basis = artifact_identity(artifact)
        native = artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
        async with read_transaction(self.engine) as connection:
            row = (await connection.execute(select(source_observations).where(
                incident_scope(source_observations, basis.run_id, basis.incident_id),
                source_observations.c.schema_id == artifact.schema_id,
                source_observations.c.native_id == native,
            ))).mappings().one_or_none()
            if row is None:
                raise PersistenceError(SOURCE_READ_RECORD_MISMATCH, "The saved source receipt is missing.")
            saved_receipt = observation_from_row(row)
            if artifact_identity(saved_receipt.artifact)[0] != raw or saved_receipt.basis != basis:
                raise PersistenceError(SOURCE_READ_RECORD_MISMATCH, "The saved source receipt differs from the requested artifact or state.")
            return saved_receipt.receipt_id

    async def save_source_tool_change(
        self, expected: StateBinding, delta: StateDelta, *,
        observation_receipt_id: str, receipt_id: str,
        operation: Literal["sop_missing", "sop_applicability", "dt_context"],
    ) -> StateCommitReceipt:
        """Save one source update and the number of source calls it used."""
        selected = checked_id(observation_receipt_id)
        checked = parse_state_delta(source_document(delta))
        before = parse_state_binding(source_document(expected))
        if operation not in (SAVE_SOP_MISSING, SAVE_SOP_APPLICABILITY, SAVE_DIGITAL_TWIN_CONTEXT):
            raise ValueError("This source tool operation is not supported.")
        if checked.cause != tool_change_cause(selected, operation):
            raise ValueError("The state change must cite the original tool command and source receipt.")
        # This immutable receipt read fixes the expected original production for
        # both new commands and idempotent retries. A new command looks it up again
        # under the lock on the latest state before any mutation.
        async with read_transaction(self.engine) as connection:
            original = await read_saved_tool_call(connection, selected)
        original_bytes, _reference, original_basis = artifact_identity(original.artifact)
        if original_basis != before:
            raise PersistenceError(SOURCE_READ_RECORD_MISMATCH, "production differs from command basis")
        identity = self._sop_identity() if isinstance(original.artifact, SopEvaluation) else None
        dependencies = self._dt_verification

        async def transition(
            connection: AsyncConnection, state: IncidentState,
        ) -> tuple[IncidentState, AuditArtifact | None]:
            saved_receipt = await read_saved_tool_call(connection, selected)
            if artifact_identity(saved_receipt.artifact)[0] != original_bytes or saved_receipt.basis != before:
                raise PersistenceError(SOURCE_READ_RECORD_MISMATCH, "production changed before commit")
            artifact = saved_receipt.artifact
            reader = None
            if isinstance(artifact, SopEvaluation):
                assert identity is not None
                reader = await sop_sources(connection, state, artifact.input, identity)
            after = await connection.run_sync(lambda sync: apply_tool_state_change(
                state, checked, artifact, operation, reader=reader,
                context_service=(None if dependencies is None else
                                 observed_context_service(sync, state, dependencies)),
            ))
            return after, artifact

        def matches(row: RowMapping | None) -> bool:
            return row is not None and artifact_identity(association_from_row(row))[0] == original_bytes

        return await self._commit(before, checked, receipt_id, transition, matches)

    async def commit_sop_missing_delta(
        self,
        expected: StateBinding,
        delta: StateDelta,
        evaluation: SopEvaluation,
        *,
        receipt_id: str,
    ) -> StateCommitReceipt:
        delta = parse_state_delta(source_document(delta))
        candidate = parse_sop_evaluation(evaluation)
        identity = self._sop_identity()
        expected_bytes = sop_evaluation_json_bytes(candidate)

        async def transition(
            connection: AsyncConnection, state: IncidentState
        ) -> tuple[IncidentState, AuditArtifact | None]:
            reader = await sop_sources(connection, state, candidate.input, identity)
            accepted = apply_sop_missing_information_delta(
                state, delta, candidate, source_reader=reader
            )
            return accepted.state, accepted.evaluation

        def matches(row: RowMapping | None) -> bool:
            return (
                row is not None
                and isinstance(association_from_row(row), SopEvaluation)
                and artifact_identity(association_from_row(row))[0] == expected_bytes
            )

        return await self._commit(expected, delta, receipt_id, transition, matches)

    async def commit_dt_context_delta(
        self,
        expected: StateBinding,
        delta: StateDelta,
        context_ref: DtContextArtifactRef,
        *,
        receipt_id: str,
    ) -> StateCommitReceipt:
        delta = parse_state_delta(source_document(delta))
        reference = DtContextArtifactRef.model_validate(source_document(context_ref))
        dependencies = self._dt_verification
        if dependencies is None:
            raise PersistenceError(
                SOURCE_POLICY_UNAVAILABLE,
                "Install the services that check Digital Twin results.",
            )

        async def transition(
            connection: AsyncConnection, state: IncidentState
        ) -> tuple[IncidentState, AuditArtifact | None]:
            accepted = await apply_dt_transition(connection, state, delta, reference, dependencies)
            return accepted.state, accepted.context

        def matches(row: RowMapping | None) -> bool:
            return row is not None and artifact_identity(association_from_row(row))[1] == reference

        return await self._commit(expected, delta, receipt_id, transition, matches)

    def _sop_identity(self) -> SopResolverIdentity:
        if self._sop_resolver is None:
            raise PersistenceError(
                SOURCE_POLICY_UNAVAILABLE, "application SOP resolver identity is not installed"
            )
        return self._sop_resolver

    async def sop_source_reader(self, input: EvaluationInput) -> DatabaseSopSources:
        """Detached exact DB sources/history for recomputation at the input State."""
        checked = EvaluationInput.model_validate(source_document(input))
        identity = self._sop_identity()
        async with read_transaction(self.engine) as connection:
            current = state_from_row(await read_state_row(connection, checked.state))
            return await sop_sources(connection, current, checked, identity)

    async def accepted_artifact(self, receipt_id: str) -> AcceptedAuditArtifact | None:
        async with read_transaction(self.engine) as connection:
            receipt = await self._receipt(connection, checked_id(receipt_id))
            if receipt is None:
                return None
            row = await association_row(connection, receipt)
            if row is None:
                return None
            artifact = association_from_row(row)
            _raw, reference, binding = artifact_identity(artifact)
            if binding != receipt.before:
                raise PersistenceError(
                    STORAGE_INTEGRITY_MISMATCH, "audit binding differs from committed receipt"
                )
            return AcceptedAuditArtifact(receipt, artifact, reference)

    async def _commit(
        self,
        expected: StateBinding,
        delta: StateDelta,
        receipt_id: str,
        transition: Callable[
            [AsyncConnection, IncidentState], Awaitable[tuple[IncidentState, AuditArtifact | None]]
        ],
        audit_matches: Callable[[RowMapping | None], bool],
    ) -> StateCommitReceipt:
        # Report bad input before opening a new transaction. Commands that share
        # a transaction also enter through _commit_on and must pass the same checks.
        before, checked, receipt_id = _check_commit_input(expected, delta, receipt_id)
        async with write_transaction(self.engine) as connection:
            return await self._commit_on(connection, before, checked, receipt_id, transition, audit_matches)

    async def _commit_on(
        self, connection: AsyncConnection, expected: StateBinding, delta: StateDelta,
        receipt_id: str,
        transition: Callable[[AsyncConnection, IncidentState], Awaitable[tuple[IncidentState, AuditArtifact | None]]],
        audit_matches: Callable[[RowMapping | None], bool],
    ) -> StateCommitReceipt:
        """Save the state change as part of the caller's open transaction."""
        if connection.engine is not self.engine or not connection.in_transaction():
            raise ValueError("State command requires its installed active transaction")
        before, checked, receipt_id = _check_commit_input(expected, delta, receipt_id)
        raw = document_bytes(checked)
        head = await lock_incident_head(connection, before)
        if head is None:
            raise PersistenceError(INCIDENT_NOT_REGISTERED, "incident is not registered")
        known = await self._receipt(connection, receipt_id)
        if known is not None:
            if known.before == before and document_bytes(known.delta) == raw:
                row = await association_row(connection, known)
                if row is not None:
                    artifact = association_from_row(row)
                    if artifact_identity(artifact)[2] != known.before:
                        raise PersistenceError(
                            STORAGE_INTEGRITY_MISMATCH,
                            "accepted audit binding differs from receipt",
                        )
                if audit_matches(row):
                    return known
                raise PersistenceError(
                    "RECEIPT_MODE_CONFLICT",
                    "receipt has another command mode or audit artifact",
                )
            raise PersistenceError("RECEIPT_ID_CONFLICT", "receipt belongs to another command")
        known_delta = (
            await connection.execute(
                select(state_deltas.c.delta_id).where(
                    incident_scope(state_deltas, before.run_id, before.incident_id),
                    state_deltas.c.delta_id == checked.delta_id,
                )
            )
        ).scalar_one_or_none()
        if known_delta is not None:
            raise PersistenceError(
                DUPLICATE_DELTA_ID,
                "Delta identity was already committed with another receipt",
            )
        current_version = cast(int, head["state_version"])
        if before.state_version != current_version:
            raise StateVersionConflictError(
                ContractViolation(
                    STALE_DELTA,
                    ("from_state_version",),
                    "re-evaluate against the current committed State",
                ),
                current_state_version=current_version,
            )
        current = state_from_row(await read_state_row(connection, before))
        after, audit = await transition(connection, current)
        await connection.execute(
            insert(state_deltas).values(
                run_id=checked.run_id,
                incident_id=checked.incident_id,
                delta_id=checked.delta_id,
                from_state_version=checked.from_state_version,
                to_state_version=checked.to_state_version,
                document=raw,
                storage_sha256=hash_bytes(raw),
            )
        )
        await _insert_version(connection, after, checked.delta_id)
        await connection.execute(
            update(incident_heads)
            .where(
                incident_scope(incident_heads, before.run_id, before.incident_id),
            )
            .values(state_version=after.state_version)
        )
        await connection.execute(
            insert(commit_receipts).values(
                receipt_id=receipt_id,
                run_id=checked.run_id,
                incident_id=checked.incident_id,
                to_state_version=checked.to_state_version,
                delta_id=checked.delta_id,
            )
        )
        decisions = {
            change.resolution_basis.decision_id
            for change in checked.changes
            if isinstance(change, (ResolveConflict, ResolveMissingInformation))
            and isinstance(change.resolution_basis, OperatorResolutionBasis)
        }
        if decisions:
            await connection.execute(
                insert(operator_decision_refs),
                [
                    {
                        "run_id": checked.run_id,
                        "incident_id": checked.incident_id,
                        "to_state_version": checked.to_state_version,
                        "decision_id": decision,
                        "actor_id": checked.actor.actor_id,
                    }
                    for decision in sorted(decisions)
                ],
            )
        result = StateCommitReceipt(receipt_id, before, bind_incident_state(after), checked)
        if audit is not None:
            await save_association(connection, result, audit)
        return result

    async def current_state(self, run_id: str, incident_id: str) -> IncidentState | None:
        async with read_transaction(self.engine) as connection:
            return await self._current_state_on(connection, run_id, incident_id)

    @staticmethod
    async def _current_state_on(
        connection: AsyncConnection, run_id: str, incident_id: str,
    ) -> IncidentState | None:
        row = (
            (
                await connection.execute(
                    select(state_versions)
                    .join(
                        incident_heads,
                        and_(
                            state_versions.c.run_id == incident_heads.c.run_id,
                            state_versions.c.incident_id == incident_heads.c.incident_id,
                            state_versions.c.state_version == incident_heads.c.state_version,
                        ),
                    )
                    .where(incident_scope(incident_heads, checked_id(run_id), checked_id(incident_id)))
                )
            )
            .mappings()
            .one_or_none()
        )
        return state_from_row(row) if row is not None else None

    async def repair_current_state(
        self,
        target: StateBinding,
        *,
        saved_state_id: str,
        expected_current_state: StateBinding | None,
    ) -> IncidentState:
        """Point to the last committed state if the current state link still matches."""
        target = parse_state_binding(target)
        observed = (
            parse_state_binding(expected_current_state)
            if expected_current_state is not None
            else None
        )
        if observed is not None and (observed.run_id, observed.incident_id) != (
            target.run_id, target.incident_id
        ):
            raise PersistenceError(INPUT_IDENTITY_MISMATCH, "saved state belongs to a different run or incident")
        history = await self.load_history(saved_state_id, target)
        rebuilt = StateRebuilder(history).rebuild(saved_state_id, target).state
        async with write_transaction(self.engine) as connection:
            # NO KEY UPDATE serializes repairs while allowing the first Delta's
            # FK KEY SHARE on version zero; FOR UPDATE would invert writer locks.
            # Normal writers serialize on the existing head immediately below.
            root = (await connection.execute(
                select(state_versions.c.state_version).where(
                    incident_scope(state_versions, target.run_id, target.incident_id),
                    state_versions.c.state_version == 0,
                ).with_for_update(key_share=True)
            )).one_or_none()
            if root is None:
                raise PersistenceError("STATE_NOT_FOUND", "committed initial State is unavailable")
            head = await lock_incident_head(connection, target)
            latest = (await connection.execute(
                select(state_versions).where(
                    incident_scope(state_versions, target.run_id, target.incident_id)
                ).order_by(state_versions.c.state_version.desc()).limit(1)
            )).mappings().one()
            if bind_incident_state(state_from_row(latest)) != target:
                raise PersistenceError("RECOVERY_TARGET_CONFLICT", "target is not the committed tip")
            current = None
            if head is not None:
                current_row = (await connection.execute(
                    select(state_versions).where(
                        incident_scope(state_versions, target.run_id, target.incident_id),
                        state_versions.c.state_version == head["state_version"],
                    )
                )).mappings().one()
                current = bind_incident_state(state_from_row(current_row))
            if current != observed and current != target:
                raise PersistenceError("CURRENT_STATE_CHANGED", "current state changed before repair")
            if current == target:
                return rebuilt
            if head is None:
                await connection.execute(insert(incident_heads).values(
                    run_id=target.run_id, incident_id=target.incident_id,
                    state_version=target.state_version,
                ))
            else:
                await connection.execute(update(incident_heads).where(
                    incident_scope(incident_heads, target.run_id, target.incident_id)
                ).values(state_version=target.state_version))
        return rebuilt

    async def state_at(self, binding: StateBinding) -> IncidentState:
        checked = parse_state_binding(binding)
        async with read_transaction(self.engine) as connection:
            return state_from_row(await read_state_row(connection, checked))

    async def receipt(self, receipt_id: str) -> StateCommitReceipt | None:
        async with read_transaction(self.engine) as connection:
            return await self._receipt(connection, checked_id(receipt_id))

    @staticmethod
    async def _receipt(connection: AsyncConnection, receipt_id: str) -> StateCommitReceipt | None:
        row = (
            (
                await connection.execute(
                    select(commit_receipts).where(commit_receipts.c.receipt_id == receipt_id)
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        delta_row = (
            (
                await connection.execute(
                    select(state_deltas).where(
                        incident_scope(
                            state_deltas, cast(str, row["run_id"]), cast(str, row["incident_id"])
                        ),
                        state_deltas.c.to_state_version == row["to_state_version"],
                    )
                )
            )
            .mappings()
            .one()
        )
        delta = delta_from_row(delta_row)
        versions = (
            (
                await connection.execute(
                    select(state_versions)
                    .where(
                        incident_scope(state_versions, delta.run_id, delta.incident_id),
                        state_versions.c.state_version.in_(
                            [delta.from_state_version, delta.to_state_version]
                        ),
                    )
                    .order_by(state_versions.c.state_version)
                )
            )
            .mappings()
            .all()
        )
        if row["delta_id"] != delta.delta_id or len(versions) != 2:
            raise PersistenceError(
                STORAGE_INTEGRITY_MISMATCH, "receipt linkage differs from committed history"
            )
        return StateCommitReceipt(
            receipt_id,
            bind_incident_state(state_from_row(versions[0])),
            bind_incident_state(state_from_row(versions[1])),
            delta,
        )

    @staticmethod
    def _read_saved_state(saved_state: SavedIncidentState | bytes) -> tuple[SavedIncidentState, bytes]:
        parsed = (
            load_saved_state_json(saved_state)
            if isinstance(saved_state, bytes)
            else parse_saved_state(saved_state)
        )
        return parsed, saved_state if isinstance(saved_state, bytes) else document_bytes(parsed)

    async def save_state(self, saved_state: SavedIncidentState | bytes) -> None:
        parsed, raw = self._read_saved_state(saved_state)
        async with write_transaction(self.engine) as connection:
            await self._save_state(connection, parsed, raw)

    @staticmethod
    async def _save_state(
        connection: AsyncConnection, saved_state: SavedIncidentState, raw: bytes
    ) -> None:
        version = await read_state_row(connection, saved_state.state_binding)
        checkpoint = saved_state.checkpoint
        if (
            isinstance(checkpoint, DeltaStateCheckpoint)
            and checkpoint.delta_id != version["producing_delta_id"]
        ):
            raise PersistenceError(
                SAVED_STATE_CHECKPOINT_MISMATCH,
                "saved state checkpoint is not the committed producing Delta",
            )
        digest = hash_saved_state(saved_state).value
        await connection.execute(
            pg_insert(saved_incident_states)
            .values(
                run_id=saved_state.state_binding.run_id,
                incident_id=saved_state.state_binding.incident_id,
                saved_state_id=saved_state.saved_state_id,
                state_version=saved_state.state_binding.state_version,
                saved_state_hash=digest,
                document=raw,
                storage_sha256=hash_bytes(raw),
            )
            .on_conflict_do_nothing()
        )
        known: str = (
            await connection.execute(
                select(saved_incident_states.c.saved_state_hash).where(
                    incident_scope(
                        saved_incident_states,
                        saved_state.state_binding.run_id,
                        saved_state.state_binding.incident_id,
                    ),
                    saved_incident_states.c.saved_state_id == saved_state.saved_state_id,
                )
            )
        ).scalar_one()
        if known != digest:
            raise PersistenceError(
                "SAVED_STATE_ID_CONFLICT", "this ID already names a different saved state"
            )

    async def load_history(self, saved_state_id: str, target: StateBinding) -> PostgresHistoryView:
        checked = parse_state_binding(target)
        saved_state_id = checked_id(saved_state_id)
        async with read_transaction(self.engine) as connection:
            row = (
                (
                    await connection.execute(
                        select(saved_incident_states).where(
                            incident_scope(saved_incident_states, checked.run_id, checked.incident_id),
                            saved_incident_states.c.saved_state_id == saved_state_id,
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            records: tuple[CommittedSavedState, ...] = ()
            if row is not None:
                raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
                saved_state = load_saved_state_json(raw)
                version = await read_state_row(connection, saved_state.state_binding)
                digest = hash_saved_state(saved_state)
                if (
                    digest.value,
                    saved_state.saved_state_id,
                    saved_state.state_binding.state_version,
                    saved_state.state_binding.run_id,
                    saved_state.state_binding.incident_id,
                ) != (
                    row["saved_state_hash"],
                    row["saved_state_id"],
                    row["state_version"],
                    row["run_id"],
                    row["incident_id"],
                ):
                    raise PersistenceError(
                        STORAGE_INTEGRITY_MISMATCH,
                        "saved state index differs from its committed artifact",
                    )
                checkpoint = (
                    InitialStateCheckpoint(kind="initial")
                    if row["state_version"] == 0
                    else DeltaStateCheckpoint(
                        kind="delta", delta_id=cast(str, version["producing_delta_id"])
                    )
                )
                records = (
                    CommittedSavedState(
                        raw,
                        digest,
                        bind_incident_state(state_from_row(version)),
                        saved_state.delta_contract,
                        checkpoint,
                    ),
                )
            rows = (
                (
                    await connection.execute(
                        select(state_deltas)
                        .where(
                            incident_scope(state_deltas, checked.run_id, checked.incident_id),
                            state_deltas.c.to_state_version <= checked.state_version,
                        )
                        .order_by(state_deltas.c.to_state_version)
                    )
                )
                .mappings()
                .all()
            )
            deltas = tuple(delta_from_row(item) for item in rows)
        return PostgresHistoryView(saved_state_id, checked, records, deltas)

    async def save_artifact(
        self, artifact_id: str, raw: bytes, *, run_id: str | None = None
    ) -> SavedArtifact:
        parsed = inspect_artifact(raw)
        artifact_id = checked_id(artifact_id)
        if run_id is not None:
            run_id = checked_id(run_id)
            native_run = getattr(parsed, "run_id", run_id)
            if native_run != run_id:
                raise PersistenceError(RUN_ID_MISMATCH, "artifact belongs to another run")
        async with write_transaction(self.engine) as connection:
            return await self._save_artifact(connection, artifact_id, raw, run_id)

    @staticmethod
    async def _save_artifact(
        connection: AsyncConnection, artifact_id: str, raw: bytes, run_id: str | None
    ) -> SavedArtifact:
        parsed = inspect_artifact(raw)
        schema_id = saved_record_kind(getattr(parsed, "schema_id", None))
        digest = hash_bytes(raw)
        await connection.execute(
            pg_insert(saved_artifacts)
            .values(
                artifact_id=artifact_id,
                run_id=run_id,
                schema_id=schema_id,
                document=raw,
                storage_sha256=digest,
            )
            .on_conflict_do_nothing()
        )
        row = (
            (
                await connection.execute(
                    select(saved_artifacts).where(
                        saved_artifacts.c.artifact_id == artifact_id
                    )
                )
            )
            .mappings()
            .one()
        )
        if row["storage_sha256"] != digest or row["run_id"] != run_id:
            raise PersistenceError(
                "ARTIFACT_ID_CONFLICT", "artifact identity names another saved record"
            )
        return SavedArtifact(artifact_id, run_id, schema_id, raw, digest)

    async def artifact(self, artifact_id: str) -> SavedArtifact | None:
        async with read_transaction(self.engine) as connection:
            row = (
                (
                    await connection.execute(
                        select(saved_artifacts).where(
                            saved_artifacts.c.artifact_id == checked_id(artifact_id)
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                return None
            raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
            parsed = inspect_artifact(raw)
            if saved_record_kind(getattr(parsed, "schema_id", None)) != row["schema_id"] or (
                row["run_id"] is not None
                and getattr(parsed, "run_id", row["run_id"]) != row["run_id"]
            ):
                raise PersistenceError(
                    STORAGE_INTEGRITY_MISMATCH, "artifact index differs from saved bytes"
                )
            return SavedArtifact(
                cast(str, row["artifact_id"]),
                cast(str | None, row["run_id"]),
                cast(str, row["schema_id"]),
                raw,
                cast(str, row["storage_sha256"]),
            )

    async def register_source(self, artifact_id: str, raw: bytes) -> SavedArtifact:
        """Administrative controlled-source registration; application authenticates it."""
        parsed = inspect_artifact(raw)
        family: str
        if isinstance(parsed, SopDefinition):
            family, identity, version = parsed.schema_id, parsed.sop_id, parsed.step_set
            source_bytes = sop_definition_json_bytes(parsed)
        elif isinstance(parsed, DigitalTwinMap):
            family, identity, version = (
                parsed.schema_id,
                parsed.map_id,
                parsed.map_revision,
            )
            source_bytes = dt_map_hash_bytes(parsed)
        else:
            raise PersistenceError(
                "INVALID_SOURCE_FAMILY", "Choose a procedure or a Digital Twin map."
            )
        async with write_transaction(self.engine) as connection:
            saved_artifact = await self._save_artifact(connection, checked_id(artifact_id), raw, None)
            await connection.execute(
                pg_insert(source_versions)
                .values(
                    schema_id=family,
                    source_id=identity,
                    data_version=version,
                    artifact_id=artifact_id,
                )
                .on_conflict_do_nothing()
            )
            known: bytes = (
                await connection.execute(
                    select(saved_artifacts.c.document)
                    .join(
                        source_versions,
                        source_versions.c.artifact_id == saved_artifacts.c.artifact_id,
                    )
                    .where(
                        source_versions.c.schema_id == family,
                        source_versions.c.source_id == identity,
                        source_versions.c.data_version == version,
                    )
                )
            ).scalar_one()
            other = inspect_artifact(known)
            saved_source_bytes = (
                sop_definition_json_bytes(other)
                if isinstance(other, SopDefinition)
                else dt_map_hash_bytes(cast(DigitalTwinMap, other))
            )
            if source_bytes != saved_source_bytes:
                raise PersistenceError(
                    "SOURCE_VERSION_CONFLICT",
                    "controlled source version has another saved meaning",
                )
            return saved_artifact

    async def source(
        self, schema_id: str, source_id: str, data_version: str
    ) -> SavedArtifact | None:
        """Read exact registered source bytes; request data never chooses a policy."""
        if schema_id not in {"sop_definition", "building_map"}:
            raise PersistenceError(
                "INVALID_SOURCE_FAMILY", "Choose a procedure or a Digital Twin map."
            )
        source_id, data_version = checked_id(source_id), checked_id(data_version)
        async with read_transaction(self.engine) as connection:
            return await registered_source(connection, schema_id, source_id, data_version)
