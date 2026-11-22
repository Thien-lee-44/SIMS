"""Application-installed PostgreSQL State commands and exact retained reads.

No HTTP route, automatic migration, grant authority or generic evaluation-history
promotion is provided. Application composition owns database/source provenance.
"""

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal, cast

from sqlalchemy import Table, and_, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import RowMapping, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.sql.elements import ColumnElement

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.errors import ContractViolation
from incident_platform.digital_twin.canonical import canonical_dt_snapshot_bytes
from incident_platform.digital_twin.model import DtSnapshot
from incident_platform.ingestion.service import AcceptedEvidence, EvidenceRegistration
from incident_platform.persistence.artifacts import inspect_artifact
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
    retain_association,
    sop_sources,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.evidence import evidence_from_row, register_evidence
from incident_platform.persistence.history import PostgresHistoryView
from incident_platform.persistence.records import (
    RetainedArtifact,
    StateCommitReceipt,
    checked_bytes,
    checked_id,
    document_bytes,
    source_document,
    storage_digest,
)
from incident_platform.persistence.schema import (
    canonical_evidence,
    commit_receipts,
    incident_heads,
    operator_decision_refs,
    retained_artifacts,
    source_versions,
    state_deltas,
    state_evidence_refs,
    state_snapshots,
    state_source_refs,
    state_versions,
)
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.canonical import canonical_sop_definition_bytes
from incident_platform.sop.evaluation import canonical_sop_evaluation_bytes, parse_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.model import SopDefinition
from incident_platform.sop.state_integration import apply_sop_missing_information_delta
from incident_platform.state.binding import StateBinding, bind_incident_state, parse_state_binding
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.delta import (
    ResolveConflict,
    ResolveMissingInformation,
    StateDelta,
    load_state_delta_json,
    parse_state_delta,
)
from incident_platform.state.loader import load_incident_state_json
from incident_platform.state.model import IncidentState, OperatorResolutionBasis
from incident_platform.state.reconstruction import (
    CommittedSnapshotRecord,
    StateReconstructionService,
)
from incident_platform.state.snapshot import (
    DeltaSnapshotCheckpoint,
    InitialSnapshotCheckpoint,
    StateSnapshot,
    load_state_snapshot_json,
    parse_state_snapshot,
)
from incident_platform.state.snapshot_canonical import hash_state_snapshot
from incident_platform.state.transition import StateVersionConflictError, apply_state_delta

if TYPE_CHECKING:
    from incident_platform.persistence.tool_commands import OwnedToolCommit


def _scope(table: Table, run_id: str, incident_id: str) -> ColumnElement[bool]:
    return and_(table.c.run_id == run_id, table.c.incident_id == incident_id)


def _state(row: RowMapping) -> IncidentState:
    state = load_incident_state_json(
        checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    )
    binding = bind_incident_state(state)
    if (state.run_id, state.incident_id, state.state_version, binding.state_hash.value) != (
        row["run_id"],
        row["incident_id"],
        row["state_version"],
        row["state_hash"],
    ):
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH", "State version index differs from its artifact"
        )
    return state


def _delta(row: RowMapping) -> StateDelta:
    delta = load_state_delta_json(
        checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    )
    if (
        delta.run_id,
        delta.incident_id,
        delta.from_state_version,
        delta.to_state_version,
        delta.delta_id,
    ) != (
        row["run_id"],
        row["incident_id"],
        row["from_state_version"],
        row["to_state_version"],
        row["delta_id"],
    ):
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH", "Delta index differs from its artifact"
        )
    return delta


async def _version(connection: AsyncConnection, binding: StateBinding) -> RowMapping:
    row = (
        (
            await connection.execute(
                select(state_versions).where(
                    _scope(state_versions, binding.run_id, binding.incident_id),
                    state_versions.c.state_version == binding.state_version,
                )
            )
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise PersistenceError("STATE_NOT_RETAINED", "requested State version is not committed")
    if bind_incident_state(_state(row)) != binding:
        raise PersistenceError(
            "INPUT_IDENTITY_MISMATCH", "State binding differs from the committed version"
        )
    return row


async def _insert_version(
    connection: AsyncConnection, state: IncidentState, delta_id: str | None
) -> None:
    raw = canonical_incident_state_bytes(state)
    await connection.execute(
        insert(state_versions).values(
            run_id=state.run_id,
            incident_id=state.incident_id,
            state_version=state.state_version,
            producing_delta_id=delta_id,
            state_hash=bind_incident_state(state).state_hash.value,
            document=raw,
            storage_sha256=storage_digest(raw),
        )
    )
    evidence = [
        {
            "run_id": state.run_id,
            "incident_id": state.incident_id,
            "state_version": state.state_version,
            "evidence_id": ref.evidence_id,
        }
        for ref in state.evidence_refs
    ]
    if evidence:
        await connection.execute(insert(state_evidence_refs), evidence)
    sources = {
        ("sop_definition", ref.sop_id, ref.sop_data_version) for ref in state.sop_applicability
    }
    sources.update(
        ("dt_snapshot", ref.dt_snapshot_id, ref.dt_snapshot_version)
        for ref in state.digital_twin_context_refs
    )
    if sources:
        await connection.execute(
            insert(state_source_refs),
            [
                {
                    "run_id": state.run_id,
                    "incident_id": state.incident_id,
                    "state_version": state.state_version,
                    "schema_id": family,
                    "source_id": identity,
                    "data_version": version,
                }
                for family, identity, version in sorted(sources)
            ],
        )


class PostgresStore:
    """Own the installed engine; all methods use independent command transactions."""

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
        except ArgumentError:
            raise ValueError("database URL must select PostgreSQL with asyncpg") from None
        if url.drivername != "postgresql+asyncpg":
            raise ValueError("database URL must select PostgreSQL with asyncpg")
        return cls(create_async_engine(url, hide_parameters=True))

    async def close(self) -> None:
        await self.engine.dispose()

    async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
        async with write_transaction(self.engine) as connection:
            return await register_evidence(connection, accepted, identity)

    async def evidence(self, run_id: str, evidence_id: str) -> AcceptedEvidence | None:
        async with read_transaction(self.engine) as connection:
            row = (
                (
                    await connection.execute(
                        select(canonical_evidence).where(
                            canonical_evidence.c.run_id == checked_id(run_id),
                            canonical_evidence.c.evidence_id == checked_id(evidence_id),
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
        """Read one run's immutable evidence in one query; preserve input order and misses."""
        run = checked_id(run_id)
        wanted = tuple(checked_id(evidence_id) for evidence_id in evidence_ids)
        if not wanted:
            return ()
        async with read_transaction(self.engine) as connection:
            rows = (await connection.execute(select(canonical_evidence).where(
                canonical_evidence.c.run_id == run,
                canonical_evidence.c.evidence_id.in_(tuple(dict.fromkeys(wanted))),
            ))).mappings().all()
            results = {}
            for row in rows:
                key = row["evidence_id"]
                if key in results or key not in wanted or row["run_id"] != run:
                    raise ValueError("batched retained evidence row identity mismatch")
                results[key] = evidence_from_row(row)
            return tuple(results.get(key) for key in wanted)

    async def register_incident(self, snapshot: StateSnapshot | bytes) -> StateBinding:
        parsed, raw = self._snapshot(snapshot)
        if parsed.state.state_version != 0:
            raise PersistenceError(
                "INITIAL_STATE_REQUIRED", "incident registration requires version zero"
            )
        binding = parsed.state_binding
        async with write_transaction(self.engine) as connection:
            # Serialize first registration without an unlocked absence race.
            await connection.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:identity, 0))"),
                {"identity": f"{binding.run_id}:{binding.incident_id}"},
            )
            known = (
                (
                    await connection.execute(
                        select(state_versions).where(
                            _scope(state_versions, binding.run_id, binding.incident_id),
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
            elif canonical_incident_state_bytes(_state(known)) != canonical_incident_state_bytes(
                parsed.state
            ):
                raise PersistenceError(
                    "INITIAL_STATE_CONFLICT", "incident has another committed initial State"
                )
            await self._publish(connection, parsed, raw)
        return binding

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

    async def resolve_owned_tool_commit(self, receipt_id: str) -> "OwnedToolCommit":
        """Store-facing entrypoint to the shared historical ownership resolver."""
        from incident_platform.persistence.tool_commands import resolve_owned_tool_commit

        return await resolve_owned_tool_commit(self, receipt_id)

    async def owned_production_for(self, artifact: AuditArtifact) -> str:
        """Resolve actual unique production ownership, never import audit bytes as a receipt."""
        from incident_platform.persistence.observation_records import observation_from_row
        from incident_platform.persistence.schema import source_observations

        raw, _reference, basis = artifact_identity(artifact)
        native = artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
        async with read_transaction(self.engine) as connection:
            row = (await connection.execute(select(source_observations).where(
                source_observations.c.run_id == basis.run_id,
                source_observations.c.incident_id == basis.incident_id,
                source_observations.c.schema_id == artifact.schema_id,
                source_observations.c.native_id == native,
            ))).mappings().one_or_none()
            if row is None:
                raise PersistenceError("OBSERVATION_NOT_OWNED", "source production is not owned")
            owned = observation_from_row(row)
            if artifact_identity(owned.artifact)[0] != raw or owned.basis != basis:
                raise PersistenceError("OBSERVATION_NOT_OWNED", "owned source production mismatch")
            return owned.receipt_id

    async def commit_owned_source_tool_delta(
        self, expected: StateBinding, delta: StateDelta, *,
        observation_receipt_id: str, receipt_id: str,
        operation: Literal["sop_missing", "sop_applicability", "dt_context"],
    ) -> StateCommitReceipt:
        """Consume independently owned production once, with its actual retrieval count."""
        from incident_platform.persistence.observations import _context_service
        from incident_platform.persistence.tool_commands import (
            apply_owned_tool_delta,
            owned_tool_cause,
            resolve_owned_production,
        )

        selected = checked_id(observation_receipt_id)
        checked = parse_state_delta(source_document(delta))
        before = parse_state_binding(source_document(expected))
        if operation not in ("sop_missing", "sop_applicability", "dt_context"):
            raise ValueError("unsupported owned source-tool operation")
        if checked.cause != owned_tool_cause(selected, operation):
            raise ValueError("Delta cause must retain the exact owned tool command selection")
        # This immutable receipt read fixes the expected original production for
        # both new commands and idempotent retries. A fresh command re-resolves it
        # under the existing canonical head lock before any mutation.
        async with read_transaction(self.engine) as connection:
            original = await resolve_owned_production(connection, selected)
        original_bytes, _reference, original_basis = artifact_identity(original.artifact)
        if original_basis != before:
            raise PersistenceError("OBSERVATION_NOT_OWNED", "production differs from command basis")
        identity = self._sop_identity() if isinstance(original.artifact, SopEvaluation) else None
        dependencies = self._dt_verification

        async def transition(
            connection: AsyncConnection, state: IncidentState,
        ) -> tuple[IncidentState, AuditArtifact | None]:
            owned = await resolve_owned_production(connection, selected)
            if artifact_identity(owned.artifact)[0] != original_bytes or owned.basis != before:
                raise PersistenceError("OBSERVATION_NOT_OWNED", "production changed before commit")
            artifact = owned.artifact
            reader = None
            if isinstance(artifact, SopEvaluation):
                assert identity is not None
                reader = await sop_sources(connection, state, artifact.input, identity)
            after = await connection.run_sync(lambda sync: apply_owned_tool_delta(
                state, checked, artifact, operation, reader=reader,
                context_service=(None if dependencies is None else
                                 _context_service(sync, state, dependencies)),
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
        canonical = canonical_sop_evaluation_bytes(candidate)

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
                and artifact_identity(association_from_row(row))[0] == canonical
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
                "SOURCE_POLICY_UNAVAILABLE",
                "application DT verification dependencies are not installed",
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
                "SOURCE_POLICY_UNAVAILABLE", "application SOP resolver identity is not installed"
            )
        return self._sop_resolver

    async def sop_source_reader(self, input: EvaluationInput) -> DatabaseSopSources:
        """Detached exact DB sources/history for recomputation at the input State."""
        checked = EvaluationInput.model_validate(source_document(input))
        identity = self._sop_identity()
        async with read_transaction(self.engine) as connection:
            current = _state(await _version(connection, checked.state))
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
                    "STORAGE_INTEGRITY_MISMATCH", "audit binding differs from committed receipt"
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
        # Preserve legacy validation before opening storage; grouped commands
        # repeat these checks on their already-owned transaction.
        before = parse_state_binding(expected)
        checked = parse_state_delta(source_document(delta))
        receipt_id = checked_id(receipt_id)
        if (before.run_id, before.incident_id, before.state_version) != (
            checked.run_id, checked.incident_id, checked.from_state_version,
        ):
            raise PersistenceError("INPUT_IDENTITY_MISMATCH", "command basis differs from Delta scope/version")
        async with write_transaction(self.engine) as connection:
            return await self._commit_on(connection, before, checked, receipt_id, transition, audit_matches)

    async def _commit_on(
        self, connection: AsyncConnection, expected: StateBinding, delta: StateDelta,
        receipt_id: str,
        transition: Callable[[AsyncConnection, IncidentState], Awaitable[tuple[IncidentState, AuditArtifact | None]]],
        audit_matches: Callable[[RowMapping | None], bool],
    ) -> StateCommitReceipt:
        """Same owned transition on an existing transaction for atomic command groups."""
        if connection.engine is not self.engine or not connection.in_transaction():
            raise ValueError("State command requires its installed active transaction")
        before = parse_state_binding(expected)
        checked = parse_state_delta(source_document(delta))
        receipt_id = checked_id(receipt_id)
        if (before.run_id, before.incident_id, before.state_version) != (
            checked.run_id,
            checked.incident_id,
            checked.from_state_version,
        ):
            raise PersistenceError(
                "INPUT_IDENTITY_MISMATCH", "command basis differs from Delta scope/version"
            )
        raw = document_bytes(checked)
        head = (
            (
                await connection.execute(
                    select(incident_heads)
                    .where(
                        _scope(incident_heads, before.run_id, before.incident_id),
                    )
                    .with_for_update()
                )
            )
            .mappings()
            .one_or_none()
        )
        if head is None:
            raise PersistenceError("INCIDENT_NOT_REGISTERED", "incident is not registered")
        known = await self._receipt(connection, receipt_id)
        if known is not None:
            if known.before == before and document_bytes(known.delta) == raw:
                row = await association_row(connection, known)
                if row is not None:
                    artifact = association_from_row(row)
                    if artifact_identity(artifact)[2] != known.before:
                        raise PersistenceError(
                            "STORAGE_INTEGRITY_MISMATCH",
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
                    _scope(state_deltas, before.run_id, before.incident_id),
                    state_deltas.c.delta_id == checked.delta_id,
                )
            )
        ).scalar_one_or_none()
        if known_delta is not None:
            raise PersistenceError(
                "DUPLICATE_DELTA_ID",
                "Delta identity was already committed with another receipt",
            )
        current_version = cast(int, head["state_version"])
        if before.state_version != current_version:
            raise StateVersionConflictError(
                ContractViolation(
                    "STALE_DELTA",
                    ("from_state_version",),
                    "re-evaluate against the current committed State",
                ),
                current_state_version=current_version,
            )
        current = _state(await _version(connection, before))
        after, audit = await transition(connection, current)
        await connection.execute(
            insert(state_deltas).values(
                run_id=checked.run_id,
                incident_id=checked.incident_id,
                delta_id=checked.delta_id,
                from_state_version=checked.from_state_version,
                to_state_version=checked.to_state_version,
                document=raw,
                storage_sha256=storage_digest(raw),
            )
        )
        await _insert_version(connection, after, checked.delta_id)
        await connection.execute(
            update(incident_heads)
            .where(
                _scope(incident_heads, before.run_id, before.incident_id),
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
            await retain_association(connection, result, audit)
        return result

    async def current_state(self, run_id: str, incident_id: str) -> IncidentState | None:
        async with read_transaction(self.engine) as connection:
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
                        .where(_scope(incident_heads, checked_id(run_id), checked_id(incident_id)))
                    )
                )
                .mappings()
                .one_or_none()
            )
            return _state(row) if row is not None else None

    async def restore_projection(
        self,
        target: StateBinding,
        *,
        snapshot_id: str,
        expected_projection: StateBinding | None,
    ) -> IncidentState:
        """Restore only the mutable head after exact committed-history reconstruction.

        The caller selects an explicit target and observed projection. The target
        must still be the canonical tip under the same head lock as writers.
        History, snapshots, audit artifacts and State versions are never rewritten.
        """
        target = parse_state_binding(target)
        observed = parse_state_binding(expected_projection) if expected_projection is not None else None
        if observed is not None and (observed.run_id, observed.incident_id) != (
            target.run_id, target.incident_id
        ):
            raise PersistenceError("INPUT_IDENTITY_MISMATCH", "projection scope differs from target")
        history = await self.load_history(snapshot_id, target)
        rebuilt = StateReconstructionService(history).reconstruct(snapshot_id, target).state
        async with write_transaction(self.engine) as connection:
            # NO KEY UPDATE serializes repairs while allowing the first Delta's
            # FK KEY SHARE on version zero; FOR UPDATE would invert writer locks.
            # Normal writers serialize on the existing head immediately below.
            root = (await connection.execute(
                select(state_versions.c.state_version).where(
                    _scope(state_versions, target.run_id, target.incident_id),
                    state_versions.c.state_version == 0,
                ).with_for_update(key_share=True)
            )).one_or_none()
            if root is None:
                raise PersistenceError("STATE_NOT_FOUND", "committed initial State is unavailable")
            head = (await connection.execute(
                select(incident_heads).where(
                    _scope(incident_heads, target.run_id, target.incident_id)
                ).with_for_update()
            )).mappings().one_or_none()
            latest = (await connection.execute(
                select(state_versions).where(
                    _scope(state_versions, target.run_id, target.incident_id)
                ).order_by(state_versions.c.state_version.desc()).limit(1)
            )).mappings().one()
            if bind_incident_state(_state(latest)) != target:
                raise PersistenceError("RECOVERY_TARGET_CONFLICT", "target is not the committed tip")
            current = None
            if head is not None:
                current_row = (await connection.execute(
                    select(state_versions).where(
                        _scope(state_versions, target.run_id, target.incident_id),
                        state_versions.c.state_version == head["state_version"],
                    )
                )).mappings().one()
                current = bind_incident_state(_state(current_row))
            if current != observed and current != target:
                raise PersistenceError("PROJECTION_VERSION_CONFLICT", "projection changed before repair")
            if current == target:
                return rebuilt
            if head is None:
                await connection.execute(insert(incident_heads).values(
                    run_id=target.run_id, incident_id=target.incident_id,
                    state_version=target.state_version,
                ))
            else:
                await connection.execute(update(incident_heads).where(
                    _scope(incident_heads, target.run_id, target.incident_id)
                ).values(state_version=target.state_version))
        return rebuilt

    async def state_at(self, binding: StateBinding) -> IncidentState:
        checked = parse_state_binding(binding)
        async with read_transaction(self.engine) as connection:
            return _state(await _version(connection, checked))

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
                        _scope(
                            state_deltas, cast(str, row["run_id"]), cast(str, row["incident_id"])
                        ),
                        state_deltas.c.to_state_version == row["to_state_version"],
                    )
                )
            )
            .mappings()
            .one()
        )
        delta = _delta(delta_row)
        versions = (
            (
                await connection.execute(
                    select(state_versions)
                    .where(
                        _scope(state_versions, delta.run_id, delta.incident_id),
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
                "STORAGE_INTEGRITY_MISMATCH", "receipt linkage differs from committed history"
            )
        return StateCommitReceipt(
            receipt_id,
            bind_incident_state(_state(versions[0])),
            bind_incident_state(_state(versions[1])),
            delta,
        )

    @staticmethod
    def _snapshot(snapshot: StateSnapshot | bytes) -> tuple[StateSnapshot, bytes]:
        parsed = (
            load_state_snapshot_json(snapshot)
            if isinstance(snapshot, bytes)
            else parse_state_snapshot(snapshot)
        )
        return parsed, snapshot if isinstance(snapshot, bytes) else document_bytes(parsed)

    async def publish_snapshot(self, snapshot: StateSnapshot | bytes) -> None:
        parsed, raw = self._snapshot(snapshot)
        async with write_transaction(self.engine) as connection:
            await self._publish(connection, parsed, raw)

    @staticmethod
    async def _publish(connection: AsyncConnection, snapshot: StateSnapshot, raw: bytes) -> None:
        version = await _version(connection, snapshot.state_binding)
        checkpoint = snapshot.checkpoint
        if (
            isinstance(checkpoint, DeltaSnapshotCheckpoint)
            and checkpoint.delta_id != version["producing_delta_id"]
        ):
            raise PersistenceError(
                "SNAPSHOT_CHECKPOINT_MISMATCH",
                "snapshot checkpoint is not the committed producing Delta",
            )
        digest = hash_state_snapshot(snapshot).value
        await connection.execute(
            pg_insert(state_snapshots)
            .values(
                run_id=snapshot.state_binding.run_id,
                incident_id=snapshot.state_binding.incident_id,
                snapshot_id=snapshot.snapshot_id,
                state_version=snapshot.state_binding.state_version,
                snapshot_hash=digest,
                document=raw,
                storage_sha256=storage_digest(raw),
            )
            .on_conflict_do_nothing()
        )
        known: str = (
            await connection.execute(
                select(state_snapshots.c.snapshot_hash).where(
                    _scope(
                        state_snapshots,
                        snapshot.state_binding.run_id,
                        snapshot.state_binding.incident_id,
                    ),
                    state_snapshots.c.snapshot_id == snapshot.snapshot_id,
                )
            )
        ).scalar_one()
        if known != digest:
            raise PersistenceError(
                "SNAPSHOT_ID_CONFLICT", "snapshot identity names another committed capture"
            )

    async def load_history(self, snapshot_id: str, target: StateBinding) -> PostgresHistoryView:
        checked = parse_state_binding(target)
        snapshot_id = checked_id(snapshot_id)
        async with read_transaction(self.engine) as connection:
            row = (
                (
                    await connection.execute(
                        select(state_snapshots).where(
                            _scope(state_snapshots, checked.run_id, checked.incident_id),
                            state_snapshots.c.snapshot_id == snapshot_id,
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            records: tuple[CommittedSnapshotRecord, ...] = ()
            if row is not None:
                raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
                snapshot = load_state_snapshot_json(raw)
                version = await _version(connection, snapshot.state_binding)
                digest = hash_state_snapshot(snapshot)
                if (
                    digest.value,
                    snapshot.snapshot_id,
                    snapshot.state_binding.state_version,
                    snapshot.state_binding.run_id,
                    snapshot.state_binding.incident_id,
                ) != (
                    row["snapshot_hash"],
                    row["snapshot_id"],
                    row["state_version"],
                    row["run_id"],
                    row["incident_id"],
                ):
                    raise PersistenceError(
                        "STORAGE_INTEGRITY_MISMATCH",
                        "snapshot index differs from its committed artifact",
                    )
                checkpoint = (
                    InitialSnapshotCheckpoint(kind="initial")
                    if row["state_version"] == 0
                    else DeltaSnapshotCheckpoint(
                        kind="delta", delta_id=cast(str, version["producing_delta_id"])
                    )
                )
                records = (
                    CommittedSnapshotRecord(
                        raw,
                        digest,
                        bind_incident_state(_state(version)),
                        snapshot.delta_contract,
                        checkpoint,
                    ),
                )
            rows = (
                (
                    await connection.execute(
                        select(state_deltas)
                        .where(
                            _scope(state_deltas, checked.run_id, checked.incident_id),
                            state_deltas.c.to_state_version <= checked.state_version,
                        )
                        .order_by(state_deltas.c.to_state_version)
                    )
                )
                .mappings()
                .all()
            )
            deltas = tuple(_delta(item) for item in rows)
        return PostgresHistoryView(snapshot_id, checked, records, deltas)

    async def retain_artifact(
        self, artifact_id: str, raw: bytes, *, run_id: str | None = None
    ) -> RetainedArtifact:
        parsed = inspect_artifact(raw)
        artifact_id = checked_id(artifact_id)
        if run_id is not None:
            run_id = checked_id(run_id)
            native_run = getattr(parsed, "run_id", run_id)
            if native_run != run_id:
                raise PersistenceError("RUN_ID_MISMATCH", "artifact belongs to another run")
        async with write_transaction(self.engine) as connection:
            return await self._retain(connection, artifact_id, raw, run_id)

    @staticmethod
    async def _retain(
        connection: AsyncConnection, artifact_id: str, raw: bytes, run_id: str | None
    ) -> RetainedArtifact:
        parsed = inspect_artifact(raw)
        schema_id = str(parsed.model_dump()["schema_id"])
        schema_version = str(parsed.model_dump()["schema_version"])
        digest = storage_digest(raw)
        await connection.execute(
            pg_insert(retained_artifacts)
            .values(
                artifact_id=artifact_id,
                run_id=run_id,
                schema_id=schema_id,
                schema_version=schema_version,
                document=raw,
                storage_sha256=digest,
            )
            .on_conflict_do_nothing()
        )
        row = (
            (
                await connection.execute(
                    select(retained_artifacts).where(
                        retained_artifacts.c.artifact_id == artifact_id
                    )
                )
            )
            .mappings()
            .one()
        )
        if row["storage_sha256"] != digest or row["run_id"] != run_id:
            raise PersistenceError(
                "ARTIFACT_ID_CONFLICT", "artifact identity names another retained record"
            )
        return RetainedArtifact(artifact_id, run_id, schema_id, schema_version, raw, digest)

    async def artifact(self, artifact_id: str) -> RetainedArtifact | None:
        async with read_transaction(self.engine) as connection:
            row = (
                (
                    await connection.execute(
                        select(retained_artifacts).where(
                            retained_artifacts.c.artifact_id == checked_id(artifact_id)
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
            if (parsed.model_dump()["schema_id"], parsed.model_dump()["schema_version"]) != (
                row["schema_id"],
                row["schema_version"],
            ) or (
                row["run_id"] is not None
                and getattr(parsed, "run_id", row["run_id"]) != row["run_id"]
            ):
                raise PersistenceError(
                    "STORAGE_INTEGRITY_MISMATCH", "artifact index differs from retained bytes"
                )
            return RetainedArtifact(
                cast(str, row["artifact_id"]),
                cast(str | None, row["run_id"]),
                cast(str, row["schema_id"]),
                cast(str, row["schema_version"]),
                raw,
                cast(str, row["storage_sha256"]),
            )

    async def retain_source(self, artifact_id: str, raw: bytes) -> RetainedArtifact:
        """Administrative controlled-source registration; application authenticates it."""
        parsed = inspect_artifact(raw)
        family: str
        if isinstance(parsed, SopDefinition):
            family, identity, version = parsed.schema_id, parsed.sop_id, parsed.sop_data_version
            canonical = canonical_sop_definition_bytes(parsed)
        elif isinstance(parsed, DtSnapshot):
            family, identity, version = (
                parsed.schema_id,
                parsed.dt_snapshot_id,
                parsed.dt_snapshot_version,
            )
            canonical = canonical_dt_snapshot_bytes(parsed)
        else:
            raise PersistenceError(
                "INVALID_SOURCE_FAMILY", "controlled source must be SOP or DT snapshot"
            )
        async with write_transaction(self.engine) as connection:
            retained = await self._retain(connection, checked_id(artifact_id), raw, None)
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
                    select(retained_artifacts.c.document)
                    .join(
                        source_versions,
                        source_versions.c.artifact_id == retained_artifacts.c.artifact_id,
                    )
                    .where(
                        source_versions.c.schema_id == family,
                        source_versions.c.source_id == identity,
                        source_versions.c.data_version == version,
                    )
                )
            ).scalar_one()
            other = inspect_artifact(known)
            other_canonical = (
                canonical_sop_definition_bytes(other)
                if isinstance(other, SopDefinition)
                else canonical_dt_snapshot_bytes(cast(DtSnapshot, other))
            )
            if canonical != other_canonical:
                raise PersistenceError(
                    "SOURCE_VERSION_CONFLICT",
                    "controlled source version has another retained meaning",
                )
            return retained

    async def source(
        self, schema_id: str, source_id: str, data_version: str
    ) -> RetainedArtifact | None:
        """Read exact registered source bytes; request data never chooses a policy."""
        if schema_id not in {"sop_definition", "dt_snapshot"}:
            raise PersistenceError(
                "INVALID_SOURCE_FAMILY", "controlled source must be SOP or DT snapshot"
            )
        source_id, data_version = checked_id(source_id), checked_id(data_version)
        async with read_transaction(self.engine) as connection:
            return await registered_source(connection, schema_id, source_id, data_version)
