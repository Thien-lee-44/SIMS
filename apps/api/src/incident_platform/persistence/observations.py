"""Database-owned source production, independent from canonical Delta acceptance."""

from dataclasses import replace
from typing import Literal

import rfc8785
from sqlalchemy import insert, select
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.digital_twin.context import parse_context_query
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.persistence.associations import (
    AuditArtifact,
    DatabaseSopSources,
    DtVerificationDependencies,
    SopResolverIdentity,
    artifact_identity,
    dt_context_service,
    registered_source,
    sop_sources,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observation_records import (
    SourceObservationReceipt,
    observation_from_row,
)
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.persistence.records import checked_id, source_document, storage_digest
from incident_platform.persistence.schema import incident_heads, source_observations
from incident_platform.persistence.store import _state, _version
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.state.binding import StateBinding, bind_incident_state, parse_state_binding
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.model import IncidentState


class _LedgerContexts:
    def __init__(self, connection: Connection, basis: StateBinding) -> None:
        self.connection, self.basis = connection, basis

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        expected = DtContextArtifactRef.model_validate(source_document(reference))
        row = (
            self.connection.execute(
                select(source_observations).where(
                    source_observations.c.run_id == self.basis.run_id,
                    source_observations.c.incident_id == self.basis.incident_id,
                    source_observations.c.schema_id == "dt_context",
                    source_observations.c.native_id == expected.context_id,
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        receipt = observation_from_row(row)
        if receipt.basis != self.basis or receipt.reference != expected:
            raise PersistenceError(
                "OBSERVATION_IDENTITY_MISMATCH", "context differs from owned receipt"
            )
        return artifact_identity(receipt.artifact)[0]


def _context_service(
    connection: Connection,
    state: IncidentState,
    dependencies: DtVerificationDependencies,
) -> ContextService:
    return dt_context_service(
        connection,
        state,
        replace(
            dependencies,
            context_owner=_LedgerContexts(connection, bind_incident_state(state)),
        ),
        require_current_access=True,
    )


async def _locked_head(connection: AsyncConnection, basis: StateBinding) -> int:
    head = (
        (
            await connection.execute(
                select(incident_heads)
                .where(
                    incident_heads.c.run_id == basis.run_id,
                    incident_heads.c.incident_id == basis.incident_id,
                )
                .with_for_update()
            )
        )
        .mappings()
        .one_or_none()
    )
    if head is None:
        raise PersistenceError(
            "OBSERVATION_STALE_STATE", "production requires the exact current State"
        )
    return int(head["state_version"])


async def _known(connection: AsyncConnection, receipt_id: str) -> SourceObservationReceipt | None:
    row = (
        (
            await connection.execute(
                select(source_observations).where(
                    source_observations.c.receipt_id == receipt_id,
                )
            )
        )
        .mappings()
        .one_or_none()
    )
    return observation_from_row(row) if row is not None else None


def _verify_sop(
    connection: Connection,
    state: IncidentState,
    artifact: SopEvaluation,
    reader: DatabaseSopSources,
    dependencies: DtVerificationDependencies | None,
) -> None:
    service = None if dependencies is None else _context_service(connection, state, dependencies)
    if service is not None:
        for reference in artifact.input.dt_contexts:
            service.verify_retained(reference)
    recompute_sop_evaluation(
        artifact, retained_state=state, source_reader=reader, context_service=service
    )


def _verify_dt(
    connection: Connection,
    state: IncidentState,
    artifact: DtContext,
    reference: DtContextArtifactRef,
    dependencies: DtVerificationDependencies,
) -> None:
    service = _context_service(connection, state, dependencies)
    service.verify_retained(reference)


class SourceObservationStore:
    """Installed producer, not a generic artifact importer or grant provider.

    Original State n remains n even after a later command accepts it into n+1.
    An uncertain COMMIT must be resolved by receipt lookup, not automatic dispatch.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        sop_resolver: SopResolverIdentity,
        dt_verification: DtVerificationDependencies | None,
    ) -> None:
        if engine.dialect.name != "postgresql" or engine.dialect.driver != "asyncpg":
            raise ValueError("source observations require PostgreSQL with asyncpg")
        self.engine = engine
        self._resolver = SopResolverIdentity(
            sop_resolver.resolver_id, sop_resolver.resolver_rules_version
        )
        self._dt = dt_verification

    async def receipt(self, receipt_id: str) -> SourceObservationReceipt | None:
        """Historical inspection/uncertain-outcome resolution, not fresh acceptance."""
        identity = checked_id(receipt_id)
        async with read_transaction(self.engine) as connection:
            return await _known(connection, identity)

    async def observe_sop(
        self, receipt_id: str, evaluation_id: str, input: EvaluationInput
    ) -> SourceObservationReceipt:
        identity, native = checked_id(receipt_id), checked_id(evaluation_id)
        inp = EvaluationInput.model_validate(source_document(input))
        request = rfc8785.dumps(
            {
                "operation": "sop_evaluate",
                "evaluation_id": native,
                "input": inp.model_dump(mode="json"),
                "resolver_id": self._resolver.resolver_id,
                "resolver_rules_version": self._resolver.resolver_rules_version,
            }
        )
        async with write_transaction(self.engine) as connection:
            version = await _locked_head(connection, inp.state)
            known = await _known(connection, identity)
            if known is not None:
                return self._same_request(known, request)
            if version != inp.state.state_version:
                raise PersistenceError(
                    "OBSERVATION_STALE_STATE", "production requires exact current State"
                )
            state = _state(await _version(connection, inp.state))
            reader = await sop_sources(connection, state, inp, self._resolver)

            def produce(sync: Connection) -> SopEvaluation:
                context = None if self._dt is None else _context_service(sync, state, self._dt)
                if context is not None:
                    for ref in inp.dt_contexts:
                        context.verify_retained(ref)
                artifact = evaluate_sop(
                    native, inp, retained_state=state, source_reader=reader, context_service=context
                )
                return recompute_sop_evaluation(
                    artifact, retained_state=state, source_reader=reader, context_service=context
                )

            artifact = await connection.run_sync(produce)
            return await self._append(connection, identity, request, artifact)

    async def observe_dt(self, receipt_id: str, query: ContextQuery) -> SourceObservationReceipt:
        identity = checked_id(receipt_id)
        selected = parse_context_query(source_document(query))
        request = rfc8785.dumps(
            {"operation": "dt_retrieve", "query": selected.model_dump(mode="json")}
        )
        if self._dt is None:
            raise PersistenceError("DT_DEPENDENCY_UNAVAILABLE", "installed permissions required")
        dependencies = self._dt
        async with write_transaction(self.engine) as connection:
            version = await _locked_head(connection, selected.state)
            known = await _known(connection, identity)
            if known is not None:
                return self._same_request(known, request)
            if version != selected.state.state_version:
                raise PersistenceError(
                    "OBSERVATION_STALE_STATE", "production requires exact current State"
                )
            state = _state(await _version(connection, selected.state))
            artifact = await connection.run_sync(
                lambda sync: _context_service(sync, state, dependencies).retrieve(selected)
            )
            original = await self._append(connection, identity, request, artifact)

            def verify(sync: Connection) -> None:
                assert isinstance(original.reference, DtContextArtifactRef)
                service = _context_service(sync, state, dependencies)
                verified = service.verify_retained(original.reference)
                if artifact_identity(verified)[0] != artifact_identity(artifact)[0]:
                    raise PersistenceError(
                        "OBSERVATION_SOURCE_MISMATCH", "DT source changed during production"
                    )

            await connection.run_sync(verify)
            return original

    async def load_verified_view(
        self,
        receipt_ids: tuple[str, ...],
        basis: StateBinding,
        *,
        position: Literal["current", "historical"],
    ) -> VerifiedObservationView:
        """Reload real receipts and independently check each original source basis."""
        ids = tuple(checked_id(identity) for identity in receipt_ids)
        expected = parse_state_binding(source_document(basis))
        if not ids or len(set(ids)) != len(ids) or position not in ("current", "historical"):
            raise ValueError("distinct owned receipts and explicit read position required")
        async with read_transaction(self.engine) as connection:
            return await self.load_verified_view_on(connection, ids, expected, position=position)

    async def load_verified_view_on(
        self,
        connection: AsyncConnection,
        receipt_ids: tuple[str, ...],
        basis: StateBinding,
        *,
        position: Literal["current", "historical"],
    ) -> VerifiedObservationView:
        """Same owned verification inside the caller's transaction; not a capability.

        Writers must independently lock/CAS their actual head and use this view
        within that operation. This method neither commits nor acquires that lock.
        """
        if connection.engine is not self.engine or not connection.in_transaction():
            raise ValueError("source verification requires this owner's active transaction")
        ids = tuple(checked_id(identity) for identity in receipt_ids)
        expected = parse_state_binding(source_document(basis))
        if not ids or len(set(ids)) != len(ids) or position not in ("current", "historical"):
            raise ValueError("distinct owned receipts and explicit read position required")
        state = _state(await _version(connection, expected))
        if position == "current":
            version: int = (
                await connection.execute(
                    select(incident_heads.c.state_version).where(
                        incident_heads.c.run_id == expected.run_id,
                        incident_heads.c.incident_id == expected.incident_id,
                    )
                )
            ).scalar_one()
            if version != expected.state_version:
                raise PersistenceError("OBSERVATION_STALE_STATE", "view is not current State")
        receipts = []
        for identity in ids:
            receipt = await _known(connection, identity)
            if receipt is None or receipt.basis != expected:
                raise PersistenceError(
                    "OBSERVATION_NOT_OWNED", "receipt absent or bound to another State"
                )
            receipts.append(receipt)
        context_refs = tuple(
            r.reference for r in receipts if isinstance(r.reference, DtContextArtifactRef)
        )
        readers = []
        snapshots = {}
        for receipt in receipts:
            artifact = receipt.artifact
            if isinstance(artifact, SopEvaluation):
                if not set(artifact.input.dt_contexts).issubset(context_refs):
                    raise PersistenceError(
                        "OBSERVATION_DEPENDENCY_MISSING", "owned DT dependencies required"
                    )
                reader = await sop_sources(connection, state, artifact.input, self._resolver)
                readers.append(reader)
                await connection.run_sync(_verify_sop, state, artifact, reader, self._dt)
                references = artifact.input.dt_snapshots
            else:
                if self._dt is None:
                    raise PersistenceError(
                        "DT_DEPENDENCY_UNAVAILABLE", "installed permission owner required"
                    )
                assert isinstance(receipt.reference, DtContextArtifactRef)
                await connection.run_sync(_verify_dt, state, artifact, receipt.reference, self._dt)
                references = (artifact.query.snapshot,)
            for reference in references:
                source = await registered_source(
                    connection,
                    reference.schema_id,
                    reference.dt_snapshot_id,
                    reference.dt_snapshot_version,
                )
                if source is None:
                    raise PersistenceError(
                        "OBSERVATION_SOURCE_MISSING", "registered snapshot is unavailable"
                    )
                snapshots[(reference.dt_snapshot_id, reference.dt_snapshot_version)] = (
                    source.document
                )

        # These callbacks are never used without an installed DT policy.
        def unavailable() -> str:
            raise PersistenceError(
                "DT_DEPENDENCY_UNAVAILABLE", "no DT production dependency installed"
            )

        return VerifiedObservationView(
            receipts=tuple(receipts),
            basis=expected,
            state=canonical_incident_state_bytes(state),
            snapshots=snapshots,
            readers=tuple(readers),
            position=position,
            policy=None if self._dt is None else self._dt.policy,
            clock=unavailable if self._dt is None else self._dt.clock,
            new_context_id=unavailable if self._dt is None else self._dt.new_context_id,
        )

    @staticmethod
    def _same_request(
        receipt: SourceObservationReceipt, request: bytes
    ) -> SourceObservationReceipt:
        if receipt.request_document != request:
            raise PersistenceError(
                "OBSERVATION_RECEIPT_CONFLICT", "receipt belongs to another production request"
            )
        return receipt

    @staticmethod
    async def _append(
        connection: AsyncConnection, receipt_id: str, request: bytes, artifact: AuditArtifact
    ) -> SourceObservationReceipt:
        raw, ref, basis = artifact_identity(artifact)
        native = (
            artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
        )
        await connection.execute(
            insert(source_observations).values(
                receipt_id=receipt_id,
                run_id=basis.run_id,
                incident_id=basis.incident_id,
                state_version=basis.state_version,
                state_hash=basis.state_hash.value,
                schema_id=artifact.schema_id,
                schema_version=artifact.schema_version,
                native_id=native,
                hash_value=ref.artifact_hash.value,
                hash_algorithm=ref.artifact_hash.hash_algorithm,
                canonicalization_id=ref.artifact_hash.canonicalization_id,
                projection_id=ref.artifact_hash.projection_id,
                document=raw,
                storage_sha256=storage_digest(raw),
                request_document=request,
                request_sha256=storage_digest(request),
            )
        )
        receipt = await _known(connection, receipt_id)
        assert receipt is not None
        return receipt
