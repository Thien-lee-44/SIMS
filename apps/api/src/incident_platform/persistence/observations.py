"""Save the original source reads separately from changes to incident state."""

from typing import Literal

from sqlalchemy import insert, select
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.source_operations import CHECK_SOP, READ_DIGITAL_TWIN
from incident_platform.digital_twin.context import parse_context_query
from incident_platform.digital_twin.context_model import (
    ContextQuery,
    DtContext,
)
from incident_platform.persistence.associations import (
    AuditArtifact,
    DatabaseSopSources,
    DtVerificationDependencies,
    SopResolverIdentity,
    artifact_identity,
    registered_source,
    sop_sources,
)
from incident_platform.persistence.errors import (
    OBSERVATION_SOURCE_MISMATCH,
    SOURCE_READ_RECORD_MISMATCH,
    PersistenceError,
)
from incident_platform.persistence.observation_records import (
    SourceObservationReceipt,
    read_observation,
)
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.persistence.observed_contexts import observed_context_service
from incident_platform.persistence.records import checked_id, source_document
from incident_platform.persistence.schema import incident_heads, source_observations
from incident_platform.persistence.state_rows import (
    incident_scope,
    lock_incident_head,
    read_state_row,
    state_from_row,
)
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.state.binding import StateBinding, parse_state_binding
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.model import IncidentState


async def _current_revision(connection: AsyncConnection, basis: StateBinding) -> int:
    head = await lock_incident_head(connection, basis)
    if head is None:
        raise PersistenceError(
            "OBSERVATION_STALE_STATE", "production requires the exact current State"
        )
    return int(head["state_version"])


def _verify_sop(
    connection: Connection,
    state: IncidentState,
    artifact: SopEvaluation,
    reader: DatabaseSopSources,
    dependencies: DtVerificationDependencies | None,
) -> None:
    service = None if dependencies is None else observed_context_service(connection, state, dependencies)
    if service is not None:
        for reference in artifact.input.dt_contexts:
            service.check_saved_context(reference)
    recompute_sop_evaluation(
        artifact, saved_state=state, source_reader=reader, context_service=service
    )


def _verify_dt(
    connection: Connection,
    state: IncidentState,
    artifact: DtContext,
    reference: DtContextArtifactRef,
    dependencies: DtVerificationDependencies,
) -> None:
    service = observed_context_service(connection, state, dependencies)
    service.check_saved_context(reference)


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
            sop_resolver.resolver_id, sop_resolver.source_rules
        )
        self._dt = dt_verification

    def source_settings(self) -> tuple[SopResolverIdentity, bool]:
        return self._resolver, self._dt is not None

    def access_resources(self) -> tuple[object, ...]:
        dt = self._dt
        return () if dt is None else (dt, dt.context_reader, dt.policy, dt.clock, dt.new_context_id)

    async def receipt(self, receipt_id: str) -> SourceObservationReceipt | None:
        """Read the saved observation and check whether the write finished."""
        identity = checked_id(receipt_id)
        async with read_transaction(self.engine) as connection:
            return await read_observation(connection, identity)

    async def observe_sop(
        self, receipt_id: str, evaluation_id: str, input: EvaluationInput
    ) -> SourceObservationReceipt:
        async with write_transaction(self.engine) as connection:
            return await self.observe_sop_on(connection, receipt_id, evaluation_id, input)

    async def observe_sop_on(
        self, connection: AsyncConnection, receipt_id: str, evaluation_id: str, input: EvaluationInput
    ) -> SourceObservationReceipt:
        """Produce and verify a source using the caller's transaction."""
        if not connection.in_transaction():
            raise ValueError("Source production needs an active transaction.")
        identity, native = checked_id(receipt_id), checked_id(evaluation_id)
        inp = EvaluationInput.model_validate(source_document(input))
        request = write_stable_json(
            {
                "operation": CHECK_SOP,
                "evaluation_id": native,
                "input": inp.model_dump(mode="json"),
                "resolver_id": self._resolver.resolver_id,
                "source_rules": self._resolver.source_rules,
            }
        )
        version = await _current_revision(connection, inp.state)
        known = await read_observation(connection, identity)
        if known is not None:
            return self._same_request(known, request)
        if version != inp.state.state_version:
            raise PersistenceError(
                "OBSERVATION_STALE_STATE", "production requires exact current State"
            )
        state = state_from_row(await read_state_row(connection, inp.state))
        reader = await sop_sources(connection, state, inp, self._resolver)

        def produce(sync: Connection) -> SopEvaluation:
            context = None if self._dt is None else observed_context_service(sync, state, self._dt)
            if context is not None:
                for ref in inp.dt_contexts:
                    context.check_saved_context(ref)
            artifact = evaluate_sop(
                native, inp, saved_state=state, source_reader=reader, context_service=context
            )
            return recompute_sop_evaluation(
                artifact, saved_state=state, source_reader=reader, context_service=context
            )

        artifact = await connection.run_sync(produce)
        return await self._append(connection, identity, request, artifact)


    async def observe_dt(self, receipt_id: str, query: ContextQuery) -> SourceObservationReceipt:
        async with write_transaction(self.engine) as connection:
            return await self.observe_dt_on(connection, receipt_id, query)

    async def observe_dt_on(
        self, connection: AsyncConnection, receipt_id: str, query: ContextQuery
    ) -> SourceObservationReceipt:
        """Produce and verify a source using the caller's transaction."""
        if not connection.in_transaction():
            raise ValueError("Source production needs an active transaction.")
        identity = checked_id(receipt_id)
        selected = parse_context_query(source_document(query))
        request = write_stable_json(
            {"operation": READ_DIGITAL_TWIN, "query": selected.model_dump(mode="json")}
        )
        if self._dt is None:
            raise PersistenceError("DT_DEPENDENCY_UNAVAILABLE", "installed permissions required")
        dependencies = self._dt
        version = await _current_revision(connection, selected.state)
        known = await read_observation(connection, identity)
        if known is not None:
            return self._same_request(known, request)
        if version != selected.state.state_version:
            raise PersistenceError(
                "OBSERVATION_STALE_STATE", "production requires exact current State"
            )
        state = state_from_row(await read_state_row(connection, selected.state))
        artifact = await connection.run_sync(
            lambda sync: observed_context_service(sync, state, dependencies).retrieve(selected)
        )
        original = await self._append(connection, identity, request, artifact)

        def verify(sync: Connection) -> None:
            assert isinstance(original.reference, DtContextArtifactRef)
            service = observed_context_service(sync, state, dependencies)
            verified = service.check_saved_context(original.reference)
            if artifact_identity(verified)[0] != artifact_identity(artifact)[0]:
                raise PersistenceError(
                    OBSERVATION_SOURCE_MISMATCH, "The Digital Twin source changed during the read."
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
            raise ValueError("Provide distinct read record IDs and say whether the state is current or earlier.")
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
        """Check saved sources inside the caller's transaction.

        Writers must independently lock/CAS their actual head and use this view
        within that operation. This method neither commits nor acquires that lock.
        """
        if connection.engine is not self.engine or not connection.in_transaction():
            raise ValueError("Checking sources requires an active transaction from the installed store.")
        ids = tuple(checked_id(identity) for identity in receipt_ids)
        expected = parse_state_binding(source_document(basis))
        if not ids or len(set(ids)) != len(ids) or position not in ("current", "historical"):
            raise ValueError("Provide distinct read record IDs and say whether the state is current or earlier.")
        state = state_from_row(await read_state_row(connection, expected))
        if position == "current":
            version: int = (
                await connection.execute(
                    select(incident_heads.c.state_version).where(
                        incident_scope(incident_heads, expected.run_id, expected.incident_id),
                    )
                )
            ).scalar_one()
            if version != expected.state_version:
                raise PersistenceError("OBSERVATION_STALE_STATE", "view is not current State")
        receipts = []
        for identity in ids:
            receipt = await read_observation(connection, identity)
            if receipt is None or receipt.basis != expected:
                raise PersistenceError(
                    SOURCE_READ_RECORD_MISMATCH, "The saved source read is missing or belongs to a different incident state."
                )
            receipts.append(receipt)
        context_refs = tuple(
            r.reference for r in receipts if isinstance(r.reference, DtContextArtifactRef)
        )
        readers = []
        map_bytes_by_revision = {}
        for receipt in receipts:
            artifact = receipt.artifact
            if isinstance(artifact, SopEvaluation):
                if not set(artifact.input.dt_contexts).issubset(context_refs):
                    raise PersistenceError(
                        "OBSERVATION_DEPENDENCY_MISSING", "The installed Digital Twin sources and access checker are required."
                    )
                reader = await sop_sources(connection, state, artifact.input, self._resolver)
                readers.append(reader)
                await connection.run_sync(_verify_sop, state, artifact, reader, self._dt)
                references = artifact.input.map_refs
            else:
                if self._dt is None:
                    raise PersistenceError(
                        "DT_DEPENDENCY_UNAVAILABLE", "The installed permission checker is required."
                    )
                assert isinstance(receipt.reference, DtContextArtifactRef)
                await connection.run_sync(_verify_dt, state, artifact, receipt.reference, self._dt)
                references = (artifact.query.map_ref,)
            for reference in references:
                source = await registered_source(
                    connection,
                    reference.schema_id,
                    reference.map_id,
                    reference.map_revision,
                )
                if source is None:
                    raise PersistenceError(
                        "OBSERVATION_SOURCE_MISSING", "The registered map is unavailable."
                    )
                map_bytes_by_revision[(reference.map_id, reference.map_revision)] = (
                    source.document
                )

        # These callbacks are never used without an installed Digital Twin policy.
        def unavailable() -> str:
            raise PersistenceError(
                "DT_DEPENDENCY_UNAVAILABLE", "Install the service that reads the Digital Twin source."
            )

        return VerifiedObservationView(
            receipts=tuple(receipts),
            basis=expected,
            state=incident_state_json_bytes(state),
            map_bytes_by_revision=map_bytes_by_revision,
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
                native_id=native,
                hash_value=ref.artifact_hash.value,
                hash_algorithm=ref.artifact_hash.hash_algorithm,
                json_format=ref.artifact_hash.json_format,
                hash_fields=ref.artifact_hash.hash_fields,
                document=raw,
                storage_sha256=hash_bytes(raw),
                request_document=request,
                request_sha256=hash_bytes(request),
            )
        )
        receipt = await read_observation(connection, receipt_id)
        assert receipt is not None
        return receipt
