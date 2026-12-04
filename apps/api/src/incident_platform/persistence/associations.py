"""Save checked source links and read the source records for a past state."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

from sqlalchemy import and_, insert, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.sql import Select

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    EvaluationRef,
    MapReference,
)
from incident_platform.contracts.errors import INPUT_IDENTITY_MISMATCH
from incident_platform.digital_twin.context import (
    dt_context_json_bytes,
    hash_dt_context,
    load_dt_context_json,
)
from incident_platform.digital_twin.context_interfaces import ContextPolicyProvider
from incident_platform.digital_twin.context_model import DT_CONTEXT_SCHEMA_ID, DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.digital_twin.state_updates import (
    DtContextTransition,
    apply_dt_context_delta,
)
from incident_platform.persistence.artifacts import inspect_artifact, saved_record_kind
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.persistence.evidence import evidence_from_row
from incident_platform.persistence.records import (
    SavedArtifact,
    StateCommitReceipt,
    checked_bytes,
    checked_id,
)
from incident_platform.persistence.schema import (
    accepted_delta_artifacts,
    accepted_sop_item_bindings,
    saved_artifacts,
    source_versions,
    state_versions,
    stored_evidence,
)
from incident_platform.sop.definition_model import RequirementRef, SopDefinition
from incident_platform.sop.evaluation import (
    hash_sop_evaluation,
    load_sop_evaluation_json,
    sop_evaluation_json_bytes,
)
from incident_platform.sop.evaluation_model import SOP_EVALUATION_SCHEMA_ID, SopEvaluation
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    EvidenceSourceRef,
    SopSourceRef,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.loader import load_incident_state_json
from incident_platform.state.model import IncidentState

AuditArtifact = SopEvaluation | DtContext
AuditReference = EvaluationRef | DtContextArtifactRef


@dataclass(frozen=True)
class SopResolverIdentity:
    """Identify the source reader and rules chosen by the application."""

    resolver_id: str
    source_rules: str

    def __post_init__(self) -> None:
        checked_id(self.resolver_id)
        checked_id(self.source_rules)


class SavedContextReader(Protocol):
    """Read the saved context from the application store independently of the command."""

    def load_context(self, reference: DtContextArtifactRef) -> object | None: ...


@dataclass(frozen=True)
class DtVerificationDependencies:
    context_reader: SavedContextReader
    policy: ContextPolicyProvider
    clock: Callable[[], str]
    new_context_id: Callable[[], str]


@dataclass(frozen=True)
class AcceptedAuditArtifact:
    receipt: StateCommitReceipt
    artifact: AuditArtifact
    reference: AuditReference


def artifact_identity(artifact: AuditArtifact) -> tuple[bytes, AuditReference, StateBinding]:
    if isinstance(artifact, SopEvaluation):
        return (
            sop_evaluation_json_bytes(artifact),
            EvaluationRef(
                schema_id="sop_evaluation",
                evaluation_id=artifact.evaluation_id,
                artifact_hash=hash_sop_evaluation(artifact),
            ),
            artifact.input.state,
        )
    return (
        dt_context_json_bytes(artifact),
        DtContextArtifactRef(
            schema_id="dt_context",
            context_id=artifact.context_id,
            artifact_hash=hash_dt_context(artifact),
        ),
        artifact.query.state,
    )


def association_from_row(row: RowMapping) -> AuditArtifact:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    family = row["schema_id"]
    if family == SOP_EVALUATION_SCHEMA_ID:
        artifact: AuditArtifact = load_sop_evaluation_json(raw)
    elif family == DT_CONTEXT_SCHEMA_ID:
        artifact = load_dt_context_json(raw)
    else:
        raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "invalid accepted artifact family")
    expected_bytes, reference, binding = artifact_identity(artifact)
    native_id = (
        reference.evaluation_id if isinstance(reference, EvaluationRef) else reference.context_id
    )
    if (
        raw != expected_bytes
        or (
            native_id,
            binding.run_id,
            binding.incident_id,
            binding.state_version,
            binding.state_version + 1,
        )
        != (
            row["native_id"],
            row["run_id"],
            row["incident_id"],
            row["input_state_version"],
            row["accepted_state_version"],
        )
        or tuple(
            getattr(reference.artifact_hash, key)
            for key in ("value", "hash_algorithm", "json_format", "hash_fields")
        )
        != tuple(
            row[key]
            for key in ("hash_value", "hash_algorithm", "json_format", "hash_fields")
        )
    ):
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH,
            "accepted artifact index differs from its complete document",
        )
    return artifact


async def association_row(
    connection: AsyncConnection, receipt: StateCommitReceipt
) -> RowMapping | None:
    return (
        (
            await connection.execute(
                select(accepted_delta_artifacts).where(
                    accepted_delta_artifacts.c.run_id == receipt.after.run_id,
                    accepted_delta_artifacts.c.incident_id == receipt.after.incident_id,
                    accepted_delta_artifacts.c.accepted_state_version
                    == receipt.after.state_version,
                )
            )
        )
        .mappings()
        .one_or_none()
    )


async def save_association(
    connection: AsyncConnection, receipt: StateCommitReceipt, artifact: AuditArtifact
) -> None:
    raw, reference, binding = artifact_identity(artifact)
    if binding != receipt.before:
        raise PersistenceError(INPUT_IDENTITY_MISMATCH, "audit basis differs from accepted Delta")
    native_id = (
        reference.evaluation_id if isinstance(reference, EvaluationRef) else reference.context_id
    )
    digest = reference.artifact_hash
    await connection.execute(
        insert(accepted_delta_artifacts).values(
            run_id=binding.run_id,
            incident_id=binding.incident_id,
            accepted_state_version=receipt.after.state_version,
            input_state_version=binding.state_version,
            schema_id=artifact.schema_id,
            native_id=native_id,
            hash_value=digest.value,
            hash_algorithm=digest.hash_algorithm,
            json_format=digest.json_format,
            hash_fields=digest.hash_fields,
            document=raw,
            storage_sha256=hash_bytes(raw),
        )
    )
    if isinstance(artifact, SopEvaluation) and artifact.input.item_bindings:
        await connection.execute(
            insert(accepted_sop_item_bindings),
            [
                {
                    "run_id": binding.run_id,
                    "incident_id": binding.incident_id,
                    "accepted_state_version": receipt.after.state_version,
                    "schema_id": artifact.schema_id,
                    "sop_id": item.requirement_ref.sop_id,
                    "step_set": item.requirement_ref.step_set,
                    "step_id": item.requirement_ref.step_id,
                    "requirement_id": item.requirement_ref.requirement_id,
                    "missing_information_id": item.missing_information_id,
                }
                for item in artifact.input.item_bindings
            ],
        )


def _source_query(schema_id: str, source_id: str, data_version: str) -> Select[tuple[object, ...]]:
    return (
        select(saved_artifacts)
        .join(source_versions, source_versions.c.artifact_id == saved_artifacts.c.artifact_id)
        .where(
            source_versions.c.schema_id == schema_id,
            source_versions.c.source_id == source_id,
            source_versions.c.data_version == data_version,
        )
    )


def _source_record(
    row: RowMapping | None, schema_id: str, source_id: str, data_version: str
) -> SavedArtifact | None:
    if row is None:
        return None
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    parsed = inspect_artifact(raw)
    kind = saved_record_kind(getattr(parsed, "schema_id", None))
    actual = (
        (parsed.sop_id, parsed.step_set)
        if isinstance(parsed, SopDefinition)
        else (parsed.map_id, parsed.map_revision)
        if isinstance(parsed, DigitalTwinMap)
        else None
    )
    if (
        actual != (source_id, data_version)
        or kind != schema_id
        or row["schema_id"] != kind
    ):
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "controlled source index differs from saved bytes"
        )
    return SavedArtifact(
        cast(str, row["artifact_id"]),
        cast(str | None, row["run_id"]),
        schema_id,
        raw,
        cast(str, row["storage_sha256"]),
    )


async def registered_source(
    connection: AsyncConnection, schema_id: str, source_id: str, data_version: str
) -> SavedArtifact | None:
    row = (
        (await connection.execute(_source_query(schema_id, source_id, data_version)))
        .mappings()
        .one_or_none()
    )
    return _source_record(row, schema_id, source_id, data_version)


class SavedSopHistory:
    """Index the accepted procedure checks for one saved state."""

    def __init__(self, artifacts: tuple[SopEvaluation, ...]) -> None:
        self._requirements: dict[RequirementRef, list[bytes]] = {}
        self._items: dict[str, list[bytes]] = {}
        self._evaluations: dict[str, bytes] = {}
        for artifact in artifacts:
            raw = sop_evaluation_json_bytes(artifact)
            self._evaluations[artifact.evaluation_id] = raw
            for item in artifact.input.item_bindings:
                self._requirements.setdefault(item.requirement_ref, []).append(raw)
                self._items.setdefault(item.missing_information_id, []).append(raw)

    def for_requirement(self, reference: RequirementRef) -> tuple[bytes, ...]:
        return tuple(self._requirements.get(reference, ()))

    def for_missing_id(self, missing_information_id: str) -> tuple[bytes, ...]:
        return tuple(self._items.get(missing_information_id, ()))

    def evaluation_json(self, reference: EvaluationRef) -> bytes | None:
        return self._evaluations.get(reference.evaluation_id)


async def load_sop_history(
    connection: AsyncConnection, binding: StateBinding
) -> SavedSopHistory:
    rows = (
        (
            await connection.execute(
                select(
                    accepted_delta_artifacts,
                    state_versions.c.document.label("input_document"),
                    state_versions.c.storage_sha256.label("input_checksum"),
                    state_versions.c.state_hash.label("input_hash"),
                )
                .join(
                    state_versions,
                    and_(
                        accepted_delta_artifacts.c.run_id == state_versions.c.run_id,
                        accepted_delta_artifacts.c.incident_id == state_versions.c.incident_id,
                        accepted_delta_artifacts.c.input_state_version
                        == state_versions.c.state_version,
                    ),
                )
                .where(
                    accepted_delta_artifacts.c.run_id == binding.run_id,
                    accepted_delta_artifacts.c.incident_id == binding.incident_id,
                    accepted_delta_artifacts.c.accepted_state_version <= binding.state_version,
                    accepted_delta_artifacts.c.schema_id == SOP_EVALUATION_SCHEMA_ID,
                )
                .order_by(accepted_delta_artifacts.c.accepted_state_version)
            )
        )
        .mappings()
        .all()
    )
    index_rows = (
        (
            await connection.execute(
                select(accepted_sop_item_bindings).where(
                    accepted_sop_item_bindings.c.run_id == binding.run_id,
                    accepted_sop_item_bindings.c.incident_id == binding.incident_id,
                    accepted_sop_item_bindings.c.accepted_state_version <= binding.state_version,
                )
            )
        )
        .mappings()
        .all()
    )
    indexes: dict[int, set[tuple[str, str, str, str, str]]] = {}
    for item in index_rows:
        indexes.setdefault(cast(int, item["accepted_state_version"]), set()).add(
            (
                cast(str, item["sop_id"]),
                cast(str, item["step_set"]),
                cast(str, item["step_id"]),
                cast(str, item["requirement_id"]),
                cast(str, item["missing_information_id"]),
            )
        )
    artifacts = []
    for row in rows:
        artifact = cast(SopEvaluation, association_from_row(row))
        actual = bind_incident_state(
            load_incident_state_json(
                checked_bytes(cast(bytes, row["input_document"]), cast(str, row["input_checksum"]))
            )
        )
        if actual != artifact.input.state or actual.state_hash.value != row["input_hash"]:
            raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The saved audit refers to a different incident state.")
        # Read the whole index, then verify exact completeness including known items
        # that produced no missing_item_links. Generic retention cannot enter this join.
        expected = {
            (
                b.requirement_ref.sop_id,
                b.requirement_ref.step_set,
                b.requirement_ref.step_id,
                b.requirement_ref.requirement_id,
                b.missing_information_id,
            )
            for b in artifact.input.item_bindings
        }
        found = indexes.get(cast(int, row["accepted_state_version"]), set())
        if found != expected:
            raise PersistenceError(
                STORAGE_INTEGRITY_MISMATCH, "The procedure index is missing saved requirement links."
            )
        artifacts.append(artifact)
    return SavedSopHistory(tuple(artifacts))


class DatabaseSopSources:
    def __init__(
        self,
        identity: SopResolverIdentity,
        binding: StateBinding,
        sops: dict[tuple[str, str], bytes],
        evidence: dict[tuple[str, str], bytes],
        history: SavedSopHistory,
    ) -> None:
        self.resolver_id = identity.resolver_id
        self.source_rules = identity.source_rules
        self._binding, self._sops, self._evidence, self._history = binding, sops, evidence, history

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self._sops.get((reference.sop_id, reference.step_set))

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self._evidence.get((reference.run_id, reference.evidence_id))

    def history_for(self, state: StateBinding) -> SavedSopHistory:
        if state != self._binding:
            raise PersistenceError(
                INPUT_IDENTITY_MISMATCH, "source view belongs to another State"
            )
        return self._history


async def sop_sources(
    connection: AsyncConnection,
    state: IncidentState,
    inp: EvaluationInput,
    identity: SopResolverIdentity,
) -> DatabaseSopSources:
    binding = bind_incident_state(state)
    if binding != inp.state:
        raise PersistenceError(INPUT_IDENTITY_MISMATCH, "evaluation basis differs from State")
    return await state_source_reader(connection, state, inp.sop_sources, identity)


async def state_source_reader(
    connection: AsyncConnection,
    state: IncidentState,
    references: tuple[SopSourceRef, ...],
    identity: SopResolverIdentity,
) -> DatabaseSopSources:
    """Supply saved evidence and history with the selected procedure sources."""
    binding = bind_incident_state(state)
    sops = {}
    for ref in references:
        source = await registered_source(
            connection, ref.schema_id, ref.sop_id, ref.step_set
        )
        if source is not None:
            sops[(ref.sop_id, ref.step_set)] = source.document
    evidence = {}
    if state.evidence_refs:
        rows = (
            (
                await connection.execute(
                    select(stored_evidence).where(
                        stored_evidence.c.run_id == state.run_id,
                        stored_evidence.c.evidence_id.in_(
                            [r.evidence_id for r in state.evidence_refs]
                        ),
                    )
                )
            )
            .mappings()
            .all()
        )
        for row in rows:
            accepted = evidence_from_row(row)
            evidence[(accepted.delivery.run_id, accepted.record.evidence_id)] = cast(
                bytes, row["document"]
            )
    return DatabaseSopSources(
        identity, binding, sops, evidence, await load_sop_history(connection, binding)
    )


class _DatabaseContextSources:
    """Read sources only after the context service checks permissions."""

    def __init__(
        self, connection: Connection, state: IncidentState, reader: SavedContextReader
    ) -> None:
        self._connection, self._state, self._reader = connection, state, reader

    def load_state(self, binding: StateBinding) -> object | None:
        return self._state if bind_incident_state(self._state) == binding else None

    def load_map(self, reference: MapReference) -> object | None:
        row = (
            self._connection.execute(
                _source_query(
                    reference.schema_id, reference.map_id, reference.map_revision
                )
            )
            .mappings()
            .one_or_none()
        )
        source = _source_record(
            row, reference.schema_id, reference.map_id, reference.map_revision
        )
        return source.document if source is not None else None

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        return self._reader.load_context(reference)


def dt_context_service(
    connection: Connection,
    state: IncidentState,
    dependencies: DtVerificationDependencies,
    *, require_current_access: bool = False,
) -> ContextService:
    return ContextService(
        sources=_DatabaseContextSources(connection, state, dependencies.context_reader),
        policy=dependencies.policy,
        clock=dependencies.clock,
        new_context_id=dependencies.new_context_id,
        require_current_access=require_current_access,
    )


async def apply_dt_transition(
    connection: AsyncConnection,
    state: IncidentState,
    delta: StateDelta,
    reference: DtContextArtifactRef,
    dependencies: DtVerificationDependencies,
) -> DtContextTransition:
    # SQLAlchemy bridges synchronous domain ports on this same transaction; no
    # second connection, event loop, default policy or copied permission rules.
    return await connection.run_sync(
        lambda sync: apply_dt_context_delta(
            state, delta, reference, context_service=dt_context_service(sync, state, dependencies)
        )
    )
