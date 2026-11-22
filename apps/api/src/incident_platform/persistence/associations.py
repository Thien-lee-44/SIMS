"""Store-owned, source-recomputed audit retention and detached historical sources."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

from sqlalchemy import and_, insert, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.sql import Select

from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    DtSnapshotRef,
    EvaluationRef,
)
from incident_platform.digital_twin.context import (
    canonical_dt_context_bytes,
    hash_dt_context,
    load_dt_context_json,
)
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_ports import ContextPolicyProvider
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.model import DtSnapshot
from incident_platform.digital_twin.state_integration import (
    DtContextTransition,
    apply_dt_context_delta,
)
from incident_platform.persistence.artifacts import inspect_artifact
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.evidence import evidence_from_row
from incident_platform.persistence.records import (
    RetainedArtifact,
    StateCommitReceipt,
    checked_bytes,
    checked_id,
    storage_digest,
)
from incident_platform.persistence.schema import (
    accepted_delta_artifacts,
    accepted_sop_item_bindings,
    canonical_evidence,
    retained_artifacts,
    source_versions,
    state_versions,
)
from incident_platform.sop.evaluation import (
    canonical_sop_evaluation_bytes,
    hash_sop_evaluation,
    load_sop_evaluation_json,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    EvidenceSourceRef,
    SopSourceRef,
)
from incident_platform.sop.model import RequirementRef, SopDefinition
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import StateDelta
from incident_platform.state.loader import load_incident_state_json
from incident_platform.state.model import IncidentState

AuditArtifact = SopEvaluation | DtContext
AuditReference = EvaluationRef | DtContextArtifactRef


@dataclass(frozen=True)
class SopResolverIdentity:
    """Installed implementation identity, never selected from a candidate input."""

    resolver_id: str
    resolver_rules_version: str

    def __post_init__(self) -> None:
        checked_id(self.resolver_id)
        checked_id(self.resolver_rules_version)


class RetainedContextOwner(Protocol):
    """Application owner of the actual retained context, independent of the command."""

    def load_context(self, reference: DtContextArtifactRef) -> object | None: ...


@dataclass(frozen=True)
class DtVerificationDependencies:
    context_owner: RetainedContextOwner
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
            canonical_sop_evaluation_bytes(artifact),
            EvaluationRef(
                schema_id="sop_evaluation",
                schema_version=artifact.schema_version,
                evaluation_id=artifact.evaluation_id,
                artifact_hash=hash_sop_evaluation(artifact),
            ),
            artifact.input.state,
        )
    return (
        canonical_dt_context_bytes(artifact),
        DtContextArtifactRef(
            schema_id="dt_context",
            schema_version=artifact.schema_version,
            context_id=artifact.context_id,
            artifact_hash=hash_dt_context(artifact),
        ),
        artifact.query.state,
    )


def association_from_row(row: RowMapping) -> AuditArtifact:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    family = row["schema_id"]
    if family == "sop_evaluation":
        artifact: AuditArtifact = load_sop_evaluation_json(raw)
    elif family == "dt_context":
        artifact = load_dt_context_json(raw)
    else:
        raise PersistenceError("STORAGE_INTEGRITY_MISMATCH", "invalid accepted artifact family")
    canonical, reference, binding = artifact_identity(artifact)
    native_id = (
        reference.evaluation_id if isinstance(reference, EvaluationRef) else reference.context_id
    )
    if (
        raw != canonical
        or (
            artifact.schema_version,
            native_id,
            binding.run_id,
            binding.incident_id,
            binding.state_version,
            binding.state_version + 1,
        )
        != (
            row["schema_version"],
            row["native_id"],
            row["run_id"],
            row["incident_id"],
            row["input_state_version"],
            row["accepted_state_version"],
        )
        or tuple(
            getattr(reference.artifact_hash, key)
            for key in ("value", "hash_algorithm", "canonicalization_id", "projection_id")
        )
        != tuple(
            row[key]
            for key in ("hash_value", "hash_algorithm", "canonicalization_id", "projection_id")
        )
    ):
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH",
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


async def retain_association(
    connection: AsyncConnection, receipt: StateCommitReceipt, artifact: AuditArtifact
) -> None:
    raw, reference, binding = artifact_identity(artifact)
    if binding != receipt.before:
        raise PersistenceError("INPUT_IDENTITY_MISMATCH", "audit basis differs from accepted Delta")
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
            schema_version=artifact.schema_version,
            native_id=native_id,
            hash_value=digest.value,
            hash_algorithm=digest.hash_algorithm,
            canonicalization_id=digest.canonicalization_id,
            projection_id=digest.projection_id,
            document=raw,
            storage_sha256=storage_digest(raw),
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
                    "sop_data_version": item.requirement_ref.sop_data_version,
                    "step_id": item.requirement_ref.step_id,
                    "requirement_id": item.requirement_ref.requirement_id,
                    "missing_information_id": item.missing_information_id,
                }
                for item in artifact.input.item_bindings
            ],
        )


def _source_query(schema_id: str, source_id: str, data_version: str) -> Select[tuple[object, ...]]:
    return (
        select(retained_artifacts)
        .join(source_versions, source_versions.c.artifact_id == retained_artifacts.c.artifact_id)
        .where(
            source_versions.c.schema_id == schema_id,
            source_versions.c.source_id == source_id,
            source_versions.c.data_version == data_version,
        )
    )


def _source_record(
    row: RowMapping | None, schema_id: str, source_id: str, data_version: str
) -> RetainedArtifact | None:
    if row is None:
        return None
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    parsed = inspect_artifact(raw)
    actual = (
        (parsed.sop_id, parsed.sop_data_version)
        if isinstance(parsed, SopDefinition)
        else (parsed.dt_snapshot_id, parsed.dt_snapshot_version)
        if isinstance(parsed, DtSnapshot)
        else None
    )
    if (
        actual != (source_id, data_version)
        or parsed.model_dump()["schema_id"] != schema_id
        or (row["schema_id"], row["schema_version"])
        != (parsed.model_dump()["schema_id"], parsed.model_dump()["schema_version"])
    ):
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH", "controlled source index differs from retained bytes"
        )
    return RetainedArtifact(
        cast(str, row["artifact_id"]),
        cast(str | None, row["run_id"]),
        schema_id,
        cast(str, row["schema_version"]),
        raw,
        cast(str, row["storage_sha256"]),
    )


async def registered_source(
    connection: AsyncConnection, schema_id: str, source_id: str, data_version: str
) -> RetainedArtifact | None:
    row = (
        (await connection.execute(_source_query(schema_id, source_id, data_version)))
        .mappings()
        .one_or_none()
    )
    return _source_record(row, schema_id, source_id, data_version)


class CanonicalSopHistory:
    """Detached complete namespace history at a genuine committed acceptance position."""

    def __init__(self, artifacts: tuple[SopEvaluation, ...]) -> None:
        self._requirements: dict[RequirementRef, list[bytes]] = {}
        self._items: dict[str, list[bytes]] = {}
        self._evaluations: dict[str, bytes] = {}
        for artifact in artifacts:
            raw = canonical_sop_evaluation_bytes(artifact)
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


async def canonical_history(
    connection: AsyncConnection, binding: StateBinding
) -> CanonicalSopHistory:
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
                    accepted_delta_artifacts.c.schema_id == "sop_evaluation",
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
                cast(str, item["sop_data_version"]),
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
            raise PersistenceError("STORAGE_INTEGRITY_MISMATCH", "canonical audit State mismatch")
        # Read the whole index, then verify exact completeness including known items
        # that produced no missing_item_links. Generic retention cannot enter this join.
        expected = {
            (
                b.requirement_ref.sop_id,
                b.requirement_ref.sop_data_version,
                b.requirement_ref.step_id,
                b.requirement_ref.requirement_id,
                b.missing_information_id,
            )
            for b in artifact.input.item_bindings
        }
        found = indexes.get(cast(int, row["accepted_state_version"]), set())
        if found != expected:
            raise PersistenceError(
                "STORAGE_INTEGRITY_MISMATCH", "canonical SOP index is incomplete"
            )
        artifacts.append(artifact)
    return CanonicalSopHistory(tuple(artifacts))


class DatabaseSopSources:
    def __init__(
        self,
        identity: SopResolverIdentity,
        binding: StateBinding,
        sops: dict[tuple[str, str], bytes],
        evidence: dict[tuple[str, str], bytes],
        history: CanonicalSopHistory,
    ) -> None:
        self.resolver_id = identity.resolver_id
        self.resolver_rules_version = identity.resolver_rules_version
        self._binding, self._sops, self._evidence, self._history = binding, sops, evidence, history

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self._sops.get((reference.sop_id, reference.sop_data_version))

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self._evidence.get((reference.run_id, reference.evidence_id))

    def history_for(self, state: StateBinding) -> CanonicalSopHistory:
        if state != self._binding:
            raise PersistenceError(
                "INPUT_IDENTITY_MISMATCH", "source view belongs to another State"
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
        raise PersistenceError("INPUT_IDENTITY_MISMATCH", "evaluation basis differs from State")
    return await state_source_reader(connection, state, inp.sop_sources, identity)


async def state_source_reader(
    connection: AsyncConnection,
    state: IncidentState,
    references: tuple[SopSourceRef, ...],
    identity: SopResolverIdentity,
) -> DatabaseSopSources:
    """Owned Evidence/history plus explicit SOP sources, without inventing an evaluation."""
    binding = bind_incident_state(state)
    sops = {}
    for ref in references:
        source = await registered_source(
            connection, ref.schema_id, ref.sop_id, ref.sop_data_version
        )
        if source is not None:
            sops[(ref.sop_id, ref.sop_data_version)] = source.document
    evidence = {}
    if state.evidence_refs:
        rows = (
            (
                await connection.execute(
                    select(canonical_evidence).where(
                        canonical_evidence.c.run_id == state.run_id,
                        canonical_evidence.c.evidence_id.in_(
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
        identity, binding, sops, evidence, await canonical_history(connection, binding)
    )


class _DatabaseContextSources:
    """Lazy source reads preserve the context service's permission-first ordering."""

    def __init__(
        self, connection: Connection, state: IncidentState, owner: RetainedContextOwner
    ) -> None:
        self._connection, self._state, self._owner = connection, state, owner

    def load_state(self, binding: StateBinding) -> object | None:
        return self._state if bind_incident_state(self._state) == binding else None

    def load_snapshot(self, reference: DtSnapshotRef) -> object | None:
        row = (
            self._connection.execute(
                _source_query(
                    reference.schema_id, reference.dt_snapshot_id, reference.dt_snapshot_version
                )
            )
            .mappings()
            .one_or_none()
        )
        source = _source_record(
            row, reference.schema_id, reference.dt_snapshot_id, reference.dt_snapshot_version
        )
        return source.document if source is not None else None

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        return self._owner.load_context(reference)


def dt_context_service(
    connection: Connection,
    state: IncidentState,
    dependencies: DtVerificationDependencies,
    *, require_current_access: bool = False,
) -> ContextService:
    return ContextService(
        sources=_DatabaseContextSources(connection, state, dependencies.context_owner),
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
