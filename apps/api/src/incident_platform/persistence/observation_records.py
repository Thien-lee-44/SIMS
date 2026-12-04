"""Checked immutable production receipts; an observation is never a State acceptance."""

from dataclasses import dataclass
from typing import cast

from pydantic import JsonValue, TypeAdapter
from sqlalchemy import select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.source_operations import CHECK_SOP, READ_DIGITAL_TWIN
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import load_dt_context_json, parse_dt_context
from incident_platform.digital_twin.context_model import DT_CONTEXT_SCHEMA_ID
from incident_platform.persistence.associations import (
    AuditArtifact,
    AuditReference,
    artifact_identity,
)
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.persistence.records import checked_bytes, checked_id
from incident_platform.persistence.schema import source_observations
from incident_platform.sop.evaluation import load_sop_evaluation_json, parse_sop_evaluation
from incident_platform.sop.evaluation_model import SOP_EVALUATION_SCHEMA_ID, SopEvaluation
from incident_platform.state.binding import StateBinding


@dataclass(frozen=True)
class SourceObservationReceipt:
    receipt_id: str
    basis: StateBinding
    reference: AuditReference
    artifact: AuditArtifact
    request_document: bytes


def observation_from_row(row: RowMapping) -> SourceObservationReceipt:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    request = checked_bytes(cast(bytes, row["request_document"]), cast(str, row["request_sha256"]))
    family = row["schema_id"]
    if family == SOP_EVALUATION_SCHEMA_ID:
        artifact: AuditArtifact = load_sop_evaluation_json(raw)
    elif family == DT_CONTEXT_SCHEMA_ID:
        artifact = load_dt_context_json(raw)
    else:
        raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "the saved source has an unknown record type")
    expected_bytes, ref, basis = artifact_identity(artifact)
    native = artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
    expected = (
        basis.run_id,
        basis.incident_id,
        basis.state_version,
        basis.state_hash.value,
        artifact.schema_id,
        native,
    )
    actual = tuple(
        row[k]
        for k in (
            "run_id",
            "incident_id",
            "state_version",
            "state_hash",
            "schema_id",
            "native_id",
        )
    )
    if (
        raw != expected_bytes
        or expected != actual
        or any(
            getattr(ref.artifact_hash, key) != row[column]
            for key, column in (
                ("value", "hash_value"),
                ("hash_algorithm", "hash_algorithm"),
                ("json_format", "json_format"),
                ("hash_fields", "hash_fields"),
            )
        )
    ):
        raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "the index does not match the saved source record")
    # The reader compares the stored request with the bytes from the checked fields.
    document = TypeAdapter(dict[str, JsonValue]).validate_python(strict_json_loads(request))
    if write_stable_json(document) != request:
        raise PersistenceError(STORAGE_INTEGRITY_MISMATCH, "The saved request bytes do not match the checked request.")
    expected_request: dict[str, JsonValue] = (
        {
            "operation": CHECK_SOP,
            "evaluation_id": artifact.evaluation_id,
            "input": document.get("input"),
            "resolver_id": artifact.input.resolver_id,
            "source_rules": artifact.input.source_rules,
        }
        if isinstance(artifact, SopEvaluation)
        else {"operation": READ_DIGITAL_TWIN, "query": document.get("query")}
    )
    if write_stable_json(expected_request) != request:
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "observation differs from production request"
        )
    # The production request keeps original array order; the artifact has
    # schema-declared set normalization. Compare through the existing exact
    # JSON encoding keeps booleans distinct from numbers.
    candidate = artifact.model_dump(mode="json")
    try:
        if isinstance(artifact, SopEvaluation):
            candidate["input"] = document["input"]
            reconstructed: AuditArtifact = parse_sop_evaluation(candidate)
        else:
            candidate["query"] = document["query"]
            reconstructed = parse_dt_context(candidate)
    except (ArtifactRejectedError, ValueError, TypeError) as exc:
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "production selectors are invalid"
        ) from exc
    if artifact_identity(reconstructed)[0] != raw:
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "production selectors differ from observation"
        )
    return SourceObservationReceipt(checked_id(row["receipt_id"]), basis, ref, artifact, request)


async def read_observation(connection: AsyncConnection, receipt_id: str) -> SourceObservationReceipt | None:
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
