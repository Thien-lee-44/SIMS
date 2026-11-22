"""Checked immutable production receipts; an observation is never a State acceptance."""

from dataclasses import dataclass
from typing import cast

import rfc8785
from pydantic import JsonValue, TypeAdapter
from sqlalchemy.engine import RowMapping

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import load_dt_context_json, parse_dt_context
from incident_platform.persistence.associations import (
    AuditArtifact,
    AuditReference,
    artifact_identity,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import checked_bytes, checked_id
from incident_platform.sop.evaluation import load_sop_evaluation_json, parse_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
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
    if family == "sop_evaluation":
        artifact: AuditArtifact = load_sop_evaluation_json(raw)
    elif family == "dt_context":
        artifact = load_dt_context_json(raw)
    else:
        raise PersistenceError("STORAGE_INTEGRITY_MISMATCH", "unknown owned observation family")
    canonical, ref, basis = artifact_identity(artifact)
    native = artifact.evaluation_id if isinstance(artifact, SopEvaluation) else artifact.context_id
    expected = (
        basis.run_id,
        basis.incident_id,
        basis.state_version,
        basis.state_hash.value,
        artifact.schema_id,
        artifact.schema_version,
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
            "schema_version",
            "native_id",
        )
    )
    if (
        raw != canonical
        or expected != actual
        or any(
            getattr(ref.artifact_hash, key) != row[column]
            for key, column in (
                ("value", "hash_value"),
                ("hash_algorithm", "hash_algorithm"),
                ("canonicalization_id", "canonicalization_id"),
                ("projection_id", "projection_id"),
            )
        )
    ):
        raise PersistenceError("STORAGE_INTEGRITY_MISMATCH", "owned observation index mismatch")
    # Requests are retained exact canonical bytes, not executable metadata.
    document = TypeAdapter(dict[str, JsonValue]).validate_python(strict_json_loads(request))
    if rfc8785.dumps(document) != request:
        raise PersistenceError("STORAGE_INTEGRITY_MISMATCH", "noncanonical production request")
    expected_request: dict[str, JsonValue] = (
        {
            "operation": "sop_evaluate",
            "evaluation_id": artifact.evaluation_id,
            "input": document.get("input"),
            "resolver_id": artifact.input.resolver_id,
            "resolver_rules_version": artifact.input.resolver_rules_version,
        }
        if isinstance(artifact, SopEvaluation)
        else {"operation": "dt_retrieve", "query": document.get("query")}
    )
    if rfc8785.dumps(expected_request) != request:
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH", "observation differs from production request"
        )
    # The production request preserves original array order; the artifact has
    # schema-declared set normalization. Compare through the existing exact
    # canonicalizer, never Python equality (which conflates booleans/numbers).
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
            "STORAGE_INTEGRITY_MISMATCH", "production selectors are invalid"
        ) from exc
    if artifact_identity(reconstructed)[0] != raw:
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH", "production selectors differ from observation"
        )
    return SourceObservationReceipt(checked_id(row["receipt_id"]), basis, ref, artifact, request)
