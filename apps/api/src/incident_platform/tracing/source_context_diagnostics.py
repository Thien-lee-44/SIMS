"""Local count-only projections of authenticated and exact request material."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, TypedDict

Requirement = Literal["required", "not_required", "indeterminate"]
Category = Literal["evidence_records", "sop", "sop_evaluation", "digital_twin"]
Stage = Literal["reasoning_request_built", "verifier_request_built"]
_LOG = logging.getLogger(__name__)
_ENABLED = ContextVar("source_context_diagnostics", default=False)


class SourcePresence(TypedDict):
    requirement: Requirement
    authenticated_count: int | None
    projected_count: int | None
    status: str


@contextmanager
def observe_source_context() -> Iterator[None]:
    token = _ENABLED.set(True)
    try:
        yield
    finally:
        _ENABLED.reset(token)


def source_context_enabled() -> bool:
    return _ENABLED.get()


def source_presence(
    requirement: Requirement, authenticated: int | None, projected: int | None,
) -> SourcePresence:
    if authenticated is None or projected is None:
        status = "indeterminate"
    elif projected:
        status = "present" if projected == authenticated else "projected_count_differs"
    elif authenticated:
        status = "authenticated_not_projected"
    else:
        status = "not_required" if requirement == "not_required" else "absent"
    return {"requirement": requirement, "authenticated_count": authenticated,
            "projected_count": projected, "status": status}


def _rows(value: object) -> list[object] | None:
    return value if isinstance(value, list) else None


def _object(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _receipt_count(value: object, operations: frozenset[str]) -> int | None:
    rows = _rows(value)
    if rows is None:
        return None
    return sum(any(_object(row).get("operation") == operation for operation in operations) for row in rows)


def reasoning_projected(payload: str) -> dict[Category, int | None]:
    material = _object(json.loads(payload))
    evidence = material.get("raw_evidence", material.get("canonical_evidence_records", []))
    records = _rows(evidence)
    receipts = material.get("source_observations")
    return {
        "evidence_records": len(records) if records is not None else None,
        "sop": _receipt_count(receipts, frozenset({"sop_evaluate", "sop_missing"})),
        "sop_evaluation": _receipt_count(receipts, frozenset({"sop_evaluate"})),
        "digital_twin": _receipt_count(receipts, frozenset({"dt_retrieve"})),
    }


def _memberships(value: object, field: str) -> int | None:
    claims = _rows(value)
    if claims is None:
        return None
    members = [_rows(_object(claim).get(field)) for claim in claims]
    if any(rows is None for rows in members):
        return None
    return sum(len(rows) for rows in members if rows is not None)


def verifier_projected(payload: str) -> dict[Category, int | None]:
    material = _object(json.loads(payload))
    if material.get("schema_version") == "2.0.0":
        claims = _object(material.get("claim_material")).get("claims")
        fields = ("evidence_indices", "sop_indices", "context_indices")
    elif material.get("schema_version") == "1.0.0":
        serialized = material.get("claim_material_json")
        claims = json.loads(serialized) if isinstance(serialized, str) else None
        fields = ("evidence", "sops", "contexts")
    else:
        claims, fields = None, ("evidence", "sops", "contexts")
    return {"evidence_records": _memberships(claims, fields[0]),
            "sop": _memberships(claims, fields[1]),
            "digital_twin": _memberships(claims, fields[2])}


def log_source_context(
    stage: Stage, categories: dict[Category, SourcePresence], *, count_basis: Literal[
        "verified_records_and_current_receipts", "authenticated_claim_source_memberships",
    ],
) -> None:
    _LOG.warning("source_context_trace %s", json.dumps({
        "schema_id": "observed_source_context_trace", "schema_version": "1.0.0",
        "stage": stage, "count_basis": count_basis,
        "categories": categories,
    }, sort_keys=True))
