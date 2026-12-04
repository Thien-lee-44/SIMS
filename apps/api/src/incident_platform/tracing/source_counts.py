"""Count checked sources and the references sent to the model."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, TypedDict

from incident_platform.contracts.raw_evidence import RAW_EVIDENCE_PROMPT_FIELD
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    READ_DIGITAL_TWIN,
)

Requirement = Literal["required", "not_required", "indeterminate"]
Category = Literal["evidence_records", "sop", "sop_evaluation", "digital_twin"]
Stage = Literal["reasoning_request_built", "verifier_request_built"]
_LOG = logging.getLogger(__name__)
_ENABLED = ContextVar("source_counts", default=False)


class SourcePresence(TypedDict):
    requirement: Requirement
    verified_count: int | None
    sent_count: int | None
    status: str


@contextmanager
def observe_source_context() -> Iterator[None]:
    token = _ENABLED.set(True)
    try:
        yield
    finally:
        _ENABLED.reset(token)


def source_context_enabled() -> bool:
    return _ENABLED.get() and _LOG.isEnabledFor(logging.DEBUG)


def source_presence(
    requirement: Requirement, verified: int | None, sent: int | None,
) -> SourcePresence:
    if verified is None or sent is None:
        status = "indeterminate"
    elif sent:
        status = "present" if sent == verified else "sent_count_differs"
    elif verified:
        status = "verified_not_sent"
    else:
        status = "not_required" if requirement == "not_required" else "absent"
    return {"requirement": requirement, "verified_count": verified,
            "sent_count": sent, "status": status}


def _rows(value: object) -> list[object] | None:
    return value if isinstance(value, list) else None


def _object(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _count_source_reads(value: object, operations: frozenset[str]) -> int | None:
    rows = _rows(value)
    if rows is None:
        return None
    return sum(any(_object(row).get("operation") == operation for operation in operations) for row in rows)


def count_reasoning_sources(payload: str) -> dict[Category, int | None]:
    material = _object(json.loads(payload))
    evidence = material.get(RAW_EVIDENCE_PROMPT_FIELD, material.get("stored_evidence_records", []))
    records = _rows(evidence)
    observations = material.get("source_observations")
    return {
        "evidence_records": len(records) if records is not None else None,
        "sop": _count_source_reads(observations, frozenset({CHECK_SOP, CHECK_SOP_MISSING})),
        "sop_evaluation": _count_source_reads(observations, frozenset({CHECK_SOP})),
        "digital_twin": _count_source_reads(observations, frozenset({READ_DIGITAL_TWIN})),
    }


def _count_claim_refs(value: object, field: str) -> int | None:
    claims = _rows(value)
    if claims is None:
        return None
    members = [_rows(_object(claim).get(field)) for claim in claims]
    if any(rows is None for rows in members):
        return None
    return sum(len(rows) for rows in members if rows is not None)


def count_verifier_sources(payload: str) -> dict[Category, int | None]:
    material = _object(json.loads(payload))
    if "claim_material" in material:
        claims = _object(material.get("claim_material")).get("claims")
        fields = ("evidence_indices", "sop_indices", "context_indices")
    else:
        serialized = material.get("claim_material_json")
        claims = json.loads(serialized) if isinstance(serialized, str) else None
        fields = ("evidence", "sops", "contexts")
    return {"evidence_records": _count_claim_refs(claims, fields[0]),
            "sop": _count_claim_refs(claims, fields[1]),
            "digital_twin": _count_claim_refs(claims, fields[2])}


def log_source_context(
    stage: Stage, categories: dict[Category, SourcePresence], *, count_basis: Literal[
        "verified_records_and_current_receipts", "authenticated_claim_source_memberships",
    ],
) -> None:
    _LOG.debug("source_context_trace %s", json.dumps({
        "stage": stage, "count_basis": count_basis,
        "categories": categories,
    }, sort_keys=True))
