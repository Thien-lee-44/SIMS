"""Observation receipt integrity and detached-port contracts; SQL evidence is separate."""

import json
from copy import deepcopy
from typing import cast

import pytest
import rfc8785
from full_output_fixtures import fixture
from sop_engine_fixtures import evidence
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import create_async_engine

from incident_platform.persistence import PersistenceError, SopResolverIdentity
from incident_platform.persistence.associations import artifact_identity
from incident_platform.persistence.observation_records import observation_from_row
from incident_platform.persistence.observation_view import _CombinedSopSources
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import storage_digest
from incident_platform.sop.evaluation import load_sop_evaluation_json


def observation_row(*, two_records: bool = False) -> dict[str, object]:
    value = fixture(
        records=[
            evidence({"samples": [{"flag": True}]}, suffix="z"),
            evidence({"samples": [{"flag": True}]}, suffix="a"),
        ]
        if two_records
        else None
    )
    raw_evaluation = value.sources.history.evaluation_json(value.context.sop_evaluations[0])
    assert raw_evaluation is not None
    artifact = load_sop_evaluation_json(raw_evaluation)
    raw, reference, basis = artifact_identity(artifact)
    request = rfc8785.dumps(
        {
            "operation": "sop_evaluate",
            "evaluation_id": artifact.evaluation_id,
            "input": artifact.input.model_dump(mode="json"),
            "resolver_id": artifact.input.resolver_id,
            "resolver_rules_version": artifact.input.resolver_rules_version,
        }
    )
    return {
        "receipt_id": "owned",
        "run_id": basis.run_id,
        "incident_id": basis.incident_id,
        "state_version": basis.state_version,
        "state_hash": basis.state_hash.value,
        "schema_id": artifact.schema_id,
        "schema_version": artifact.schema_version,
        "native_id": artifact.evaluation_id,
        "hash_value": reference.artifact_hash.value,
        "hash_algorithm": reference.artifact_hash.hash_algorithm,
        "canonicalization_id": reference.artifact_hash.canonicalization_id,
        "projection_id": reference.artifact_hash.projection_id,
        "document": raw,
        "storage_sha256": storage_digest(raw),
        "request_document": request,
        "request_sha256": storage_digest(request),
    }


def test_original_receipt_parsing_is_detached_and_not_a_state_commit() -> None:
    row = observation_row()
    first = observation_from_row(cast(RowMapping, row))
    assert first.receipt_id == "owned" and not hasattr(first, "after")
    assert observation_from_row(cast(RowMapping, deepcopy(row))) == first


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_id", "structured_output"),
        ("native_id", "other"),
        ("state_hash", "0" * 64),
        ("run_id", "other-run"),
        ("incident_id", "other-incident"),
        ("state_version", 987),
        ("hash_algorithm", "other"),
        ("projection_id", "other"),
        ("document", b"{}"),
        ("request_document", b"{}"),
    ],
)
def test_receipt_index_and_original_bytes_must_match(field: str, value: object) -> None:
    row = observation_row()
    row[field] = value
    with pytest.raises(PersistenceError):
        observation_from_row(cast(RowMapping, row))


@pytest.mark.parametrize("request_bytes", [b"{}", b'{ "operation": "sop_evaluate" }'])
def test_recomputed_checksum_does_not_authorize_another_production_request(
    request_bytes: bytes,
) -> None:
    row = observation_row()
    row.update(request_document=request_bytes, request_sha256=storage_digest(request_bytes))
    with pytest.raises(PersistenceError):
        observation_from_row(cast(RowMapping, row))


def test_inconsistent_detached_source_material_is_not_selected_arbitrarily() -> None:
    assert _CombinedSopSources._same((None, b"one", b"one")) == b"one"
    assert _CombinedSopSources._same((None,)) is None
    with pytest.raises(PersistenceError):
        _CombinedSopSources._same((b"one", b"other"))


async def test_invalid_owner_selection_rejects_before_database_access() -> None:
    engine = create_async_engine("postgresql+asyncpg://unused:unused@localhost/unused")
    try:
        owner = SourceObservationStore(
            engine, sop_resolver=SopResolverIdentity("sources", "r1"), dt_verification=None
        )
        receipt = observation_from_row(cast(RowMapping, observation_row()))
        for ids in ((), ("repeat", "repeat")):
            with pytest.raises(ValueError, match="distinct owned receipts"):
                await owner.load_verified_view(ids, receipt.basis, position="current")
        with pytest.raises(PersistenceError, match="identifier"):
            await owner.receipt("invalid id")
    finally:
        await engine.dispose()


def test_request_order_is_preserved_but_schema_declared_sets_keep_canonical_meaning() -> None:
    row = observation_row(two_records=True)
    original = observation_from_row(cast(RowMapping, row))
    document = json.loads(original.request_document)
    assert len(document["input"]["evidence_sources"]) == 2
    document["input"]["evidence_sources"].reverse()
    reordered = rfc8785.dumps(document)
    row.update(request_document=reordered, request_sha256=storage_digest(reordered))
    restored = observation_from_row(cast(RowMapping, row))
    assert restored.reference == original.reference
    assert restored.request_document == reordered != original.request_document
    document["input"]["evidence_sources"][0]["evidence_id"] = "substituted"
    changed = rfc8785.dumps(document)
    row.update(request_document=changed, request_sha256=storage_digest(changed))
    with pytest.raises(PersistenceError, match="selectors"):
        observation_from_row(cast(RowMapping, row))
