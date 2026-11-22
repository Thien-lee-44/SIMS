"""Provider-free AHU-style planner citation coding and fail-closed checks."""

from copy import deepcopy
from json import loads

import pytest
import rfc8785
from observed_native_fixtures import ROOT
from test_inference_port import make_request
from test_observed_output import setup

from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.observed_attempt_runner import _decode_named_role_completion
from incident_platform.experiments.observed_planning_evidence import (
    PLANNING_EVIDENCE_HANDLES_FIELD,
    parse_owned_planning_candidate,
    planning_evidence_projection,
)
from incident_platform.experiments.observed_requests import _planning_output_schema
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.evidence.model import EvidenceRecord
from incident_platform.inference.model import Message, RunContext
from incident_platform.output.observed_model import parse_observed_output
from incident_platform.output.observed_validator import validate_observed_output
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


async def test_b4_planner_handles_preserve_exact_owned_refs_and_reject_tampering() -> None:
    candidate, context, owner, _ = setup(raw=False)
    ahu = next(item for item in load_dev30_catalog(ROOT) if item.case_id == "equipment-ahu-fan-fault-01.clean")
    records = tuple(EvidenceRecord(schema_id="evidence_record", schema_version="1.0.0",
        evidence_id=source.evidence_id, source_id=source.source_id, modality=source.modality,
        payload=source.payload, entity_refs=source.entity_refs,
        observed_at="2026-01-01T00:00:00Z", received_at="2026-01-01T00:00:00Z")
        for event in ahu.scenario.events for source in (event.evidence_input,))
    refs = tuple(EvidenceSourceRef(schema_id=item.schema_id, schema_version=item.schema_version,
                                  run_id=context.run_id, evidence_id=item.evidence_id) for item in records)
    assert len(refs) == 4
    context = context.model_copy(update={"evidence_sources": refs})

    async def verify_basis(selected, citations):
        assert selected == context.basis and citations == refs
        return records

    owner.verify_basis = verify_basis
    candidate["assessment"]["claims"][0]["evidence_refs"] = refs
    original = parse_observed_output(candidate)

    material = {PLANNING_EVIDENCE_HANDLES_FIELD: planning_evidence_projection(refs),
                "canonical_evidence_records": [item.model_dump(mode="json") for item in records]}
    payload = rfc8785.dumps(material).decode()
    sample = make_request(provider="openai", seed=None)
    request = sample.model_copy(update={"context": RunContext(
        run_id=context.run_id, incident_id=context.incident_id, trace_id="original-plan",
        state_version=context.basis.state.state_version, role="planning"),
        "messages": (sample.messages[0], Message(role="user", content=payload))})
    document = original.model_dump(mode="json")
    document["assessment"]["claims"][0]["evidence_refs"] = ["e1", "e2", "e3", "e4"]
    wire = rfc8785.dumps(document).decode()

    assert parse_owned_planning_candidate(wire, request=request, owned_evidence=refs) == original
    assert _decode_named_role_completion(wire, "planning", request=request, owned_evidence=refs) == (original, None)
    assert parse_owned_planning_candidate(wire, request=request, owned_evidence=refs).basis == original.basis
    assert parse_owned_planning_candidate(original.model_dump_json(), request=request, owned_evidence=refs) == original
    assert (await validate_observed_output(original, context, sources=owner)).output == original
    with pytest.raises((ValueError, ArtifactRejectedError)):
        parse_owned_planning_candidate(wire)  # No handles on the unmodified legacy wire.

    bad = deepcopy(document)
    bad["assessment"]["claims"][0]["evidence_refs"] = ["e99"]
    with pytest.raises(ValueError, match="unknown or undelivered"):
        parse_owned_planning_candidate(rfc8785.dumps(bad).decode(), request=request, owned_evidence=refs)

    foreign = refs[0].model_copy(update={"run_id": "other-run"})
    with pytest.raises(ValueError, match="exact delivered"):
        parse_owned_planning_candidate(wire, request=request, owned_evidence=(foreign, *refs[1:]))
    spoofed = loads(payload)
    spoofed[PLANNING_EVIDENCE_HANDLES_FIELD]["evidence_by_handle"]["e1"]["run_id"] = "other-run"
    wrong_request = request.model_copy(update={"messages": (request.messages[0],
        Message(role="user", content=rfc8785.dumps(spoofed).decode()))})
    with pytest.raises(ValueError, match="handle table"):
        parse_owned_planning_candidate(wire, request=wrong_request, owned_evidence=refs)

    wrong_typed = original.model_dump(mode="json")
    wrong_typed["assessment"]["claims"][0]["evidence_refs"][0]["run_id"] = "other-run"
    unchanged = parse_owned_planning_candidate(rfc8785.dumps(wrong_typed).decode(),
                                               request=request, owned_evidence=refs)
    failure = await validate_observed_output(unchanged, context, sources=owner)
    assert [item.code for item in failure.violations] == ["UNDELIVERED_EVIDENCE_REFERENCE"]
    assert '"pattern":"^e[1-9][0-9]*$"' in rfc8785.dumps(_planning_output_schema(evidence_handles=True)).decode()
