"""Provider-free AHU-style planner citation coding and fail-closed checks."""

from copy import deepcopy
from json import loads

import pytest
import rfc8785
from test_inference_port import make_request
from test_run_output_source_checks import setup
from workflow_plan_setup import ROOT

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.reply_check_codes import UNDELIVERED_EVIDENCE_REFERENCE
from incident_platform.evidence.model import EvidenceKind, EvidenceRecord
from incident_platform.experiments.runs.model_requests import _planning_output_schema
from incident_platform.experiments.runs.run_case import _decode_named_role_completion
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.inference.model import Message, RunContext
from incident_platform.output.check_source_read_proofs import validate_observed_output
from incident_platform.output.output_with_source_findings import parse_observed_output
from incident_platform.output.planning_evidence import (
    PLANNING_EVIDENCE_HANDLES_FIELD,
    build_planning_evidence_labels,
    read_planning_candidate,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


async def test_planner_links_keep_exact_evidence_and_reject_changes() -> None:
    candidate, context, case_sources, _ = setup(raw=False)
    ahu = next(item for item in load_comparison_cases(ROOT) if item.case_id == "air-handler-fan-fault-complete-evidence")
    records = tuple(EvidenceRecord(schema_id=EvidenceKind.RECORD,
        evidence_id=source.evidence_id, source_id=source.source_id, modality=source.modality,
        payload=source.payload, entity_refs=source.entity_refs,
        observed_at="2026-01-01T00:00:00Z", received_at="2026-01-01T00:00:00Z")
        for event in ahu.scenario.events for source in (event.evidence_input,))
    refs = tuple(EvidenceSourceRef(schema_id=item.schema_id,
                                  run_id=context.run_id, evidence_id=item.evidence_id) for item in records)
    assert len(refs) == 4
    context = context.model_copy(update={"evidence_sources": refs})

    async def verify_basis(selected, citations):
        assert selected == context.basis and citations == refs
        return records

    case_sources.verify_basis = verify_basis
    candidate["assessment"]["claims"][0]["evidence_refs"] = refs
    original = parse_observed_output(candidate)

    material = {PLANNING_EVIDENCE_HANDLES_FIELD: build_planning_evidence_labels(refs),
                "stored_evidence_records": [item.model_dump(mode="json") for item in records]}
    payload = rfc8785.dumps(material).decode()
    sample = make_request(provider="openai", seed=None)
    request = sample.model_copy(update={"context": RunContext(
        run_id=context.run_id, incident_id=context.incident_id, trace_id="original-plan",
        state_version=context.basis.state.state_version, role=ROLE_PLANNING),
        "messages": (sample.messages[0], Message(role="user", content=payload))})
    document = original.model_dump(mode="json")
    document["assessment"]["claims"][0]["evidence_refs"] = ["e1", "e2", "e3", "e4"]
    wire = rfc8785.dumps(document).decode()

    assert read_planning_candidate(wire, request=request, received_evidence=refs) == original
    assert _decode_named_role_completion(wire, "planning", request=request, received_evidence=refs) == (original, None)
    assert read_planning_candidate(wire, request=request, received_evidence=refs).basis == original.basis
    assert read_planning_candidate(original.model_dump_json(), request=request, received_evidence=refs) == original
    assert (await validate_observed_output(original, context, sources=case_sources)).output == original
    with pytest.raises((ValueError, ArtifactRejectedError)):
        read_planning_candidate(wire)  # The original reply has no evidence handles.

    bad = deepcopy(document)
    bad["assessment"]["claims"][0]["evidence_refs"] = ["e99"]
    with pytest.raises(ValueError, match="unknown or undelivered"):
        read_planning_candidate(rfc8785.dumps(bad).decode(), request=request, received_evidence=refs)

    foreign = refs[0].model_copy(update={"run_id": "other-run"})
    with pytest.raises(ValueError, match="do not match the evidence sent"):
        read_planning_candidate(wire, request=request, received_evidence=(foreign, *refs[1:]))
    spoofed = loads(payload)
    spoofed[PLANNING_EVIDENCE_HANDLES_FIELD]["evidence_by_handle"]["e1"]["run_id"] = "other-run"
    wrong_request = request.model_copy(update={"messages": (request.messages[0],
        Message(role="user", content=rfc8785.dumps(spoofed).decode()))})
    with pytest.raises(ValueError, match="do not match the original records"):
        read_planning_candidate(wire, request=wrong_request, received_evidence=refs)

    wrong_typed = original.model_dump(mode="json")
    wrong_typed["assessment"]["claims"][0]["evidence_refs"][0]["run_id"] = "other-run"
    unchanged = read_planning_candidate(rfc8785.dumps(wrong_typed).decode(),
                                               request=request, received_evidence=refs)
    failure = await validate_observed_output(unchanged, context, sources=case_sources)
    assert [item.code for item in failure.violations] == [UNDELIVERED_EVIDENCE_REFERENCE]
    assert '"pattern":"^e[1-9][0-9]*$"' in rfc8785.dumps(_planning_output_schema(evidence_handles=True)).decode()
