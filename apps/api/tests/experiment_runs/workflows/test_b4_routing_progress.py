"""Check admission with the original case list."""

from json import dumps, loads
from pathlib import Path
from types import SimpleNamespace

import pytest
from workflow_plan_setup import ROOT

from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.contracts.source_operations import CHECK_SOP, SOP_CHECK_TOOL
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
from incident_platform.experiments.runs.b4_progress import (
    _has_saved_sop_read,
    load_b4_routing_test_plan,
)
from incident_platform.experiments.runs.call_history import ModelCallRecord
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.source_reads import CaseSourceRead
from incident_platform.inference.model import (
    CALL_COMPLETED,
    InferenceRequest,
    InferenceResult,
    RunContext,
    SourceToolKind,
    ToolRequest,
)
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.roles.source_role_records import ObservedRoleRound
from incident_platform.sop.location_models import StateCaseSopEvaluation
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.source_contracts import CaseSourceToolObservation

MANIFEST = ROOT / "run_data/run_inputs/b4_routing_cases.json"


def test_routing_cases_check_source_hashes_and_keep_advice_only(tmp_path: Path) -> None:
    routing_plan = load_b4_routing_test_plan(MANIFEST, ROOT)
    assert routing_plan.authority == "advice_only"
    assert "schema_version" not in routing_plan.model_dump()
    assert {case.case_id for case in routing_plan.cases} == {
        case.case_id for case in load_comparison_cases(ROOT) if case.in_standard_set
    }
    assert len(routing_plan.cases) == 10

    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        load_b4_routing_test_plan(missing, ROOT)

    original = loads(MANIFEST.read_text())
    outside_standard = next(case for case in load_comparison_cases(ROOT) if not case.in_standard_set)
    wrong_case = tmp_path / "outside-selection.json"
    wrong_case.write_text(dumps({
        **original,
        "cases": [{
            **original["cases"][0],
            "case_id": outside_standard.case_id,
            "event_sequence_sha256": hash_event_sequence(outside_standard.scenario).value,
        }],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="from the standard set"):
        load_b4_routing_test_plan(wrong_case, ROOT)

    drifted = tmp_path / "drifted.json"
    original["cases"] = [{**original["cases"][0], "event_sequence_sha256": "0" * 64}]
    drifted.write_text(dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the scenario file"):
        load_b4_routing_test_plan(drifted, ROOT)

    unknown = tmp_path / "authority.json"
    original["authority"] = "operator_approved"
    unknown.write_text(dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="advice_only"):
        load_b4_routing_test_plan(unknown, ROOT)


async def test_only_verified_delivered_current_sop_read_satisfies_sandbox_retrieval() -> None:
    basis = StateBinding(schema_id="incident_state",
        run_id="fixture-run", incident_id="fixture-incident", state_version=2,
        state_hash=StateHashRef(value="a" * 64, hash_algorithm="sha-256",
                                json_format="rfc8785"))
    context = RunContext(run_id=basis.run_id, incident_id=basis.incident_id, trace_id="fixture-trace",
                         role=ROLE_SOP_CONTEXT_RETRIEVAL, state_version=basis.state_version)
    state_scope = StateOutputBasis(kind="state", state=basis)
    case_id = "smoke-in-corridor-complete-evidence"
    profile = "b" * 64
    # The test supplies a small set of fields from a checked run.
    # Routing reads only the fields set here.
    observation = CaseSourceToolObservation.model_construct(resource_id="sop-main",
        operation=CHECK_SOP, artifact=StateCaseSopEvaluation.model_construct())
    receipt = CaseSourceRead.model_construct(receipt_id="fixture-read", context=context,
        basis=state_scope, case_id=case_id, dt_mode=DIGITAL_TWIN_OFF, source_profile_sha256=profile, observation=observation)
    request = InferenceRequest.model_construct(context=context)
    result = InferenceResult.model_construct(status=CALL_COMPLETED, tool_requests=(ToolRequest(
        name=SOP_CHECK_TOOL, source_kind=SourceToolKind.CASE, arguments_json='{"resource_id":"sop-main"}'),))
    retrieval = ObservedRoleRound.model_construct(role_id=ROLE_SOP_CONTEXT_RETRIEVAL,
        calls=(ModelCallRecord.model_construct(request=request, result=result),), receipt_ids=("mutation-only",))
    proved: list[str] = []

    async def verify_receipt(receipt_id: str) -> CaseSourceRead:
        proved.append(receipt_id)
        return receipt

    case_sources = SimpleNamespace(basis=state_scope, binding=SimpleNamespace(case_id=case_id, dt_mode=DIGITAL_TWIN_OFF,
        source_profile_sha256=profile), delivered_receipt_ids=(receipt.receipt_id,),
        source_receipts=(receipt,), verify_receipt=verify_receipt)
    assert await _has_saved_sop_read(case_sources, basis, context.trace_id, (retrieval,))
    assert proved == ["fixture-read"]
    for wrong in (
        {"context": context.model_copy(update={"trace_id": "foreign-trace"})},
        {"dt_mode": DIGITAL_TWIN_ON},
        {"basis": StateOutputBasis(kind="state", state=basis.model_copy(update={"state_version": 1}))},
        {"case_id": "different-case"},
    ):
        case_sources.source_receipts = (receipt.model_copy(update=wrong),)
        assert not await _has_saved_sop_read(case_sources, basis, context.trace_id, (retrieval,))
    case_sources.source_receipts = (receipt,)
    assert not await _has_saved_sop_read(case_sources, basis, context.trace_id, (retrieval.model_copy(update={"calls": ()}),))
    case_sources.delivered_receipt_ids = ("mutation-only",)
    assert not await _has_saved_sop_read(case_sources, basis, context.trace_id, (retrieval,))
    assert proved == ["fixture-read"]
