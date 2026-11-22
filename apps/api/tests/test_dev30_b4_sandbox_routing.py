"""Fixture admission tests use pinned original cases, not gold or model output."""

from json import dumps, loads
from pathlib import Path
from types import SimpleNamespace

import pytest
from observed_native_fixtures import ROOT

from incident_platform.experiments.b4_sandbox_routing import _has_owned_sop_read, load_b4_sandbox_fixture
from incident_platform.experiments.dev30_catalog import DEV10_CASE_IDS
from incident_platform.experiments.dev30_source_observations import Dev30SourceReadReceipt
from incident_platform.experiments.owned_common_calls import PendingCallCapture
from incident_platform.experiments.source_tool_model import SourceToolObservationV2
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext, ToolRequest
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.observed_role_records import ObservedRoleRound
from incident_platform.sop.location_models import SopEvaluationV2
from incident_platform.state.binding import StateBinding, StateHashRef


MANIFEST = ROOT / "experiments/dev30-b4-sandbox-r1/dev10.json"


def test_sandbox_fixture_checks_exact_dev10_scope_and_rejects_missing_or_drifted_input(tmp_path: Path) -> None:
    fixture = load_b4_sandbox_fixture(MANIFEST, ROOT)
    assert fixture.authority == "synthetic_advisory_only"
    assert {case.case_id for case in fixture.cases} == DEV10_CASE_IDS
    assert len(fixture.cases) == 10

    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        load_b4_sandbox_fixture(missing, ROOT)

    original = loads(MANIFEST.read_text())
    drifted = tmp_path / "drifted.json"
    original["cases"] = [{**original["cases"][0], "event_sequence_sha256": "0" * 64}]
    drifted.write_text(dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the original scenario"):
        load_b4_sandbox_fixture(drifted, ROOT)

    unknown = tmp_path / "authority.json"
    original["authority"] = "operator_approved"
    unknown.write_text(dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="synthetic_advisory_only"):
        load_b4_sandbox_fixture(unknown, ROOT)


async def test_only_verified_delivered_current_sop_read_satisfies_sandbox_retrieval() -> None:
    basis = StateBinding(schema_id="incident_state", schema_version="1.0.0",
        run_id="fixture-run", incident_id="fixture-incident", state_version=2,
        state_hash=StateHashRef(value="a" * 64, hash_algorithm="sha-256",
                                canonicalization_id="plan04-jcs-rfc8785-v1"))
    context = RunContext(run_id=basis.run_id, incident_id=basis.incident_id, trace_id="fixture-trace",
                         role="sop_context_retrieval", state_version=basis.state_version)
    state_scope = StateOutputBasis(kind="state", state=basis)
    case_id = "fire-corridor-smoke-01.clean"
    profile = "b" * 64
    # These captures are unit-test doubles for a structurally validated owner;
    # only fields this projection owns are populated.
    observation = SourceToolObservationV2.model_construct(resource_id="sop-main",
        operation="sop_evaluate", artifact=SopEvaluationV2.model_construct())
    receipt = Dev30SourceReadReceipt.model_construct(receipt_id="fixture-read", context=context,
        basis=state_scope, case_id=case_id, dt_mode="off", source_profile_sha256=profile, observation=observation)
    request = InferenceRequest.model_construct(context=context)
    result = InferenceResult.model_construct(status="completed", tool_requests=(ToolRequest(
        name="source.sop.evaluate", version="2.0.0", arguments_json='{"resource_id":"sop-main"}'),))
    retrieval = ObservedRoleRound.model_construct(role_id="sop_context_retrieval",
        calls=(PendingCallCapture.model_construct(request=request, result=result),), receipt_ids=("mutation-only",))
    proved: list[str] = []

    async def verify_receipt(receipt_id: str) -> Dev30SourceReadReceipt:
        proved.append(receipt_id)
        return receipt

    owner = SimpleNamespace(basis=state_scope, binding=SimpleNamespace(case_id=case_id, dt_mode="off",
        source_profile_sha256=profile), delivered_receipt_ids=(receipt.receipt_id,),
        source_receipts=(receipt,), verify_receipt=verify_receipt)
    assert await _has_owned_sop_read(owner, basis, context.trace_id, (retrieval,))
    assert proved == ["fixture-read"]
    for wrong in (
        {"context": context.model_copy(update={"trace_id": "foreign-trace"})},
        {"dt_mode": "on"},
        {"basis": StateOutputBasis(kind="state", state=basis.model_copy(update={"state_version": 1}))},
        {"case_id": "different-case"},
    ):
        owner.source_receipts = (receipt.model_copy(update=wrong),)
        assert not await _has_owned_sop_read(owner, basis, context.trace_id, (retrieval,))
    owner.source_receipts = (receipt,)
    assert not await _has_owned_sop_read(owner, basis, context.trace_id, (retrieval.model_copy(update={"calls": ()}),))
    owner.delivered_receipt_ids = ("mutation-only",)
    assert not await _has_owned_sop_read(owner, basis, context.trace_id, (retrieval,))
    assert proved == ["fixture-read"]
