"""Check the Gemini run command and its evidence rules."""

from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_inference_port import LIMITS, make_port, make_request
from test_run_output_source_checks import setup as observed_candidate
from workflow_plan_setup import ROOT

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.common.environment import MissingEnvironmentError
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.experiments.commands import campaign, campaign_setup
from incident_platform.experiments.inputs import build_plan
from incident_platform.experiments.inputs.build_plan import build_observed_plans
from incident_platform.experiments.inputs.comparison_profile import make_generate_content_template
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.runtime_keys import (
    RuntimeEnvironment,
    default_provider_key,
)
from incident_platform.experiments.inputs.transport_settings import ObservedGeminiTransport
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import EffectiveSetting, RunContext
from incident_platform.output.check_source_claims import (
    GEMINI_REQUEST_VERIFIER,
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    build_observed_verifier_request,
    observed_verifier_identity,
    parse_observed_verifier_result,
)
from incident_platform.output.check_source_read_proofs import validate_observed_output
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    observed_policy_version,
)


def test_gemini_profile_keeps_the_model_and_matched_cases() -> None:
    chosen_model = "gemini-test-model"
    template = make_generate_content_template(ROOT, chosen_model)
    assert template == make_generate_content_template(ROOT, chosen_model)
    assert template.suite_id != make_generate_content_template(ROOT, "gemini-other-model").suite_id

    resolved = make_generate_content_template(ROOT, chosen_model, chosen_model + "-revision")
    assert resolved.suite_id != template.suite_id
    assert resolved.common_factors.model.model_id == chosen_model
    assert resolved.common_factors.model.revision is None
    assert resolved.common_factors.model.revision_status == "unavailable"
    assert isinstance(resolved.common_factors.transport, ObservedGeminiTransport)
    assert resolved.common_factors.transport.expected_resolved_model_id == chosen_model + "-revision"
    verifier_profile = resolved.common_factors.acceptance.assessor.settings["profile"]
    assert verifier_profile["expected_resolved_model_id"] == chosen_model + "-revision"

    common = template.common_factors
    assert common.model.model_id == chosen_model
    assert common.model.provider == "google-gemini"
    assert isinstance(common.transport, ObservedGeminiTransport)
    assert common.transport.model_dump(mode="json")["settings_evidence_policy"] == (
        "check_requested_settings"
    )
    with pytest.raises(ValidationError, match="settings_evidence_policy"):
        ObservedGeminiTransport.model_validate(
            common.transport.model_dump(mode="json")
            | {"settings_evidence_policy": "unknown-settings-policy"}
        )
    assert common.acceptance.assessor.implementation_version == GEMINI_REQUEST_VERIFIER
    assert len(template.repetitions) == 1

    plans = build_observed_plans(ROOT, template)
    assert [len(plan.configs) for plan in plans] == [120, 120]
    assert {config.dt_condition for plan in plans for config in plan.configs} == {DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF}


def test_campaign_reopens_with_the_same_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = build_plan.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(build_plan, "load_comparison_cases", lambda _root: (case,))

    arguments = campaign.parser().parse_args([
        "prepare", "--repo", str(ROOT), "--work", str(tmp_path / "campaign"),
        "--gemini-model", "gemini-test",
    ])
    setup = campaign_setup.prepare(arguments)

    for plan in setup.plans:
        for config in plan.configs:
            factors = config.common_factors
            policy = factors.acceptance
            data = policy.model_dump(mode="json")
            assert data["schema_id"] == "source_checked_output_policy"
            assert {"schema_version", "output_schema_version"}.isdisjoint(data)
            assert ObservedAcceptancePolicy.model_validate_json(write_model_json(policy)) == policy
            assert factors.validator.version == f"sha256-{sha256(write_model_json(policy)).hexdigest()}"
            with pytest.raises(ValidationError, match="output_schema_version"):
                ObservedAcceptancePolicy.model_validate(data | {"output_schema_version": "unexpected_format"})
            changed = data | {"assessor_timeout_ms": policy.assessor_timeout_ms + 1}
            assert observed_policy_version(ObservedAcceptancePolicy.model_validate(changed)) != (
                factors.validator.version
            )
            with pytest.raises(ValidationError, match="validator"):
                type(factors).model_validate(
                    factors.model_dump(mode="python") | {"acceptance": changed}
                )
            assert config.schema_id == "comparison_settings"
            assert "schema_version" not in config.model_dump()
            transport = config.common_factors.transport
            assert isinstance(transport, ObservedGeminiTransport)
            assert transport.settings_evidence_policy == "check_requested_settings"
    before = {path: path.read_bytes() for path in setup.directory.rglob("*.json")}
    assert before[setup.directory / "template.json"] == write_model_json(setup.template)
    arguments.command = "run"
    assert campaign_setup.prepare(arguments) == setup
    assert {path: path.read_bytes() for path in before} == before


def test_gemini_loads_only_selected_key_and_never_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    kind = "gemini_generate_content"
    assert default_provider_key(kind) == "API_KEY"
    assert default_provider_key("openai_responses") == "OPENAI_API_KEY"
    assert default_provider_key("modal_chat") == "MODAL_BEARER_TOKEN"
    runtime = RuntimeEnvironment(tmp_path, "DATABASE_URL", default_provider_key(kind), kind)
    monkeypatch.delenv("API_KEY", raising=False)
    (tmp_path / ".env.example").write_text("API_KEY=placeholder\n", encoding="utf-8")
    with pytest.raises(MissingEnvironmentError):
        runtime.provider()

    (tmp_path / ".env").write_text(
        "API_KEY=gemini-sample-key\nOPENAI_API_KEY=other-provider-test\n", encoding="utf-8",
    )
    assert runtime.provider().get_secret_value() == "gemini-sample-key"
    monkeypatch.setenv("API_KEY", "process-gemini-test")
    assert runtime.provider().get_secret_value() == "process-gemini-test"


@pytest.mark.parametrize(
    ("implementation", "expected_resolved_model_id"),
    [
        (VERIFIER_VERSION, None),
        (GEMINI_REQUEST_VERIFIER, None),
        (GEMINI_REQUEST_VERIFIER, "gemini-explicit-revision"),
    ],
)
async def test_verifier_only_allows_exact_unreported_metadata_in_exploratory_policy(
    implementation: str, expected_resolved_model_id: str | None,
) -> None:
    candidate, context, case_sources, _ = observed_candidate()
    sample = make_request(provider="google-gemini", seed=None)
    limits = LIMITS.model_copy(update={"max_input_chars": 500_000})
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile",
        implementation=implementation,
        model=sample.model.model_copy(update={"revision_status": "unavailable"}),
        settings=sample.settings,
        limits=limits,
        timeout_ms=5000,
        expected_resolved_model_id=expected_resolved_model_id,
    )
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    checked = await validate_observed_output(candidate, context, sources=case_sources)
    assert checked.output is not None
    runtime = RunContext(
        run_id=context.run_id, incident_id=context.incident_id, trace_id="verification-trace",
        state_version=None, role=ROLE_VERIFICATION,
    )
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", basis=context.basis,
        claim_checks=tuple({
            "claim_id": claim.claim_id, "status": CLAIM_UNCERTAIN, "reason": "Synthetic uncertainty.",
            "evidence_refs": (), "sop_refs": (), "digital_twin_refs": (),
        } for claim in checked.claims),
    )
    request = build_observed_verifier_request(
        profile, call_id="verification-call", run_context=runtime, candidate=checked.output,
        context=context, claims=checked.claims,
    )
    resolved_model = profile.model
    if expected_resolved_model_id is not None:
        resolved_model = resolved_model.model_copy(update={"model_id": expected_resolved_model_id})
    adapter = FakeInferenceAdapter(
        [FakeReply(completion_text=response.model_dump_json(), resolved_model=resolved_model)],
        provider="google-gemini",
    )
    result = await make_port(adapter, limits=limits).invoke(request)
    assert parse_observed_verifier_result(request, result, checked.claims) == response.claim_checks

    def without_attestation(reason: str):
        return result.model_copy(update={"effective_settings": tuple(
            EffectiveSetting(
                name=item.name, requested=item.requested, effective=None, status="provider_managed",
                reason=reason,
            ) if item.name == "temperature" else item for item in result.effective_settings
        )})

    unreported = without_attestation("not-reported-by-provider")
    # For an explicit resolved-ID binding, even echoing the requested alias must fail.
    wrong_model = profile.model
    if expected_resolved_model_id is None:
        wrong_model = wrong_model.model_copy(update={"model_id": "unexpected-model"})
    with pytest.raises(ValueError, match="model"):
        parse_observed_verifier_result(
            request, unreported.model_copy(update={"resolved_model": wrong_model}), checked.claims,
        )
    if implementation == GEMINI_REQUEST_VERIFIER:
        assert parse_observed_verifier_result(request, unreported, checked.claims) == response.claim_checks
    else:
        with pytest.raises(ValueError, match="settings"):
            parse_observed_verifier_result(request, unreported, checked.claims)
    with pytest.raises(ValueError, match="settings"):
        parse_observed_verifier_result(
            request, without_attestation("unrecognized-provider-reason"), checked.claims,
        )
