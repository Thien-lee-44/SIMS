"""Offline regression checks for the Gemini exploratory entry point and evidence policy."""

from pathlib import Path

import pytest
from observed_native_fixtures import ROOT
from test_inference_port import LIMITS, make_port, make_request
from test_observed_output import setup as observed_candidate

from incident_platform.experiments.dev30_environment import (
    MissingEnvironmentError,
    RuntimeEnvironment,
    default_provider_key,
)
from incident_platform.experiments.dev30_profile import gemini_exploratory_template
from incident_platform.experiments.observed_native_plan import build_observed_plans
from incident_platform.experiments.observed_transport import (
    GEMINI_MATCHED_REQUEST_POLICY,
    ObservedGeminiTransport,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import EffectiveSetting, RunContext
from incident_platform.output.observed_validator import validate_observed_output
from incident_platform.output.observed_verifier import (
    GEMINI_REQUEST_VERIFIER,
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    build_observed_verifier_request,
    observed_verifier_identity,
    parse_observed_verifier_result,
)


def test_gemini_exploratory_profile_freezes_selected_model_and_paired_cells() -> None:
    chosen_model = "gemini-test-model"
    template = gemini_exploratory_template(ROOT, chosen_model)
    assert template == gemini_exploratory_template(ROOT, chosen_model)
    assert template.suite_id != gemini_exploratory_template(ROOT, "gemini-other-model").suite_id

    resolved = gemini_exploratory_template(ROOT, chosen_model, chosen_model + "-revision")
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
    assert common.transport.settings_evidence_policy == GEMINI_MATCHED_REQUEST_POLICY
    assert common.acceptance.assessor.implementation_version == GEMINI_REQUEST_VERIFIER
    assert len(template.repetitions) == 1

    plans = build_observed_plans(ROOT, template)
    assert [len(plan.configs) for plan in plans] == [120, 120]
    assert {config.dt_condition for plan in plans for config in plan.configs} == {"on", "off"}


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
        "API_KEY=local-gemini-test\nOPENAI_API_KEY=other-provider-test\n", encoding="utf-8",
    )
    assert runtime.provider().get_secret_value() == "local-gemini-test"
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
    candidate, context, owner, _ = observed_candidate()
    sample = make_request(provider="google-gemini", seed=None)
    limits = LIMITS.model_copy(update={"max_input_chars": 500_000})
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile",
        schema_version="1.0.0",
        implementation=implementation,
        transport_version="shared-observed-projections-r1",
        model=sample.model.model_copy(update={"revision_status": "unavailable"}),
        settings=sample.settings,
        limits=limits,
        timeout_ms=5000,
        expected_resolved_model_id=expected_resolved_model_id,
    )
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    checked = await validate_observed_output(candidate, context, sources=owner)
    assert checked.output is not None
    runtime = RunContext(
        run_id=context.run_id, incident_id=context.incident_id, trace_id="verification-trace",
        state_version=None, role="verification",
    )
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", schema_version="1.0.0", basis=context.basis,
        judgments=tuple({
            "claim_id": claim.claim_id, "status": "uncertain", "reason": "Synthetic uncertainty.",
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
    assert parse_observed_verifier_result(request, result, checked.claims) == response.judgments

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
        assert parse_observed_verifier_result(request, unreported, checked.claims) == response.judgments
    else:
        with pytest.raises(ValueError, match="settings"):
            parse_observed_verifier_result(request, unreported, checked.claims)
    with pytest.raises(ValueError, match="settings"):
        parse_observed_verifier_result(
            request, without_attestation("unrecognized-provider-reason"), checked.claims,
        )
