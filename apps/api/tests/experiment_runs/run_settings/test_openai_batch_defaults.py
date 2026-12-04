"""Check the default evidence rules in an explicitly selected OpenAI setup."""

import json
from typing import Literal

import httpx
import pytest
from pydantic import SecretStr
from test_inference_port import LIMITS, make_port, make_request
from test_run_output_source_checks import setup as observed_candidate

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.strict_json import DUPLICATE_JSON_KEY, InvalidJsonError
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_DEFAULTS_POLICY,
    ObservedResponsesTransport,
)
from incident_platform.inference.model import CALL_COMPLETED, EffectiveSetting, RunContext
from incident_platform.inference.openai_responses import OpenAIResponsesAdapter, ResponsesHTTPLimits
from incident_platform.output.check_source_claims import (
    OPENAI_DEFAULTS_VERIFIER,
    OPENAI_MODEL_DEFAULTS_VERIFIER,
    OPENAI_REQUIRED_CLAIMS_VERIFIER,
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    build_observed_verifier_request,
    is_observed_verifier_request,
    observe_verifier_reference_scope,
    observed_verifier_identity,
    parse_observed_verifier_result,
)
from incident_platform.output.check_source_read_proofs import validate_observed_output
from incident_platform.output.source_output_checks import ObservedVerifierValueError
from incident_platform.tools.executor import ToolRegistry


def test_openai_defaults_marker_keeps_serialized_transport_settings() -> None:
    payload = {
        "kind": "openai_responses",
        "endpoint_url": "https://api.openai.com/v1/responses",
        "limits": {"max_request_bytes": 1_000_000, "max_response_bytes": 300_000},
    }
    strict = ObservedResponsesTransport.model_validate(payload)
    defaults = ObservedResponsesTransport.model_validate(
        {**payload, "settings_evidence_policy": OPENAI_DEFAULTS_POLICY}
    )
    assert strict.model_dump(mode="json") == payload
    assert write_model_json(strict) != write_model_json(defaults)
    assert defaults.model_dump(mode="json")["settings_evidence_policy"] == OPENAI_DEFAULTS_POLICY


@pytest.mark.parametrize("implementation", [VERIFIER_VERSION, OPENAI_DEFAULTS_VERIFIER, OPENAI_MODEL_DEFAULTS_VERIFIER, OPENAI_REQUIRED_CLAIMS_VERIFIER])
async def test_openai_defaults_verifier_requires_absent_sampling_fields(
    implementation: Literal["check-source-claims", "claims-with-standard-sampling-defaults",
                            "claims-with-model-sampling-defaults", "check-all-required-claims"],
    caplog: pytest.LogCaptureFixture,
) -> None:
    candidate, context, case_sources, _ = observed_candidate()
    sample = make_request(provider="openai", seed=None)
    limits = LIMITS.model_copy(update={"max_input_chars": 500_000})
    model = sample.model.model_copy(update={"revision_status": "unavailable"})
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile",
        implementation=implementation,
        model=model,
        settings=sample.settings.model_copy(update={"temperature": None}),
        limits=limits,
        timeout_ms=5000,
    )
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    checked = await validate_observed_output(candidate, context, sources=case_sources)
    assert checked.output is not None
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", basis=context.basis,
        claim_checks=tuple({
            "claim_id": claim.claim_id, "status": CLAIM_UNCERTAIN, "reason": "Synthetic uncertainty.",
            "evidence_refs": (), "sop_refs": (), "digital_twin_refs": (),
        } for claim in checked.claims),
    )
    request = build_observed_verifier_request(
        profile, call_id="verification-call",
        run_context=RunContext(
            run_id=context.run_id, incident_id=context.incident_id, trace_id="verification-trace",
            state_version=None, role=ROLE_VERIFICATION,
        ),
        candidate=checked.output, context=context, claims=checked.claims,
    )
    response_document = {
        "object": "response", "status": "completed", "error": None, "model": model.model_id,
        "max_output_tokens": profile.settings.max_output_tokens,
        "output": [{
            "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": response.model_dump_json()}],
        }],
    }

    sent_payloads = []

    def handle(sent: httpx.Request) -> httpx.Response:
        wire = json.loads(sent.content)
        sent_payloads.append(wire)
        assert wire["max_output_tokens"] == profile.settings.max_output_tokens
        assert "temperature" not in wire and "top_p" not in wire
        return httpx.Response(200, json=response_document)

    adapter = OpenAIResponsesAdapter(
        api_key=SecretStr("synthetic-fixture"), registry=ToolRegistry([]),
        http_limits=ResponsesHTTPLimits(max_request_bytes=1_000_000, max_response_bytes=300_000),
        transport=httpx.MockTransport(handle),
        no_tools_json_object=is_observed_verifier_request
        if implementation == OPENAI_REQUIRED_CLAIMS_VERIFIER else None,
    )
    result = await make_port(adapter, limits=limits).invoke(request)
    assert parse_observed_verifier_result(request, result, checked.claims) == response.claim_checks

    wire_input = json.loads(request.messages[1].content)
    if implementation == OPENAI_REQUIRED_CLAIMS_VERIFIER:
        assert sent_payloads[-1]["text"] == {"format": {"type": "json_object"}}
        assert "tools" not in sent_payloads[-1] and "tool_choice" not in sent_payloads[-1]
        for ordinary in (
            request.model_copy(update={"context": request.context.model_copy(update={"role": None})}),
            request.model_copy(update={"prompt": sample.prompt}),
        ):
            await make_port(adapter, limits=limits).invoke(ordinary)
            assert "text" not in sent_payloads[-1]
        output_text = response_document["output"][0]["content"][0]
        try:
            output_text["text"] = '{"claim_checks":[],"claim_checks":[]}'
            invalid_json = await make_port(adapter, limits=limits).invoke(request)
            with pytest.raises(InvalidJsonError) as duplicate:
                parse_observed_verifier_result(request, invalid_json, checked.claims)
            assert duplicate.value.code == DUPLICATE_JSON_KEY
        finally:
            output_text["text"] = response.model_dump_json()
        assert wire_input["claim_ids_to_check"] == [claim.claim_id for claim in checked.claims]
        assert wire_input["claim_ids_to_check"].count("assessment-summary") == 1
        summary = next(item for item in response.claim_checks if item.claim_id == "assessment-summary")
        without_summary = tuple(item for item in response.claim_checks if item.claim_id != "assessment-summary")
        for claim_checks in (without_summary, (*response.claim_checks, summary)):
            invalid = result.model_copy(update={
                "completion_text": response.model_copy(update={"claim_checks": claim_checks}).model_dump_json(),
            })
            with pytest.raises(ObservedVerifierValueError) as scope:
                parse_observed_verifier_result(request, invalid, checked.claims)
            assert scope.value.reason == "verifier_claim_scope_mismatch"
        original = next(claim.original for claim in checked.claims if claim.claim_id == "needs")
        allowed_ref, = original.sop_refs
        undelivered_ref = allowed_ref.model_copy(update={
            "step_ref": allowed_ref.step_ref.model_copy(update={"step_id": "private-reference-sentinel"}),
        })
        for selected, duplicate_count, out_of_scope_count in (
            ((allowed_ref,), 0, 0),
            ((allowed_ref, allowed_ref), 1, 0),
            ((undelivered_ref,), 0, 1),
            ((undelivered_ref, undelivered_ref), 1, 1),
        ):
            caplog.clear()
            claim_checks = tuple(
                item.model_copy(update={"sop_refs": selected}) if item.claim_id == "needs" else item
                for item in response.claim_checks
            )
            modified = result.model_copy(update={
                "completion_text": response.model_copy(update={"claim_checks": claim_checks}).model_dump_json(),
            })
            if not duplicate_count and not out_of_scope_count:
                assert parse_observed_verifier_result(request, modified, checked.claims) == claim_checks
                assert not caplog.records
                continue
            with pytest.raises(ObservedVerifierValueError) as scope:
                parse_observed_verifier_result(request, modified, checked.claims)
            assert scope.value.reason == "verifier_reference_scope_mismatch"
            assert not caplog.records  # Silent without explicit operational scope.
            with observe_verifier_reference_scope():
                with pytest.raises(ObservedVerifierValueError) as rejection:
                    parse_observed_verifier_result(request, modified, checked.claims)
            assert rejection.value.reason == scope.value.reason
            assert caplog.messages == [
                f"verifier_reference_counts family=sop_refs "
                f"duplicate_count={duplicate_count} out_of_scope_count={out_of_scope_count}",
            ]
            assert "private-reference-sentinel" not in caplog.text
    else:
        assert "claim_ids_to_check" not in wire_input
        assert "text" not in sent_payloads[-1]

    response_document.update(temperature=0.2, top_p=0.8)
    defaults = await make_port(adapter, limits=limits).invoke(request)
    settings = {item.name: item for item in defaults.effective_settings}
    assert settings["temperature"].requested is settings["top_p"].requested is None
    assert settings["temperature"].effective == 0.2 and settings["top_p"].effective == 0.8
    if implementation in (OPENAI_MODEL_DEFAULTS_VERIFIER, OPENAI_REQUIRED_CLAIMS_VERIFIER):
        assert parse_observed_verifier_result(request, defaults, checked.claims) == response.claim_checks
    else:
        with pytest.raises(ObservedVerifierValueError, match="settings"):
            parse_observed_verifier_result(request, defaults, checked.claims)
    response_document.pop("temperature")
    response_document.pop("top_p")

    response_document["max_output_tokens"] = None
    missing = await make_port(adapter, limits=limits).invoke(request)
    assert missing.status == CALL_COMPLETED and missing.adapter_invoked
    with pytest.raises(ObservedVerifierValueError, match="settings") as missing_error:
        parse_observed_verifier_result(request, missing, checked.claims)
    assert missing_error.value.reason == "verifier-settings-max-output-tokens-unreported"

    response_document["max_output_tokens"] = 256
    echoed = await make_port(adapter, limits=limits).invoke(request)
    assert echoed.status == CALL_COMPLETED and echoed.adapter_invoked
    with pytest.raises(ObservedVerifierValueError, match="settings") as echo_error:
        parse_observed_verifier_result(request, echoed, checked.claims)
    assert echo_error.value.reason == "verifier-settings-max-output-tokens-echo-mismatch"

    def observed_value(item: EffectiveSetting, effective: float) -> EffectiveSetting:
        return EffectiveSetting(
            name=item.name, requested=item.requested, effective=effective, status="applied", reason=None,
        )

    default_echoes = result.model_copy(update={"effective_settings": tuple(
        observed_value(item, 1.0) if item.name in ("temperature", "top_p") else item
        for item in result.effective_settings
    )})
    if implementation in (OPENAI_DEFAULTS_VERIFIER, OPENAI_MODEL_DEFAULTS_VERIFIER, OPENAI_REQUIRED_CLAIMS_VERIFIER):
        assert parse_observed_verifier_result(request, default_echoes, checked.claims) == response.claim_checks
    else:
        with pytest.raises(ValueError, match="settings"):
            parse_observed_verifier_result(request, default_echoes, checked.claims)

    for name, invalid in (("temperature", 0.5), ("top_p", 0.5), ("max_output_tokens", 256)):
        mismatch = result.model_copy(update={"effective_settings": tuple(
            observed_value(item, invalid) if item.name == name else item
            for item in result.effective_settings
        )})
        if implementation in (OPENAI_MODEL_DEFAULTS_VERIFIER, OPENAI_REQUIRED_CLAIMS_VERIFIER) and name in ("temperature", "top_p"):
            assert parse_observed_verifier_result(request, mismatch, checked.claims) == response.claim_checks
        else:
            with pytest.raises(ValueError, match="settings"):
                parse_observed_verifier_result(request, mismatch, checked.claims)

    wrong_model = model.model_copy(update={"model_id": "unexpected-model"})
    with pytest.raises(ValueError, match="model"):
        parse_observed_verifier_result(
            request, default_echoes.model_copy(update={"resolved_model": wrong_model}), checked.claims,
        )
