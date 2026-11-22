"""Compact verifier is a lossless new projection, not new source authority."""
import json

import httpx
import pytest
import rfc8785
from observed_native_fixtures import ROOT
from pydantic import SecretStr
from test_inference_port import LIMITS, make_port, make_request
from test_observed_output import setup

from incident_platform.experiments.dev30_profile import (
    openai_defaults_template,
    with_openai_compact_verifier,
    with_openai_verifier_basis_echo,
    with_openai_verifier_evidence_aliases,
)
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.inference.model import RunContext
from incident_platform.inference.openai_responses import OpenAIResponsesAdapter, ResponsesHTTPLimits
from incident_platform.output.compact_claim_material import CompactClaimMaterial, compact_claim_material
from incident_platform.output.observed_acceptance import ObservedVerifierValueError, _claim_material
from incident_platform.output.observed_validator import validate_observed_output
from incident_platform.output.observed_verifier import (
    COMPACT_BASIS_ECHO_VERIFIER_PROMPT,
    COMPACT_EVIDENCE_ALIASES_VERIFIER_PROMPT,
    COMPACT_VERIFIER_PROMPT,
    OPENAI_COMPACT_BASIS_ECHO_VERIFIER,
    OPENAI_COMPACT_CLAIMS_VERIFIER,
    OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER,
    OPENAI_REQUIRED_CLAIMS_VERIFIER,
    VERIFIER_PROMPT,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    build_observed_verifier_request,
    is_observed_verifier_request,
    observed_verifier_identity,
    parse_observed_verifier_result,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import load_sop_definition_v2
from incident_platform.tools.executor import ToolRegistry


def test_compact_verifier_retains_source_views_formats_order_and_multiplicity() -> None:
    first = {"evidence_id": "same-id", "schema_version": "1.0.0", "payload": {"literal": "é"}}
    second = {**first, "schema_version": "2.0.0", "quality": None}
    raw = {"schema_id": "raw_dt_context", "context_id": "same", "scope": {"entity": "raw"}}
    state = {"schema_id": "dt_context", "context_id": "same", "scope": {"entity": "state"}}
    source_sop = {"sop_id": "sop", "sop_data_version": "r2", "steps": ["step"]}
    distinct_sop = {**source_sop, "steps": ["other-step"]}
    legacy = [
        {"claim_id": "a", "statement": "one", "original": {"scope": "a"}, "evidence": [first, second, first],
         "sops": [source_sop, distinct_sop], "contexts": [raw]},
        {"claim_id": "b", "statement": "two", "original": {"scope": "b"}, "evidence": [second],
         "sops": [distinct_sop, source_sop, distinct_sop], "contexts": [state, raw, state]},
    ]
    encoded = rfc8785.dumps(legacy)
    result = compact_claim_material(encoded)
    assert result.expanded() == encoded
    assert CompactClaimMaterial.model_validate_json(result.model_dump_json()).expanded() == encoded
    assert result.evidence == (first, second)
    assert result.contexts == (raw, state)
    assert result.claims[0].evidence_indices == (0, 1, 0)
    assert result.claims[1].evidence_indices == (1,)
    assert result.claims[1].context_indices == (1, 0, 1)
    assert result.claims[1].sop_indices == (1, 0, 1)
    invalid = result.claims[0].model_copy(update={"evidence_indices": (3,)})
    with pytest.raises(ValueError, match="missing source row"):
        result.model_copy(update={"claims": (invalid, result.claims[1])}).expanded()


def test_cooling_fixture_compact_wire_reduces_repeated_complete_sop_beneath_same_cap() -> None:
    binding = bind_dev30_sources(ROOT, "equipment-cooling-degradation-01.clean", "on")
    sop = load_sop_definition_v2(binding.sop_bytes).model_dump(mode="json")
    legacy = rfc8785.dumps([
        {"claim_id": f"claim-{i}", "statement": "Fixture source repeatedly cited.",
         "original": {"claim_id": f"claim-{i}"}, "evidence": (), "sops": (sop,), "contexts": ()}
        for i in range(14)
    ])
    compact = compact_claim_material(legacy)
    before = len(rfc8785.dumps({"claim_material_json": legacy.decode()}).decode())
    after = len(rfc8785.dumps({"claim_material": compact.model_dump(mode="json")}).decode())
    print(f"synthetic repeated cooling SOP projection chars: {before} -> {after}")
    assert compact.expanded() == legacy
    assert len(compact.sops) == 1
    assert before > 400_000 > after


def test_compact_profile_change_is_opt_in_only() -> None:
    old = openai_defaults_template(ROOT, "gpt-6-luna")
    exact = old.model_dump_json()
    selected = with_openai_compact_verifier(old)
    assert old.model_dump_json() == exact
    assert old.common_factors.verifier.implementation == OPENAI_REQUIRED_CLAIMS_VERIFIER
    assert selected.common_factors.verifier.implementation == OPENAI_COMPACT_CLAIMS_VERIFIER
    assert selected.suite_id != old.suite_id
    assert selected.common_factors.resources == old.common_factors.resources
    assert selected.common_factors.transport == old.common_factors.transport
    assert selected.common_factors.inference == old.common_factors.inference
    assert selected.common_factors.acceptance.policy == old.common_factors.acceptance.policy
    fixed = with_openai_verifier_basis_echo(selected)
    assert fixed.common_factors.verifier.implementation == OPENAI_COMPACT_BASIS_ECHO_VERIFIER
    assert fixed.suite_id != selected.suite_id
    assert fixed.common_factors.verifier.settings == selected.common_factors.verifier.settings
    assert fixed.common_factors.resources == selected.common_factors.resources
    assert fixed.common_factors.transport == selected.common_factors.transport
    assert fixed.common_factors.acceptance.policy == selected.common_factors.acceptance.policy
    aliased = with_openai_verifier_evidence_aliases(fixed)
    assert aliased.common_factors.verifier.implementation == OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER
    assert aliased.common_factors.verifier.settings == fixed.common_factors.verifier.settings
    assert aliased.common_factors.resources == fixed.common_factors.resources
    assert aliased.common_factors.acceptance.policy == fixed.common_factors.acceptance.policy


@pytest.mark.parametrize("raw", [False, True])
async def test_compact_verifier_build_parse_and_original_scope_match(raw: bool) -> None:
    candidate, context, owner, _ = setup(raw=raw)
    # Deliver an actual original fixture record through the independent source
    # double; the inherited setup intentionally contains only SOP citations.
    original_case = load_dev30_catalog(ROOT)[0]
    record = next(value for event in original_case.scenario.events
                  for key in type(event).model_fields if hasattr(value := getattr(event, key), "evidence_id"))
    reference = EvidenceSourceRef(schema_id=record.schema_id, schema_version=record.schema_version,
                                  run_id=context.run_id, evidence_id=record.evidence_id)
    context = context.model_copy(update={"evidence_sources": (reference,)})
    candidate["assessment"]["claims"][0]["evidence_refs"] = (reference,)

    async def verify_basis(selected, refs):
        assert selected == context.basis and refs == (reference,)
        return (record,)

    owner.verify_basis = verify_basis
    sample = make_request(provider="openai", seed=None)
    limits = LIMITS.model_copy(update={"max_input_chars": 500_000})
    model = sample.model.model_copy(update={"revision_status": "unavailable"})
    calls = []
    for implementation in (
        OPENAI_REQUIRED_CLAIMS_VERIFIER, OPENAI_COMPACT_CLAIMS_VERIFIER, OPENAI_COMPACT_BASIS_ECHO_VERIFIER,
        OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER,
    ):
        profile = ObservedVerifierProfile(
            schema_id="observed_verifier_profile", schema_version="1.0.0",
            implementation=implementation, transport_version="shared-observed-projections-r1",
            model=model, settings=sample.settings.model_copy(update={"temperature": None}),
            limits=limits, timeout_ms=5000,
        )
        installed = context.model_copy(update={"bundle": context.bundle.model_copy(update={
            "assessor": observed_verifier_identity(profile),
        })})
        checked = await validate_observed_output(candidate, installed, sources=owner)
        assert checked.output is not None
        basis = installed.basis
        call = build_observed_verifier_request(
            profile, call_id="verification-call",
            run_context=RunContext(
                run_id=installed.run_id, incident_id=installed.incident_id, trace_id="verification-trace",
                state_version=basis.state.state_version if basis.kind == "state" else None, role="verification",
            ),
            candidate=checked.output, context=installed, claims=checked.claims,
        )
        calls.append(call)
        doc = json.loads(call.messages[1].content)
        assert is_observed_verifier_request(call)
        assert doc["required_judgment_claim_ids"] == [claim.claim_id for claim in checked.claims]
        if call.prompt == VERIFIER_PROMPT:
            assert doc["schema_version"] == "1.0.0"
            assert doc["claim_material_json"].encode() == _claim_material(checked.claims)
            assert "claim_material" not in doc
        else:
            assert CompactClaimMaterial.model_validate(doc["claim_material"]).expanded() == _claim_material(checked.claims)
            assert "claim_material_json" not in doc
            if implementation == OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER:
                assert call.prompt == COMPACT_EVIDENCE_ALIASES_VERIFIER_PROMPT and doc["schema_version"] == "4.0.0"
                assert doc["response_basis"] == doc["context"]["basis"] == doc["candidate"]["basis"]
                assert set(doc["evidence_aliases"]) == {claim.claim_id for claim in checked.claims}
                assert all(len(doc["evidence_aliases"][claim.claim_id]) == len(claim.original.evidence_refs)
                           for claim in checked.claims)
            elif implementation == OPENAI_COMPACT_BASIS_ECHO_VERIFIER:
                assert call.prompt == COMPACT_BASIS_ECHO_VERIFIER_PROMPT and doc["schema_version"] == "3.0.0"
                assert doc["response_basis"] == doc["context"]["basis"] == doc["candidate"]["basis"]
                assert "top-level response_basis" in call.messages[0].content
            else:
                assert call.prompt == COMPACT_VERIFIER_PROMPT and doc["schema_version"] == "2.0.0"
                assert "response_basis" not in doc

        response = ObservedVerifierResponse(
            schema_id="observed_verifier_response", schema_version="1.0.0", basis=installed.basis,
            judgments=tuple({
                "claim_id": item.claim_id, "status": "uncertain", "reason": "Synthetic uncertainty.",
                "evidence_refs": item.original.evidence_refs
                if implementation == OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER else (),
                "sop_refs": (), "digital_twin_refs": (),
            } for item in checked.claims),
        )
        response_document = response.model_dump(mode="json")
        if implementation == OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER:
            response_document["schema_version"] = "2.0.0"
            for judgment in response_document["judgments"]:
                del judgment["evidence_refs"]
                judgment["evidence_aliases"] = doc["evidence_aliases"][judgment["claim_id"]]
        def handle(sent: httpx.Request) -> httpx.Response:
            assert json.loads(sent.content)["text"] == {"format": {"type": "json_object"}}
            return httpx.Response(200, json={
                "object": "response", "status": "completed", "error": None, "model": model.model_id,
                "max_output_tokens": profile.settings.max_output_tokens,
                "output": [{"type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": rfc8785.dumps(response_document).decode()}]}],
            })
        adapter = OpenAIResponsesAdapter(
            api_key=SecretStr("synthetic-fixture"), registry=ToolRegistry([]),
            http_limits=ResponsesHTTPLimits(max_request_bytes=1_000_000, max_response_bytes=300_000),
            transport=httpx.MockTransport(handle), no_tools_json_object=is_observed_verifier_request,
        )
        result = await make_port(adapter, limits=limits).invoke(call)
        assert parse_observed_verifier_result(call, result, checked.claims) == response.judgments
        if implementation == OPENAI_COMPACT_CLAIMS_VERIFIER:
            with_ref = next(claim for claim in checked.claims if claim.original.sop_refs)
            selected = next(item for item in response.judgments if item.claim_id == with_ref.claim_id)
            original_ref = with_ref.original.sop_refs[0]
            judgments = tuple(
                item.model_copy(update={"sop_refs": (original_ref, original_ref)}) if item == selected else item
                for item in response.judgments
            )
            malformed = result.model_copy(update={
                "completion_text": response.model_copy(update={"judgments": judgments}).model_dump_json(),
            })
            with pytest.raises(ObservedVerifierValueError) as scope:
                parse_observed_verifier_result(call, malformed, checked.claims)
            assert scope.value.reason == "verifier-judgment-reference-scope"
            claim = next(item for item in doc["claim_material"]["claims"] if item["sop_indices"])
            claim["sop_indices"] = []
            altered = call.model_copy(update={"messages": (call.messages[0], call.messages[1].model_copy(
                update={"content": rfc8785.dumps(doc).decode()},
            ))})
            with pytest.raises(ObservedVerifierValueError) as tampered:
                parse_observed_verifier_result(altered, result, checked.claims)
            assert tampered.value.reason == "verifier-claim-material"
        if implementation == OPENAI_COMPACT_EVIDENCE_ALIASES_VERIFIER:
            summary = next(j for j in response_document["judgments"] if j["claim_id"] == "assessment-summary")
            owned = tuple(summary["evidence_aliases"])
            assert owned
            foreign = next(alias for claim_id, aliases in doc["evidence_aliases"].items()
                           if claim_id != "assessment-summary" for alias in aliases)
            assert foreign not in owned
            for wrong in ([foreign], ["unknown-alias"], [owned[0], owned[0]]):
                summary["evidence_aliases"] = wrong
                invalid = result.model_copy(update={"completion_text": rfc8785.dumps(response_document).decode()})
                with pytest.raises(ObservedVerifierValueError) as error:
                    parse_observed_verifier_result(call, invalid, checked.claims)
                assert error.value.reason == "verifier-judgment-reference-scope"
            summary["evidence_aliases"] = []
            summary["status"] = "supported"
            invalid = result.model_copy(update={"completion_text": rfc8785.dumps(response_document).decode()})
            with pytest.raises(ObservedVerifierValueError) as error:
                parse_observed_verifier_result(call, invalid, checked.claims)
            assert error.value.reason == "verifier-supported-without-source"
        if implementation == OPENAI_COMPACT_BASIS_ECHO_VERIFIER and not raw:
            wrong = response.model_dump(mode="json")
            actual_hash = wrong["basis"]["state"]["state_hash"]["value"]
            wrong["basis"]["state"]["state_hash"]["value"] = ("f" if actual_hash != "f" * 64 else "e") * 64
            mismatch = result.model_copy(update={"completion_text": rfc8785.dumps(wrong).decode()})
            with pytest.raises(ObservedVerifierValueError) as error:
                parse_observed_verifier_result(call, mismatch, checked.claims)
            assert error.value.reason == "verifier-response-basis"

            doc["response_basis"] = wrong["basis"]
            altered = call.model_copy(update={"messages": (call.messages[0], call.messages[1].model_copy(
                update={"content": rfc8785.dumps(doc).decode()},
            ))})
            with pytest.raises(ValueError, match="copy block differs from original acceptance basis"):
                parse_observed_verifier_result(altered, result, checked.claims)

    assert len(calls[1].messages[1].content) < len(calls[0].messages[1].content)
    assert 0 < len(calls[2].messages[1].content) - len(calls[1].messages[1].content) < 2_000
