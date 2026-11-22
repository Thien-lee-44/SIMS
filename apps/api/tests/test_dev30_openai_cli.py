"""Focused checks of the GPT provider-defaults operator workflow."""

from json import dumps
from pathlib import Path

import pytest
from observed_native_fixtures import ROOT
from test_inference_port import make_request

from incident_platform.experiments import dev30_cli, observed_native_plan
from incident_platform.experiments.dev30_profile import openai_defaults_template
from incident_platform.experiments.observed_native_plan import build_observed_plans
from incident_platform.experiments.observed_native_records import (
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    role_source_usage_guidance,
)
from incident_platform.experiments.observed_requests import (
    OBSERVED_PROJECTION_VERSION,
    source_tool_round_limit,
    source_tools_exhausted,
)
from incident_platform.experiments.observed_runtime_installation import openai_hidden_source_tools
from incident_platform.experiments.observed_transport import (
    OPENAI_BOUNDED_TOOLS_POLICY,
    OPENAI_FINAL_JSON_POLICY,
    OPENAI_PAIRED_SOURCE_BUDGET,
    OPENAI_REQUIRED_CLAIMS_POLICY,
    OPENAI_SOURCE_EXPOSURE_POLICY,
    ObservedResponsesTransport,
)
from incident_platform.output.observed_verifier import OPENAI_REQUIRED_CLAIMS_VERIFIER
from incident_platform.persistence.observed_role_records import OBSERVED_PLANNING_FINISH_R8


def test_openai_profiles_are_distinct_and_use_default_sampling() -> None:
    ids = ("gpt-6-luna", "gpt-6-sol", "gpt-5.6-sol")
    templates = [openai_defaults_template(ROOT, model) for model in ids]
    assert len({template.suite_id for template in templates}) == len(ids)
    for model, template in zip(ids, templates, strict=True):
        common = template.common_factors
        assert (common.model.provider, common.model.model_id) == ("openai", model)
        assert isinstance(common.transport, ObservedResponsesTransport)
        assert common.transport.settings_evidence_policy == OPENAI_REQUIRED_CLAIMS_POLICY
        assert common.transport.parallel_tool_calls is False
        assert common.transport.tool_choice_policy == OPENAI_BOUNDED_TOOLS_POLICY
        assert common.transport.final_json_policy == OPENAI_FINAL_JSON_POLICY
        legacy = common.transport.model_dump(mode="json")
        legacy.pop("final_json_policy")
        legacy.pop("tool_choice_policy")
        legacy.pop("source_tool_exposure")
        legacy.pop("source_budget_policy")
        legacy.pop("single_agent_sop_policy")
        assert ObservedResponsesTransport.model_validate(legacy).model_dump(mode="json") == legacy
        assert common.verifier.implementation == OPENAI_REQUIRED_CLAIMS_VERIFIER
        settings = common.inference.settings
        assert settings.temperature is settings.top_p is settings.seed is None
        assert settings.max_output_tokens == 16_384


def test_openai_cli_freezes_and_resumes_without_manual_profile_or_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_credentials(*args: object, **kwargs: object) -> None:
        pytest.fail("prepare must not access credentials")

    monkeypatch.setattr(dev30_cli, "credential_check", unexpected_credentials)
    work = tmp_path / "gpt-work"
    flags = ["prepare", "--repo", str(ROOT), "--work", str(work), "--key-env", "API_KEY"]
    args = dev30_cli.parser().parse_args([*flags, "--openai-model", "gpt-6-luna"])

    def build_once(root: Path, template, **kwargs):
        plans = build_observed_plans(root, template)
        monkeypatch.setattr(dev30_cli, "build_observed_plans", lambda *_, **kwargs: plans)
        return plans

    monkeypatch.setattr(dev30_cli, "build_observed_plans", build_once)
    setup = dev30_cli.prepare(args)
    assert setup.runtime.provider_key_env == "API_KEY"
    assert [len(plan.configs) for plan in setup.plans] == [120, 120]
    assert all(
        sum(config.configuration != "B4" for config in plan.configs) == 90
        for plan in setup.plans
    )
    assert dev30_cli.prepare(args) == setup
    for plan in setup.plans:
        config = plan.configs[0]
        common = config.common_factors
        assert isinstance(common.transport, ObservedResponsesTransport)
        assert common.transport.source_tool_exposure == OPENAI_SOURCE_EXPOSURE_POLICY
        assert openai_hidden_source_tools(config) == (
            frozenset({"source.dt.retrieve"}) if config.dt_condition == "off" else frozenset()
        )
        legacy_transport = common.transport.model_copy(update={"source_tool_exposure": None})
        legacy_config = config.model_copy(update={
            "common_factors": common.model_copy(update={"transport": legacy_transport}),
        })
        assert openai_hidden_source_tools(legacy_config) == frozenset()
    args.openai_model = "gpt-6-sol"
    with pytest.raises(dev30_cli.SetupError, match="PROFILE_CHANGED"):
        dev30_cli.prepare(args)


def test_openai_cli_rejects_router_model_id_and_mixed_selection(tmp_path: Path) -> None:
    flags = ["prepare", "--repo", str(ROOT), "--work", str(tmp_path / "new")]
    for extra, expected in (
        (["--openai-model", "cx/gpt-6-luna"], "OPENAI_MODEL_ID_INVALID"),
        (["--openai-model", "gpt-6-luna", "--gemini-model", "gemini-test"], "PROFILE_SELECTION_CONFLICT"),
    ):
        with pytest.raises(dev30_cli.SetupError, match=expected):
            dev30_cli.prepare(dev30_cli.parser().parse_args([*flags, *extra]))


def test_openai_raw_output_prompt_retains_matched_single_agent_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = observed_native_plan.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(observed_native_plan, "load_dev30_catalog", lambda _root: (case,))
    template = openai_defaults_template(ROOT, "gpt-6-luna")
    assert template.single_agent_prompt.prompt_version == "openai-defaults-r10"
    assert template.role_profile_version == OBSERVED_PLANNING_FINISH_R8
    plans = build_observed_plans(ROOT, template)
    instructions = set()
    from pydantic import SecretStr

    from incident_platform.inference.openai_responses import (
        OpenAIResponsesAdapter,
        ResponsesHTTPLimits,
    )
    from incident_platform.inference.port import InferencePort
    from incident_platform.tools.executor import ToolRegistry

    limits = template.common_factors.inference.limits
    transport = template.common_factors.transport
    assert isinstance(transport, ObservedResponsesTransport)
    assert transport.limits.max_request_bytes == 1_000_000
    adapter = OpenAIResponsesAdapter(
        api_key=SecretStr("offline-test"), registry=ToolRegistry([]),
        http_limits=ResponsesHTTPLimits(
            max_request_bytes=transport.limits.max_request_bytes,
            max_response_bytes=transport.limits.max_response_bytes,
        ),
    )
    # Mirror the verifier's nested canonical JSON string and repeated owned
    # records per material claim, without any real provider or incident data.
    source_body = {"relationship": ["synthetic relation"] * 1_000}
    claims = [{"claim_id": f"claim-{i}", "contexts": [source_body]} for i in range(12)]
    within = make_request(
        provider="openai", content=dumps({"claim_material_json": dumps(claims)}), seed=None,
    )
    above = make_request(
        provider="openai", content=dumps({"claim_material_json": dumps(claims * 2)}), seed=None,
    )
    old_port = InferencePort(adapter, limits=limits.model_copy(update={"max_input_chars": 200_000}))
    assert 200_000 < adapter.input_size(within) < 400_000
    assert 400_000 < adapter.input_size(above) < 1_000_000
    port = InferencePort(adapter, limits=limits)
    assert old_port._request_rejection(within) == "INPUT_TOO_LARGE"
    assert port._request_rejection(within) is None
    assert port._request_rejection(above) == "INPUT_TOO_LARGE"

    for plan in plans:
        for cell in plan.configs:
            common = cell.common_factors
            assert isinstance(common.transport, ObservedResponsesTransport)
            assert common.transport.source_budget_policy == OPENAI_PAIRED_SOURCE_BUDGET
            assert common.transport.parallel_tool_calls is False
            assert common.resources.settings == common.verifier.settings
            assert common.inference.limits.max_input_chars == 400_000
            assert common.inference.limits == common.resources.limits == common.verifier.limits
            assert common.inference.settings.max_output_tokens == common.resources.settings.max_output_tokens == 16_384
            assert common.inference.settings.settings_version == "openai-dev30-defaults-r2"
            assert common.inference.settings.temperature is common.inference.settings.top_p is None
            if cell.configuration in ("B1", "B2"):
                assert (cell.source_tool_attempt_limit, source_tool_round_limit(cell)) == (2, 2)
                for rounds in range(3):
                    material = dumps({
                        "projection_version": OBSERVED_PROJECTION_VERSION,
                        "tool_rounds": rounds, "prior_tool_results": [{}] * rounds,
                    })
                    request = make_request(
                        provider="openai", content=material,
                        tools=tuple(tool.declaration for tool in common.resources.tools),
                    )
                    exhausted = source_tools_exhausted(
                        request, max_tool_rounds=source_tool_round_limit(cell),
                        max_tool_attempts=cell.source_tool_attempt_limit,
                    )
                    assert exhausted is (rounds == 2)
                hidden = openai_hidden_source_tools(cell)
                assert ("source.dt.retrieve" in hidden) == (cell.dt_condition == "off")
                old_transport = common.transport.model_copy(update={"source_budget_policy": None, "single_agent_sop_policy": None})
                assert "source_budget_policy" not in old_transport.model_dump()
                old_cell = cell.model_copy(update={
                    "common_factors": common.model_copy(update={"transport": old_transport}),
                })
                assert (old_cell.source_tool_attempt_limit, source_tool_round_limit(old_cell)) == (1, 1)
            else:
                assert isinstance(cell.configuration_specific, ObservedRoleConfiguration)
                assert cell.configuration_specific.orchestration.max_rounds_per_role == 3
                assert (cell.source_tool_attempt_limit, source_tool_round_limit(cell)) == (3, 2)
                assert (common.trace_limits.max_actions, common.trace_limits.max_events) == (11, 22)
                assert common.resources.max_calls == 8
                assert "final State basis" in (role_source_usage_guidance(cell, "planning") or "")
                assert role_source_usage_guidance(cell, "verification") is None
                for prior in (2, 3):
                    request = make_request(
                        provider="openai",
                        content=dumps({
                            "projection_version": OBSERVED_PROJECTION_VERSION,
                            "tool_rounds": 0, "prior_tool_results": [{}] * prior,
                        }),
                        tools=tuple(tool.declaration for tool in common.resources.tools),
                    )
                    assert source_tools_exhausted(
                        request, max_tool_rounds=source_tool_round_limit(cell),
                        max_tool_attempts=cell.source_tool_attempt_limit,
                    ) is (prior == 3)
        single_agents = [config.configuration_specific for config in plan.configs
                         if config.configuration in ("B1", "B2")]
        assert len(single_agents) == 2
        assert all(isinstance(config, ObservedSingleConfiguration) for config in single_agents)
        b1, b2 = single_agents
        assert isinstance(b1, ObservedSingleConfiguration) and isinstance(b2, ObservedSingleConfiguration)
        assert (b1.reasoning_input, b2.reasoning_input) == ("raw_evidence", "canonical_incident_state")
        assert b1.prompt == b2.prompt == template.single_agent_prompt
        assert b1.instructions == b2.instructions == template.single_agent_instructions
        instructions.add(b1.instructions)
    assert len(instructions) == 1
    text = instructions.pop()
    assert "If the supplied basis.kind is raw_evidence" in text
    assert "empty arrays for unresolved_conflicts and mandatory_missing_information" in text
    assert "keeping every item, field, value, and order; copy [] if it is empty." in text
    assert (
        "Before sending the final object, ensure every nested object and array is closed "
        "and the entire response is one complete, valid JSON object."
    ) in text
    from incident_platform.output.observed_model import ObservedStructuredOutput

    schema = ObservedStructuredOutput.model_json_schema()
    assert schema["$defs"]["ObservedAssessment"]["properties"]["claims"]["minItems"] == 1
    assert (
        "Include at least one evidence-grounded claim in assessment.claims, even when requesting "
        "more information: state what the available evidence does establish, without inventing "
        "facts, citations, or certainty."
    ) in text
    assert (
        "For a terminal.status of human_handoff, give a nonblank string stating exactly what the "
        "operator must decide. For final_recommendation or information_required, use "
        "JSON null for terminal.operator_decision_requested, not a string."
    ) in text
    assert "request_information when specific obtainable facts alone would unblock safe progress" in text
    assert "human_handoff when safe progress requires a decision by an authorized operator" in text
    assert "critical safety conflict cannot be resolved using the supplied evidence and permitted tools" in text
    assert "they do not replace the operator decision" in text
    assert "always obtain a real SOP evaluation with source.sop.evaluate" in text
    assert "retrieve it first so the SOP evaluation can use it" in text


async def test_openai_r5_nonplanning_role_uses_only_bare_state_binding_contract() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from state_fixtures import initial_state

    from incident_platform.experiments.observed_requests import reasoning_request
    from incident_platform.experiments.role_configuration import freeze_role
    from incident_platform.inference.model import RunContext
    from incident_platform.output.common_model import StateOutputBasis
    from incident_platform.persistence.observed_role_records import (
        OBSERVED_PLANNING_FINISH_R8,
        OBSERVED_ROLE_VERSION,
        load_observed_role_response,
        observed_roles,
    )
    from incident_platform.state.binding import bind_incident_state

    template = openai_defaults_template(ROOT, "gpt-6-luna")
    assert template.role_profile_version == OBSERVED_PLANNING_FINISH_R8
    role = freeze_role(observed_roles(contract_r5=True)[0])
    old_role = freeze_role(observed_roles()[0])
    assert role.allowed_operations == old_role.allowed_operations
    assert role.allowed_tools == old_role.allowed_tools
    assert role.version == old_role.version == OBSERVED_ROLE_VERSION
    assert "input.basis.state" in role.instructions and "input.basis.state" not in old_role.instructions
    state = initial_state()
    source = SimpleNamespace(basis=StateOutputBasis(kind="state", state=bind_incident_state(state)),
        verify_basis=AsyncMock(return_value=()), verified_state=AsyncMock(return_value=state),
        evidence_sources=(), delivered_receipt_ids=(), evaluations=(),
        context=RunContext(run_id=state.run_id, incident_id=state.incident_id, trace_id="test-role-trace",
                           state_version=state.state_version, role=None),
        source_profile=SimpleNamespace(sop=(), digital_twin=()))
    calls = SimpleNamespace(prefix=(), tools=(), require_source_owner=lambda _source: None)
    config = SimpleNamespace(common_factors=template.common_factors, configuration="B3", uses_paired_source_budget=True)
    request, _ = await reasoning_request(config, sources=source, calls=calls, call_id="test-role-call",
        role=role, round_index=0, tool_rounds=0)
    material = json.loads(request.messages[1].content)
    assert "role_response_schema" in material and "output_schema" not in material
    assert material["allowed_state_operations"] == list(role.allowed_operations)

    bare = material["basis"]["state"]
    response = {"schema_id": "role_response", "schema_version": "3.0.0",
        "role_id": role.role_id, "role_version": role.version, "basis": bare,
        "reason": "No supported change", "proposals": [], "output": None, "judgments": []}
    assert load_observed_role_response(json.dumps(response)).basis == bind_incident_state(state)
    with pytest.raises(ValueError):
        load_observed_role_response(json.dumps({**response, "basis": material["basis"]}))

    previous, _ = await reasoning_request(config, sources=source, calls=calls, call_id="legacy-role-call",
        role=old_role, round_index=0, tool_rounds=0)
    prior_material = json.loads(previous.messages[1].content)
    assert "output_schema" in prior_material and "allowed_state_operations" not in prior_material
