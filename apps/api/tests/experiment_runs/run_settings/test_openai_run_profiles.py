"""Focused checks of the GPT provider-defaults operator workflow."""

from json import dumps, loads
from pathlib import Path

import pytest
from test_inference_port import make_request
from workflow_plan_setup import ROOT

from incident_platform.agents.roles import RoleProfile
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.source_operations import DIGITAL_TWIN_SOURCE_TOOL
from incident_platform.experiments.commands import campaign as campaign_cli
from incident_platform.experiments.commands import campaign_run, campaign_setup
from incident_platform.experiments.inputs import build_plan as observed_native_plan
from incident_platform.experiments.inputs.build_plan import build_observed_plans
from incident_platform.experiments.inputs.comparison_profile import make_responses_defaults_template
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_OFF
from incident_platform.experiments.inputs.settings import (
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    role_source_usage_guidance,
)
from incident_platform.experiments.inputs.transport_settings import (
    OPENAI_FINAL_JSON_POLICY,
    OPENAI_PAIRED_SOURCE_BUDGET,
    OPENAI_REQUIRED_CLAIMS_POLICY,
    OPENAI_SOURCE_CALL_LIMIT_POLICY,
    OPENAI_SOURCE_EXPOSURE_POLICY,
    ObservedResponsesTransport,
)
from incident_platform.experiments.runs.model_adapters import hidden_source_tools
from incident_platform.experiments.runs.model_requests import (
    MODEL_SOURCE_INPUT_KIND,
    source_tool_round_limit,
    source_tools_exhausted,
)
from incident_platform.inference.model import INPUT_TOO_LARGE
from incident_platform.output.check_source_claims import OPENAI_REQUIRED_CLAIMS_VERIFIER
from incident_platform.persistence.roles.source_role_records import PLANNING_COPY_FINDINGS_PROMPT


def test_openai_profiles_are_distinct_and_use_default_sampling() -> None:
    ids = ("gpt-6-luna", "gpt-6-sol", "gpt-5.6-sol")
    templates = [make_responses_defaults_template(ROOT, model) for model in ids]
    assert len({template.suite_id for template in templates}) == len(ids)
    for model, template in zip(ids, templates, strict=True):
        common = template.common_factors
        assert (common.model.provider, common.model.model_id) == ("openai", model)
        assert isinstance(common.transport, ObservedResponsesTransport)
        assert common.transport.settings_evidence_policy == OPENAI_REQUIRED_CLAIMS_POLICY
        assert common.transport.parallel_tool_calls is False
        assert common.transport.tool_choice_policy == OPENAI_SOURCE_CALL_LIMIT_POLICY
        assert common.transport.final_json_policy == OPENAI_FINAL_JSON_POLICY
        settings_without_source_rules = common.transport.model_dump(mode="json")
        settings_without_source_rules.pop("final_json_policy")
        settings_without_source_rules.pop("tool_choice_policy")
        settings_without_source_rules.pop("source_tool_exposure")
        settings_without_source_rules.pop("source_budget_policy")
        settings_without_source_rules.pop("single_agent_sop_policy")
        assert ObservedResponsesTransport.model_validate(settings_without_source_rules).model_dump(mode="json") == settings_without_source_rules
        assert common.verifier.implementation == OPENAI_REQUIRED_CLAIMS_VERIFIER
        settings = common.inference.settings
        assert settings.temperature is settings.top_p is settings.seed is None
        assert settings.max_output_tokens == 16_384


def test_prepare_reopens_saved_openai_settings_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_credentials(*args: object, **kwargs: object) -> None:
        pytest.fail("prepare must not access credentials")

    monkeypatch.setattr(campaign_run, "credential_check", unexpected_credentials)
    work = tmp_path / "gpt-work"
    flags = ["prepare", "--repo", str(ROOT), "--work", str(work), "--key-env", "API_KEY"]
    args = campaign_cli.parser().parse_args([*flags, "--openai-model", "gpt-6-luna"])

    def build_once(root: Path, template, **kwargs):
        plans = build_observed_plans(root, template)
        monkeypatch.setattr(campaign_setup, "build_observed_plans", lambda *_, **kwargs: plans)
        return plans

    monkeypatch.setattr(campaign_setup, "build_observed_plans", build_once)
    setup = campaign_setup.prepare(args)
    assert setup.runtime.provider_key_env == "API_KEY"
    assert [len(plan.configs) for plan in setup.plans] == [120, 120]
    assert all(
        sum(config.configuration != B4 for config in plan.configs) == 90
        for plan in setup.plans
    )
    assert campaign_setup.prepare(args) == setup
    for plan in setup.plans:
        config = plan.configs[0]
        common = config.common_factors
        assert isinstance(common.transport, ObservedResponsesTransport)
        assert common.transport.source_tool_exposure == OPENAI_SOURCE_EXPOSURE_POLICY
        assert hidden_source_tools(config) == (
            frozenset({DIGITAL_TWIN_SOURCE_TOOL}) if config.dt_condition == DIGITAL_TWIN_OFF else frozenset()
        )
        transport_without_exposure = common.transport.model_copy(update={"source_tool_exposure": None})
        config_without_exposure = config.model_copy(update={
            "common_factors": common.model_copy(update={"transport": transport_without_exposure}),
        })
        assert hidden_source_tools(config_without_exposure) == frozenset()
    args.openai_model = "gpt-6-sol"
    with pytest.raises(campaign_setup.CampaignSetupError, match="PROFILE_CHANGED"):
        campaign_setup.prepare(args)


def test_openai_cli_rejects_router_model_id_and_mixed_selection(tmp_path: Path) -> None:
    flags = ["prepare", "--repo", str(ROOT), "--work", str(tmp_path / "new")]
    for extra, expected in (
        (["--openai-model", "cx/gpt-6-luna"], "OPENAI_MODEL_ID_INVALID"),
        (["--openai-model", "gpt-6-luna", "--gemini-model", "gemini-test"], "PROFILE_SELECTION_CONFLICT"),
    ):
        with pytest.raises(campaign_setup.CampaignSetupError, match=expected):
            campaign_setup.prepare(campaign_cli.parser().parse_args([*flags, *extra]))


def test_saved_campaign_rejects_a_changed_settings_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = observed_native_plan.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(observed_native_plan, "load_comparison_cases", lambda _root: (case,))
    work = tmp_path / "campaign"
    arguments = campaign_cli.parser().parse_args([
        "prepare", "--repo", str(ROOT), "--work", str(work), "--openai-model", "gpt-6-luna",
    ])
    setup = campaign_setup.prepare(arguments)
    assert campaign_setup.prepare(arguments) == setup
    path = work / "setup" / "plans" / "dt-on" / "plan.json"
    document = loads(path.read_bytes())
    document["configs"][0]["config_hash"]["value"] = "0" * 64
    path.write_text(dumps(document))
    with pytest.raises(ValueError, match="observed config hash"):
        campaign_setup.prepare(arguments)


def test_raw_output_prompt_keeps_the_same_single_agent_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = observed_native_plan.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(observed_native_plan, "load_comparison_cases", lambda _root: (case,))
    template = make_responses_defaults_template(ROOT, "gpt-6-luna")
    assert template.single_agent_prompt.instruction_set == "copy-source-findings"
    assert template.planning_instruction_set == PLANNING_COPY_FINDINGS_PROMPT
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
        api_key=SecretStr("sample-model-key"), registry=ToolRegistry([]),
        http_limits=ResponsesHTTPLimits(
            max_request_bytes=transport.limits.max_request_bytes,
            max_response_bytes=transport.limits.max_response_bytes,
        ),
    )
    # Match the verifier's nested JSON string and repeated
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
    assert old_port._request_rejection(within) == INPUT_TOO_LARGE
    assert port._request_rejection(within) is None
    assert port._request_rejection(above) == INPUT_TOO_LARGE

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
            assert common.inference.settings.settings_id == "openai-provider-defaults"
            assert common.inference.settings.temperature is common.inference.settings.top_p is None
            if cell.configuration in (B1, B2):
                assert (cell.source_tool_attempt_limit, source_tool_round_limit(cell)) == (2, 2)
                for rounds in range(3):
                    material = dumps({
                        "input_kind": MODEL_SOURCE_INPUT_KIND,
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
                hidden = hidden_source_tools(cell)
                assert (DIGITAL_TWIN_SOURCE_TOOL in hidden) == (cell.dt_condition == DIGITAL_TWIN_OFF)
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
                            "input_kind": MODEL_SOURCE_INPUT_KIND,
                            "tool_rounds": 0, "prior_tool_results": [{}] * prior,
                        }),
                        tools=tuple(tool.declaration for tool in common.resources.tools),
                    )
                    assert source_tools_exhausted(
                        request, max_tool_rounds=source_tool_round_limit(cell),
                        max_tool_attempts=cell.source_tool_attempt_limit,
                    ) is (prior == 3)
        single_agents = [config.configuration_specific for config in plan.configs
                         if config.configuration in (B1, B2)]
        assert len(single_agents) == 2
        assert all(isinstance(config, ObservedSingleConfiguration) for config in single_agents)
        b1, b2 = single_agents
        assert isinstance(b1, ObservedSingleConfiguration) and isinstance(b2, ObservedSingleConfiguration)
        assert (b1.reasoning_input, b2.reasoning_input) == ("raw_evidence", "incident_state")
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
    from incident_platform.output.output_with_source_findings import ObservedStructuredOutput

    schema = ObservedStructuredOutput.model_json_schema()
    assert schema["$defs"]["ObservedAssessment"]["properties"]["claims"]["minItems"] == 1
    assert (
        "Include at least one evidence-grounded claim in assessment.claims, even when requesting "
        "more information: state what the available evidence does establish, without inventing "
        "facts, citations, or certainty."
    ) in text
    assert (
        "For a outcome.status of human_handoff, give a nonblank string stating exactly what the "
        "operator must decide. For final_recommendation or information_required, use "
        "JSON null for outcome.operator_decision_requested, not a string."
    ) in text
    assert "request_information when specific obtainable facts alone would unblock safe progress" in text
    assert "human_handoff when safe progress requires a decision by an authorized operator" in text
    assert "critical safety conflict cannot be resolved using the supplied evidence and permitted tools" in text
    assert "they do not replace the operator decision" in text
    assert "always obtain a real SOP evaluation with source.sop.evaluate" in text
    assert "read it first so the SOP evaluation can use it" in text


async def test_roles_other_than_planning_echo_the_state_binding() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from incident_state_test_data import initial_state

    from incident_platform.agents.role_settings import get_role_settings
    from incident_platform.experiments.runs.model_requests import build_reasoning_request
    from incident_platform.inference.model import RunContext
    from incident_platform.output.reference_output import StateOutputBasis
    from incident_platform.persistence.roles.source_role_records import (
        PLANNING_COPY_FINDINGS_PROMPT,
        load_observed_role_response,
        observed_roles,
    )
    from incident_platform.state.binding import bind_incident_state

    template = make_responses_defaults_template(ROOT, "gpt-6-luna")
    assert template.planning_instruction_set == PLANNING_COPY_FINDINGS_PROMPT
    role = get_role_settings(observed_roles(require_state_binding=True)[0])
    old_role = get_role_settings(observed_roles()[0])
    assert role.allowed_operations == old_role.allowed_operations
    assert role.allowed_tools == old_role.allowed_tools
    assert role.version == old_role.version == RoleProfile.CHECK_SOURCES
    assert "input.basis.state" in role.instructions and "input.basis.state" not in old_role.instructions
    state = initial_state()
    source = SimpleNamespace(basis=StateOutputBasis(kind="state", state=bind_incident_state(state)),
        verify_basis=AsyncMock(return_value=()), verified_state=AsyncMock(return_value=state),
        evidence_sources=(), delivered_receipt_ids=(), evaluations=(),
        context=RunContext(run_id=state.run_id, incident_id=state.incident_id, trace_id="test-role-trace",
                           state_version=state.state_version, role=None),
        source_profile=SimpleNamespace(sop=(), digital_twin=()))
    calls = SimpleNamespace(prefix=(), tools=(), require_current_sources=lambda _source: None)
    config = SimpleNamespace(
        common_factors=template.common_factors,
        configuration=B3,
        suite_id="role-binding-check",
        uses_paired_source_budget=True,
    )
    request, _ = await build_reasoning_request(config, sources=source, calls=calls, call_id="test-role-call",
        role=role, round_index=0, tool_rounds=0)
    material = json.loads(request.messages[1].content)
    assert "role_response_schema" in material and "output_schema" not in material
    assert material["allowed_state_operations"] == list(role.allowed_operations)

    bare = material["basis"]["state"]
    response = {"schema_id": "source_run_role_reply",
        "role_id": role.role_id, "role_profile": role.version, "basis": bare,
        "reason": "No supported change", "proposals": [], "output": None, "claim_checks": []}
    assert load_observed_role_response(json.dumps(response)).basis == bind_incident_state(state)
    with pytest.raises(ValueError):
        load_observed_role_response(json.dumps({**response, "basis": material["basis"]}))

    previous, _ = await build_reasoning_request(config, sources=source, calls=calls, call_id="previous_role_call",
        role=old_role, round_index=0, tool_rounds=0)
    prior_material = json.loads(previous.messages[1].content)
    assert "output_schema" in prior_material and "allowed_state_operations" not in prior_material
