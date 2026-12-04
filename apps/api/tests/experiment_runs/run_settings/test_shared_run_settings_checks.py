"""Shared physical/verification factors remain exact across native representations."""

from hashlib import sha256

import pytest
import rfc8785
from batch_cases import configured
from comparison_cases import matrix
from pydantic import ValidationError

from incident_platform.contracts.baselines import B2
from incident_platform.experiments.inputs.benchmark_settings import (
    ModelBenchmarkFactors,
    ModelBenchmarkRunSettings,
)
from incident_platform.output.shared_verifier import NeutralVerifierProfile, verifier_identity


@pytest.fixture(scope="module")
def raw_config() -> ModelBenchmarkRunSettings:
    return configured()[0]


@pytest.fixture(scope="module")
def role_config() -> ModelBenchmarkRunSettings:
    plan, _source = matrix()
    return plan.configs[-1]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("tool_timeout", "source timeout exceeds"),
        ("tool_order", "distinct and sorted"),
        ("limits", "physical inference limits differ"),
        ("model", "verifier must share reasoning model"),
        ("verifier_timeout", "verifier timeout differs"),
        ("assessor", "verifier differs from full acceptance"),
        ("output", "requires output with evidence"),
        ("validator", "validator listed in the output review rules"),
        ("tool_rounds", "up to two tool call attempts"),
        ("call_limit", "reservation limit must match"),
    ],
)
def test_common_factors_reject_changed_actual_resources(
    raw_config: ModelBenchmarkRunSettings,
    fault: str,
    reason: str,
) -> None:
    value = raw_config.common_factors.model_dump(mode="json")
    if fault == "tool_timeout":
        value["resources"]["tool_timeout_ms"] = (
            value["resources"]["tool_limits"]["max_timeout_ms"] + 1
        )
    elif fault == "tool_order":
        value["resources"]["tools"].reverse()
    elif fault == "limits":
        value["resources"]["inference_limits"]["max_input_chars"] += 1
    elif fault == "model":
        value["verifier"]["model"]["provider"] = "different-provider"
    elif fault == "verifier_timeout":
        value["verifier"]["timeout_ms"] += 1
    elif fault == "assessor":
        value["acceptance"]["assessor"]["implementation_version"] = "other-version"
    elif fault == "output":
        value["output"] = "state_output"
    elif fault == "validator":
        value["validator"]["version"] = "other-version"
    elif fault == "tool_rounds":
        value["resources"]["tool_limits"]["max_attempts"] = 3
    else:
        value["resources"]["max_calls"] += 1
    with pytest.raises(ValidationError, match=reason):
        ModelBenchmarkFactors.model_validate(value)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("settings_seed", "effective common settings"),
        ("single_tool_limit", "single-agent physical factor differs"),
        ("raw_declarations", "B1 uses raw evidence"),
    ],
)
def test_single_agent_checks_settings_and_input_format(
    raw_config: ModelBenchmarkRunSettings,
    fault: str,
    reason: str,
) -> None:
    value = raw_config.model_dump(mode="json")
    if fault == "settings_seed":
        value["randomness"]["requested_seed"] = 999
    elif fault == "single_tool_limit":
        value["configuration_specific"]["resources"]["tool_limits"]["max_attempts"] = 1
    else:
        state, _source = configured(B2)
        value["configuration_specific"]["initial_state_declarations"] = (
            state.configuration_specific.initial_state_declarations.model_dump(mode="json")
        )
    with pytest.raises(ValidationError, match=reason):
        ModelBenchmarkRunSettings.model_validate(value)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("orchestration", "scheduler limits differ"),
        ("model", "role effective common factor differs: model"),
        ("physical_limit", "role physical factor differs: tool_limits"),
        ("catalog", "role tools exceed actual common catalog"),
    ],
)
def test_fixed_roles_cannot_hide_effective_factor_or_catalog_drift(
    role_config: ModelBenchmarkRunSettings,
    fault: str,
    reason: str,
) -> None:
    value = role_config.model_dump(mode="json")
    specific = value["configuration_specific"]
    if fault == "orchestration":
        specific["orchestration"]["max_rounds_per_role"] -= 1
    elif fault == "model":
        profile = specific["profile"]
        profile["model"]["provider"] = "different-provider"
        profile["verifier"]["model"]["provider"] = "different-provider"
        profile["acceptance"]["assessor"] = verifier_identity(
            NeutralVerifierProfile.model_validate(profile["verifier"])
        ).model_dump(mode="json")
    elif fault == "physical_limit":
        specific["profile"]["tool_limits"]["max_input_chars"] += 1
    else:
        common = value["common_factors"]
        common["resources"]["tools"] = []
        common["tool_registry"]["version"] = "sha256-" + sha256(rfc8785.dumps([])).hexdigest()
    with pytest.raises(ValidationError, match=reason):
        ModelBenchmarkRunSettings.model_validate(value)
