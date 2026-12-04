"""Scripted common-factor fixtures; never actual provider-quality evidence."""

from hashlib import sha256

import rfc8785
from tool_call_test_setup import configured as old_configured
from tool_call_test_setup import resources

from incident_platform.contracts.baselines import B1
from incident_platform.experiments.inputs.benchmark_hashes import (
    hash_benchmark_comparison_settings,
    hash_benchmark_config,
)
from incident_platform.experiments.inputs.benchmark_settings import (
    MODEL_TEST_SETTINGS,
    ModelBenchmarkRunSettings,
)
from incident_platform.output.reference_output_context import (
    common_policy_hash,
    parse_common_policy,
)
from incident_platform.output.shared_verifier import (
    MODEL_WORKER_TRANSPORT,
    NeutralVerifierProfile,
    verifier_identity,
)
from incident_platform.scenario.model import ScenarioDefinition


def configured(flag=B1):
    old, source = old_configured(flag)
    value = old.model_dump(mode="json")
    common = value["common_factors"]
    verifier = NeutralVerifierProfile(schema_id="neutral_verifier_profile",
        implementation="check_source_claims", transport=MODEL_WORKER_TRANSPORT,
        model=old.common_factors.model, settings=old.common_factors.inference.settings.model_copy(update={"seed": old.randomness.requested_seed}),
        limits=old.common_factors.inference.limits, timeout_ms=old.common_factors.inference.timeout_ms)
    resource = resources().model_dump(mode="json")
    resource["inference_limits"] = common["inference"]["limits"]
    resource["tool_limits"]["max_attempts"] = 2
    policy = common["acceptance"]
    policy["assessor"] = verifier_identity(verifier).model_dump(mode="json")
    policy["policy"]["max_agent_calls"] = resource["max_calls"]
    common["verifier"] = verifier.model_dump(mode="json")
    common["resources"] = {key: resource[key] for key in common["resources"]}
    # Source/counter/response policies and prompts belong to each actual producer,
    # not to the physical resources used by both workflows.
    for key in ("source_transition_policy", "response_contract", "response_adapter"):
        common["resources"].pop(key, None)
    common["validator"] = {"status": "resolved", "reason": None, "identity": "common-output-acceptance", "version": common_policy_hash(parse_common_policy(policy))}
    common["tool_registry"] = {"status": "resolved", "reason": None, "identity": "common-read-only-tools", "version": "sha256-" + sha256(rfc8785.dumps(resource["tools"])).hexdigest()}
    initial = value["configuration_specific"].get("initial_state_declarations")
    value.update(schema_id=MODEL_TEST_SETTINGS, configuration_specific={"kind": "single_agent",
        "reasoning_input": "raw_evidence" if flag == B1 else "incident_state",
        "resources": resource, "initial_state_declarations": initial,
        "counting_policy": "count-source-tool-calls"},
        config_hash={"status": "unavailable", "value": None, "reason": "configuration construction"}, comparison_inputs_hash={"status": "unavailable", "value": None, "reason": "configuration construction"})
    parsed = ModelBenchmarkRunSettings.model_validate(value)
    return ModelBenchmarkRunSettings.model_validate(parsed.model_copy(update={"config_hash": hash_benchmark_config(parsed),
        "comparison_inputs_hash": hash_benchmark_comparison_settings(parsed)})), source


def selected_config(flag: str = B1) -> tuple[ModelBenchmarkRunSettings, ScenarioDefinition]:
    config, source = configured(flag)
    document = config.model_dump(mode="json")
    common = document["common_factors"]
    common["inference"]["limits"]["max_input_chars"] = 100000
    common["resources"]["inference_limits"]["max_input_chars"] = 100000
    common["verifier"]["limits"]["max_input_chars"] = 100000
    document["configuration_specific"]["resources"]["inference_limits"]["max_input_chars"] = 100000
    common["acceptance"]["assessor_timeout_ms"] = 60000
    common["acceptance"]["assessor"] = verifier_identity(NeutralVerifierProfile.model_validate(common["verifier"])).model_dump(mode="json")
    common["validator"]["version"] = common_policy_hash(parse_common_policy(common["acceptance"]))
    config = ModelBenchmarkRunSettings.model_validate(document)
    config = ModelBenchmarkRunSettings.model_validate(config.model_copy(update={"config_hash": hash_benchmark_config(config),
        "comparison_inputs_hash": hash_benchmark_comparison_settings(config)}))
    return config, source
