"""Scripted common-factor fixtures; never actual provider-quality evidence."""

from hashlib import sha256

import rfc8785
from tool_execution_fixtures import configured as old_configured
from tool_execution_fixtures import resources

from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.output.common_context import common_policy_version, parse_common_policy
from incident_platform.output.neutral_verifier import NeutralVerifierProfile, verifier_identity


def configured(flag="B1"):
    old, source = old_configured(flag)
    value = old.model_dump(mode="json")
    common = value["common_factors"]
    verifier = NeutralVerifierProfile(schema_id="neutral_verifier_profile", schema_version="1.0.0",
        implementation="neutral-common-verifier-r1", transport_version="shared-native-projections-r1",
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
    # not to the representation-neutral physical resource projection.
    for key in ("source_transition_policy", "response_contract", "response_adapter"):
        common["resources"].pop(key, None)
    common["validator"] = {"status": "resolved", "reason": None, "identity": "common-output-acceptance", "version": common_policy_version(parse_common_policy(policy))}
    common["tool_registry"] = {"status": "resolved", "reason": None, "identity": "common-read-only-tools", "version": "sha256-" + sha256(rfc8785.dumps(resource["tools"])).hexdigest()}
    initial = value["configuration_specific"].get("initial_state_declarations")
    value.update(schema_version="6.0.0", configuration_specific={"kind": "single_agent",
        "reasoning_input": "raw_evidence" if flag == "B1" else "canonical_incident_state",
        "resources": resource, "initial_state_declarations": initial,
        "counting_policy": "actual-source-handler-count-r1"},
        config_hash={"status": "unavailable", "value": None, "reason": "configuration construction"}, shared_factors_fingerprint={"status": "unavailable", "value": None, "reason": "configuration construction"})
    parsed = ExperimentConfigV6.model_validate(value)
    return ExperimentConfigV6.model_validate(parsed.model_copy(update={"config_hash": config_hash_v6(parsed),
        "shared_factors_fingerprint": shared_hash_v6(parsed)})), source
