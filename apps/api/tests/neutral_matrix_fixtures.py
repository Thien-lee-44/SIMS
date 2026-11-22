"""One exact matched scripted matrix; not a model/scientific comparison."""

import json

from test_neutral_benchmark import selected_config
from test_neutral_role_adoption import profile as role_profile

from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import ToolRequest
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile


def _with_role_trace_capacity(
    config: ExperimentConfigV6, *, role_count: int
) -> ExperimentConfigV6:
    """Freeze room for one start/finish span per role before sealing identities."""
    document = config.model_dump(mode="json")
    common_limits = document["common_factors"]["resources"]["trace_limits"]
    common_limits.update(
        max_actions=common_limits["max_actions"] + role_count,
        max_events=common_limits["max_events"] + 2 * role_count,
        max_total_bytes=(
            common_limits["max_total_bytes"]
            + 2 * role_count * common_limits["max_event_bytes"]
        ),
    )
    document["configuration_specific"]["resources"]["trace_limits"] = dict(common_limits)
    parsed = ExperimentConfigV6.model_validate(document)
    return ExperimentConfigV6.model_validate(
        parsed.model_copy(
            update={
                "config_hash": config_hash_v6(parsed),
                "shared_factors_fingerprint": shared_hash_v6(parsed),
            }
        )
    )


def matrix():
    raw, source = selected_config("B1")
    state, _ = selected_config("B2")
    role_count = len(role_profile().roles)
    raw = _with_role_trace_capacity(raw, role_count=role_count)
    state = _with_role_trace_capacity(state, role_count=role_count)
    common = raw.common_factors
    profile = role_profile().model_dump(mode="json")
    profile.update(profile_id="scripted-common-neutral-fixed", model=common.model.model_dump(mode="json"),
        settings=common.verifier.settings.model_dump(mode="json"), limits=common.inference.limits.model_dump(mode="json"),
        timeout_ms=common.inference.timeout_ms, bounds=common.acceptance.policy.model_dump(mode="json"),
        acceptance=common.acceptance.model_dump(mode="json"), verifier=common.verifier.model_dump(mode="json"))
    for name in ("source_profile", "tool_limits", "tool_policy", "tool_timeout_ms", "trace_limits", "max_tools_per_call"):
        profile[name] = common.resources.model_dump(mode="json")[name]
    profile = NeutralRoleProfile.model_validate(profile)
    role = state.model_dump(mode="json")
    role.update(config_id=state.config_id + "-b3", configuration="B3", configuration_specific={
        "kind": "fixed_roles", "profile": profile.model_dump(mode="json"),
        "initial_state_declarations": state.configuration_specific.initial_state_declarations.model_dump(mode="json"),
        "orchestration": {"policy_id": "b3-fixed-five-role", "policy_version": "fixed-workflow-r1", "failure_policy": "stop_on_failure", **profile.role_execution.model_dump(mode="json")}})
    parsed = ExperimentConfigV6.model_validate(role)
    parsed = ExperimentConfigV6.model_validate(parsed.model_copy(update={"config_hash": config_hash_v6(parsed), "shared_factors_fingerprint": shared_hash_v6(parsed)}))
    return FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(raw, state, parsed)), source


class MatrixReplies(FakeInferenceAdapter):
    """Actual scripted provider: common semantic uncertainty, no operational authorization."""

    def __init__(self):
        super().__init__([])

    async def generate(self, request):
        value = json.loads(request.messages[1].content)
        if request.context.role == "verification":
            judgments = [{"claim_id": claim["claim_id"], "status": "uncertain", "reason": "Scripted engineering uncertainty only.",
                "evidence_refs": claim["original"]["evidence_refs"], "sop_refs": claim["original"]["sop_refs"],
                "digital_twin_refs": claim["original"]["digital_twin_refs"]} for claim in json.loads(value["claim_material_json"])]
            reply = FakeReply(completion_text=json.dumps({"schema_id": "neutral_verifier_response", "schema_version": "1.0.0",
                "basis": value["context"]["basis"], "judgments": judgments}))
        elif request.context.role is not None:
            scope = value["payload_scope"]
            tools = ()
            if request.context.role == "sop_context_retrieval" and not scope["context"]["sop_evaluations"]:
                tools = (ToolRequest(name="source.sop.evaluate", version="1.0.0", arguments_json='{"resource_id":"sop-main"}'),)
            needs = {item["missing_information_id"]: item
                     for item in value["projection"]["state"].get("mandatory_missing_information", [])}
            # Fresh SOP material may add mandatory needs not yet in canonical
            # State. The scripted planner must preserve both visible inventories.
            for evaluation in value["source_material"]["evaluations"]:
                for item in evaluation["missing_item_proposals"]:
                    needs[item["missing_information_id"]] = item
            missing = [{**{key: item[key] for key in ("missing_information_id", "question", "required_by")}, "evidence_ids": []}
                       for item in needs.values()]
            payload = semantic(scope, missing) if request.context.role == "planning" else None
            reply = FakeReply(completion_text=json.dumps({"schema_id": "role_response", "schema_version": "2.0.0",
                "role_id": request.context.role, "role_version": "fixed-output3-roles-r1", "basis": scope["context"]["basis"]["state"],
                "reason": "Scripted matched sourceful engineering fixture.", "proposals": [], "payload": payload, "judgments": []}), tool_requests=tools)
        elif not value["within_run_tool_transcript"]:
            reply = FakeReply(tool_requests=(ToolRequest(name="source.sop.evaluate", version="1.0.0", arguments_json='{"resource_id":"sop-main"}'),))
        else:
            needs = {item["missing_information_id"]: item for item in value["reasoning_input"].get("current_state", {}).get("mandatory_missing_information", [])}
            from incident_platform.persistence.associations import artifact_identity
            from incident_platform.sop.evaluation import parse_sop_evaluation
            selected = value["reasoning_input"]["output_context"]["sop_evaluations"]
            for entry in value["within_run_tool_transcript"]:
                refresh = entry.get("application_update", {}).get("refresh")
                if refresh and refresh["artifact"]["schema_id"] == "sop_evaluation":
                    actual = parse_sop_evaluation(refresh["artifact"])
                    if artifact_identity(actual)[1].model_dump(mode="json") in selected:
                        for item in refresh["artifact"].get("missing_item_proposals", []):
                            needs[item["missing_information_id"]] = item
            missing = [{**{key: item[key] for key in ("missing_information_id", "question", "required_by")}, "evidence_ids": []} for item in needs.values()]
            payload = semantic(None, missing)
            payload["raw_source_findings"] = [{key: finding[key] for key in ("evaluation_id", "step_id", "requirement_id")} for finding in value["available_raw_findings"]]
            reply = FakeReply(completion_text=json.dumps(payload))
        self._replies.append(reply)
        return await super().generate(request)


def semantic(scope, missing):
    return {"schema_id": "incident_semantic_payload", "schema_version": "1.0.0",
        "assessment": {"summary": "Observed incident requires review.", "claims": [{"claim_id": "claim-1",
            "statement": "The observations require review.", "evidence_ids": [], "sop_refs": [], "digital_twin_refs": []}]},
        "recommended_decision": "human_handoff", "proposed_actions": [], "unresolved_conflicts": [],
        "mandatory_missing_information": list(missing), "raw_source_findings": [],
        "terminal": {"status": "human_handoff", "reason": "Scripted uncertainty, not model quality.",
            "operator_decision_requested": "Review the actual observations."}}
