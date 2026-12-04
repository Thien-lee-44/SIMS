"""Check state workflows with real PostgreSQL and scripted model replies."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace
from uuid import uuid4

import pytest
import rfc8785
from conftest import Database
from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import create_async_engine
from test_inference_port import fixed_clock, fixed_monotonic
from test_run_logs import MemoryLog
from workflow_plan_setup import ROOT, observed_template

from incident_platform.agents.role_ids import (
    ROLE_EVIDENCE_CHECKING,
    ROLE_PLANNING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
)
from incident_platform.agents.router import FindRoutingFactsInState
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, POLICY_HANDOFF
from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.saved_run_coverage import pair_saved_b3_b4
from incident_platform.experiments.inputs import build_plan as plan_module
from incident_platform.experiments.inputs.build_plan import (
    ObservedCampaignTemplate,
    build_observed_plans,
    build_selected_b4_plans,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedNativePlan,
    ObservedRoleConfiguration,
    add_run_settings_hashes,
)
from incident_platform.experiments.runs.b4_progress import (
    B4ProgressReader,
    B4RoutingTestPlan,
    check_b4_routing_test_settings,
    load_b4_routing_test_plan,
    use_b4_routing_test_rules,
)
from incident_platform.experiments.runs.call_history import ModelCallRunner
from incident_platform.experiments.runs.model_calls import CaseModelCalls
from incident_platform.experiments.runs.run_case import (
    run_observed_attempt,
)
from incident_platform.experiments.runs.run_dependencies import (
    ObservedAttemptEnvironment,
    ObservedCampaignInstallation,
)
from incident_platform.experiments.runs.run_selected_cases import (
    UnconfirmedCaseError,
    run_selected_cases,
)
from incident_platform.experiments.runs.set_up_case import (
    B4RunApproval,
    check_b4_plan_approval,
)
from incident_platform.experiments.sources.case_catalog import (
    ComparisonCase,
    load_comparison_cases,
)
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.setup_case_sources import (
    CaseSourceSetup,
    RunCaseSelection,
)
from incident_platform.experiments.sources.source_read_log import (
    CaseSourceLog,
)
from incident_platform.experiments.storage.archive import (
    ObservedNativeAttempt,
    UnfinishedCaseAttempt,
    _check_selected_b4,
    observed_usage,
)
from incident_platform.experiments.storage.check_original_run import (
    check_original_run_artifacts,
)
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_TIMED_OUT,
    FactorReference,
    path_safe_id,
)
from incident_platform.guidance.model_choice import ChooseWithModel
from incident_platform.guidance.service import GuidanceChoice, GuidanceService
from incident_platform.guidance.settings import GuidanceSettings
from incident_platform.guidance.store import (
    GuidanceStore,
    GuideRequest,
    GuideScope,
    Passage,
)
from incident_platform.inference import (
    FakeInferenceAdapter,
    FakeReply,
    InferenceLimits,
    InferencePort,
)
from incident_platform.inference.model import (
    CALL_CANCELLED,
    CALL_COMPLETED,
    SETTING_NAMES,
    InferenceRequest,
    InferenceResult,
    RunContext,
    SourceToolKind,
    ToolRequest,
)
from incident_platform.output import source_output_checks as observed_acceptance
from incident_platform.output.check_source_claims import (
    ObservedVerifierProfile,
    observed_verifier_identity,
)
from incident_platform.output.output_with_source_findings import parse_observed_output
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    observed_policy_version,
)
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.source_role_history_store import (
    ReadStateRoutingFacts,
    SourceRoleHistoryStore,
)
from incident_platform.persistence.roles.source_role_records import (
    ObservedRoleProfile,
    ObservedRoleRound,
    ObservedRouting,
)
from incident_platform.persistence.roles.source_run_completion import (
    SourceRunCompletionStore,
)
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.sop.location_evaluation_io import case_evaluation_reference
from incident_platform.sop.location_models import StateCaseSopEvaluation
from incident_platform.sop.raw_evaluation import SopCheckKind
from incident_platform.sop.source_profile import reuse_case_source_checks
from incident_platform.state.run_completion import load_run_completion_state
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED
from incident_platform.tracing.run_logs import (
    LOG_EVENT_RUN_FINISHED,
    LOG_HANDOFF,
    use_run_logs,
)


def select_fire_case(monkeypatch: pytest.MonkeyPatch) -> ComparisonCase:
    case = next(case for case in load_comparison_cases(ROOT) if case.case_id == "smoke-in-corridor-complete-evidence")
    monkeypatch.setattr(plan_module, "load_comparison_cases", lambda _root: (case,))
    return case


def build_scripted_plans(*, sandbox: B4RoutingTestPlan | None = None):
    document = observed_template().model_dump(mode="json")
    common = document["common_factors"]
    # Explicit synthetic resource limits, shared by every configuration. No
    # experimentally chosen model settings or routing predicates are changed.
    limits = common["inference"]["limits"] | {"max_input_chars": 1_000_000, "max_output_chars": 200_000}
    common["inference"]["limits"] = limits
    common["resources"]["limits"] = limits
    common["verifier"]["limits"] = limits
    common["transport"]["limits"].update(max_request_bytes=1_100_000, max_response_bytes=300_000)
    common["resources"]["max_calls"] = 12
    common["resources"]["tool_limits"].update(max_input_chars=100_000, max_output_bytes=300_000)
    common["acceptance"]["policy"]["max_agent_calls"] = 12
    verifier = ObservedVerifierProfile.model_validate(common["verifier"])
    common["acceptance"]["assessor"] = observed_verifier_identity(verifier).model_dump(mode="json")
    acceptance = ObservedAcceptancePolicy.model_validate(common["acceptance"])
    common["validator"] = FactorReference.resolved(
        "observed-output-acceptance", observed_policy_version(acceptance)).model_dump(mode="json")
    document["adaptive_policy"]["max_agent_calls"] = 12
    template = ObservedCampaignTemplate.model_validate(document)
    if sandbox is not None:
        template = use_b4_routing_test_rules(template, sandbox)
        available = {case.case_id for case in plan_module.load_comparison_cases(ROOT)}
        selected = frozenset(case.case_id for case in sandbox.cases if case.case_id in available)
        _, plans = build_selected_b4_plans(ROOT, template, selected)
        return plans
    return build_observed_plans(ROOT, template)


class ScriptedObservedAdapter(FakeInferenceAdapter):
    """Build each reply from the request so no expected answer enters the workflow."""

    def __init__(self):
        super().__init__((), provider="openai", supported_settings=frozenset(SETTING_NAMES))

    async def generate(self, request):
        value = strict_json_loads(request.messages[1].content)
        if value.get("schema_id") == "observed_verifier_input":
            material = strict_json_loads(value["claim_material_json"])
            response = {"schema_id": "observed_verifier_response",
                "basis": value["context"]["basis"], "claim_checks": [{
                    "claim_id": claim["claim_id"], "status": CLAIM_UNCERTAIN,
                    "reason": "Scripted uncertainty, not a quality claim check.",
                    **{name: claim["original"][name] for name in ("evidence_refs", "sop_refs", "digital_twin_refs")},
                } for claim in material]}
        else:
            role = request.context.role
            observations = value["source_observations"]
            if role in (None, ROLE_SOP_CONTEXT_RETRIEVAL) and not observations:
                resource_id = value["source_resources"]["sop"][0]
                self._replies.append(FakeReply(tool_requests=(ToolRequest(name=SOP_CHECK_TOOL,
                    source_kind=SourceToolKind.CASE, arguments_json=rfc8785.dumps({"resource_id": resource_id}).decode()),)))
                return await super().generate(request)
            if role not in (None, ROLE_PLANNING):
                response = {"schema_id": "source_run_role_reply", "role_id": role,
                    "role_profile": "check_sources", "basis": value["basis"]["state"],
                    "reason": "The test reply proposes no state change.",
                    "proposals": [], "output": None, "claim_checks": []}
            else:
                evaluation = StateCaseSopEvaluation.model_validate(next(observation["artifact"]
                    for observation in observations if observation["artifact"]["schema_id"] == SopCheckKind.STATE_LOCATION))
                source = evaluation.selection.sop
                citation = {"evaluation": case_evaluation_reference(evaluation).model_dump(mode="json"),
                    "step_ref": {"sop_id": source.sop_id, "step_set": source.step_set,
                                 "step_id": evaluation.steps[0].step_id}}
                state = value["state"]
                missing = [{**{key: item[key] for key in ("missing_information_id", "question", "required_by")},
                            "evidence_refs": []} for item in state["mandatory_missing_information"]]
                conflicts = [{key: item[key] for key in ("conflict_id", "propositions", "evidence_refs")}
                             for item in state["conflicts"] if item["status"] == "unresolved"]
                response = {"schema_id": "output_with_source_findings",
                    "run_id": request.context.run_id, "incident_id": request.context.incident_id,
                    "basis": value["basis"], "assessment": {
                        "summary": "The selected source observations require independent review.",
                        "claims": [{"claim_id": "review", "statement": "Review the supplied SOP observations.",
                                    "evidence_refs": [], "sop_refs": [citation], "digital_twin_refs": []}]},
                    "recommended_decision": "human_handoff", "proposed_actions": [],
                    "unresolved_conflicts": conflicts, "mandatory_missing_information": missing,
                    "source_findings": value["source_findings"],
                    "outcome": {"status": "human_handoff", "reason": "Independent review is required.",
                                 "operator_decision_requested": "Review unresolved source observations."}}
                parse_observed_output(response)
        self._replies.append(FakeReply(completion_text=rfc8785.dumps(response).decode()))
        return await super().generate(request)


@dataclass
class WorkflowTestRuns:
    configs: dict[str, ObservedNativeConfig]
    adapters: dict[str, FakeInferenceAdapter]
    run: Callable[..., Awaitable[tuple[ObservedNativeAttempt, list[UnfinishedCaseAttempt]]]]
    check_saved_run: Callable[..., Awaitable[None]]
    get_role_store: Callable[..., SourceRoleHistoryStore]
    campaign: ObservedCampaignInstallation


def install_test_runs(store, tmp_path, *, plan=None, namespace="observed-pg", b2_adapter=None,
                      sandbox: B4RoutingTestPlan | None = None) -> WorkflowTestRuns:
    if plan is None:
        _, plan = build_scripted_plans(sandbox=sandbox)
    configs = {config.configuration: config for config in plan.configs
               if config.scenario.scenario_instance_id == "smoke-in-corridor-complete-evidence"}
    if sandbox is not None:
        check_b4_routing_test_settings(configs[B4], sandbox)
    originals = {case.case_id: case.scenario for case in load_comparison_cases(ROOT)}
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    sequence, clock, ticks = count(), fixed_clock(), fixed_monotonic()
    adapters = {baseline: ScriptedObservedAdapter() for baseline in (B2, B3, B4)}

    if b2_adapter is not None:
        adapters[B2] = b2_adapter

    def new_id():
        return f"{namespace}-{next(sequence)}"

    def checkpoint(config, ids, *, create=True):
        return CaseSourceLog(authority_directory=authority / "sources" / path_safe_id(ids.run_id),
            artifact_directory=bundles / "source-observations" / path_safe_id(ids.run_id),
            binding=load_case_sources(ROOT, config.scenario.scenario_instance_id, config.dt_condition),
            ingestion_context=RunContext(run_id=ids.run_id, incident_id=ids.incident_id,
                trace_id=ids.ingestion_trace_id, state_version=None, role=None), create=create)

    def sources(config, ids, *, create=True):
        return CaseSourceSetup(ROOT, (RunCaseSelection(ids.run_id, ids.incident_id,
            ids.ingestion_trace_id, config.scenario.scenario_instance_id, config.dt_condition),),
            checkpoints={ids.run_id: checkpoint(config, ids, create=create)})

    def raw(_context):
        raise AssertionError("State test cannot open the raw evidence reader")

    environment = ObservedAttemptEnvironment(repository_root=ROOT, catalog=load_seed_catalog(ROOT / "scenarios"),
        store=store, adapter_factory=lambda config: adapters[config.configuration], sources_for=sources,
        raw_for=raw,
        routing_facts_reader=B4ProgressReader() if sandbox else ReadStateRoutingFacts(FindRoutingFactsInState()),
        service_id="saved-run-store",
        new_id=new_id, clock=lambda: next(clock), monotonic=lambda: next(ticks))

    async def run(baseline):
        config = configs[baseline]
        unfinished_attempt = UnfinishedCaseAttempt(reservation=ReservedAttempt(config_id=config.config_id,
            run_id=new_id(), trace_id=new_id(), retry_of_run_id=None, usage=observed_usage((), ())),
            incident_id=new_id(), ingestion_trace_id=new_id(), execution_id=new_id(),
            started_at=environment.clock().isoformat(), scenario=originals[config.scenario.scenario_instance_id],
            stage="reserved", initial_saved_state_id=None, current_basis=None, execution=None,
            action_trace=None, ingestion_trace=None, inputs={}, role_history_files={}, decision_files={}, completed_attempt=None)
        published = []

        async def publish(value: UnfinishedCaseAttempt) -> None:
            # The application callback saves the invocation as it was called,
            # using the original call record and model runner.
            published.append(UnfinishedCaseAttempt.model_validate(value))

        # Use the same per-run source checks as the command that calls this workflow.
        with reuse_case_source_checks():
            result = await run_observed_attempt(config, unfinished_attempt, environment, publish=publish)
        return result, published

    async def inspect(config, attempt):
        # This inspector reads the saved records. The run command first checks
        # the original checkpoint chain.
        await check_original_run_artifacts(store=store, config=config, attempt=attempt,
            sources_for=lambda selected, ids: sources(selected, ids, create=False), raw_for=raw,
            source_checkpoint=lambda selected, ids: checkpoint(selected, ids, create=False),
            authority_directory=authority, service_id=environment.service_id)

    def role_store(config):
        specific = config.configuration_specific
        profile = ObservedRoleProfile(schema_id=RoleRecordKind.COMPARISON_PROFILE,
            config_id=config.config_id, config_hash=config.config_hash.value, configuration=config.configuration,
            roles=specific.roles if isinstance(specific, ObservedRoleConfiguration) else (),
            orchestration=specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None,
            max_agent_calls=config.common_factors.resources.max_calls, run_limits=config.common_factors.acceptance.policy)
        return SourceRoleHistoryStore(store, service_id=environment.service_id, profile=profile, calls=None,
                                   clock=lambda: "2026-11-18T00:00:00Z")

    async def close() -> None:
        return None

    runtime = ObservedCampaignInstallation(plan, environment, inspect, close, check_recorded_attempt=inspect)
    return WorkflowTestRuns(configs=configs, adapters=adapters, run=run, check_saved_run=inspect,
                        get_role_store=role_store, campaign=runtime)


@pytest.mark.parametrize(("baseline", "expected_calls"), [
    pytest.param(B2, 3, id="single-agent-state"),
    pytest.param(B3, 6, id="fixed-roles"),
])
async def test_state_workflow_checks_sources_before_saving_handoff(store, tmp_path, monkeypatch, baseline, expected_calls):
    select_fire_case(monkeypatch)
    original_submit = SourceRunCompletionStore.submit
    recovered_results = []

    async def submit_twice(completion_store, execution_id):
        outcomes = await asyncio.gather(original_submit(completion_store, execution_id), original_submit(completion_store, execution_id))
        assert outcomes[0] == outcomes[1]
        recovered_results.extend(outcomes)
        return outcomes[0]

    monkeypatch.setattr(SourceRunCompletionStore, "submit", submit_twice)
    runs = install_test_runs(store, tmp_path)
    attempt, published = await runs.run(baseline)
    assert attempt.record.execution_status == RUN_COMPLETED, attempt.record.failure_details
    assert attempt.record.final_outcome == HUMAN_HANDOFF
    assert len(recovered_results) == 2
    assert attempt.acceptance.result.output is None
    assert len(runs.adapters[baseline].received) == len(attempt.calls) == expected_calls
    assert attempt.source_receipts and all(tool.status == TOOL_CALL_SUCCEEDED for tool in attempt.tools)
    assert sum(call.request.context.role == ROLE_VERIFICATION for call in attempt.calls) == 1
    decision_state = load_run_completion_state(attempt.decision_files["decision/state.json"])
    assert decision_state.active_basis == attempt.record.final_basis.state
    assert decision_state.state_version == decision_state.active_basis.state_version + 1
    await runs.check_saved_run(runs.configs[baseline], attempt)
    role_store = runs.get_role_store(runs.configs[baseline])
    history = await role_store.inspect(attempt.record.role_execution_id)
    if baseline == B3:
        roles = [event.observation.role_id for event in history.events
                 if isinstance(event.observation, ObservedRoleRound) and event.observation.complete]
        assert roles == [ROLE_SITUATION_ASSESSMENT, ROLE_EVIDENCE_CHECKING, ROLE_SOP_CONTEXT_RETRIEVAL, "planning"]
        assert history.acceptance.verifier_call_id == attempt.acceptance.verifier_call_id
    active = await store.state_at(decision_state.active_basis)
    assert not active.sop_applicability and not active.digital_twin_context_refs
    assert active.mandatory_missing_information == runs.configs[baseline].configuration_specific.initial_state_declarations.mandatory_missing_information
    assert active.routing_metadata.retrieval_count == (1 if baseline == B3 else 0)
    decision_reader = SourceRunCompletionStore(role_store, sources=None, clock=lambda: "never")
    assert await decision_reader.artifacts(history.execution.execution_id) == attempt.decision_files
    changed = dict(attempt.decision_files)
    changed["decision/outcome.json"] = b"{}"
    with pytest.raises(ValueError, match="original files returned by the installed store"):
        await runs.check_saved_run(runs.configs[baseline], replace(attempt, decision_files=changed))
    assert len(runs.adapters[baseline].received) == expected_calls
    assert any(saved_run.execution and saved_run.execution.call_prefix and saved_run.execution.call_prefix[-1].result is None
               for saved_run in published)


@pytest.mark.parametrize("matching_limits", [
    pytest.param(True, id="same-role-limits"),
    pytest.param(False, id="different-role-limits"),
])
async def test_saved_role_runs_pair_only_after_both_matching_results_exist(
    store, tmp_path, monkeypatch, matching_limits,
):
    from incident_platform.experiments.storage.archive import (
        COMPARISON_RESULT,
        load_saved_run,
        save_run,
    )
    from incident_platform.experiments.storage.publish_files import load_final_result

    case = select_fire_case(monkeypatch)
    _, plan = build_scripted_plans()
    b4_config = next(config for config in plan.configs if config.configuration == B4)
    if not matching_limits:
        settings = b4_config.model_dump(mode="json")
        settings["configuration_specific"]["orchestration"]["max_rounds_per_role"] += 1
        b4_config = add_run_settings_hashes(settings)
        plan = ObservedNativePlan.model_validate({
            **plan.model_dump(),
            "configs": tuple(b4_config if config.configuration == B4 else config for config in plan.configs),
        })
    runs = install_test_runs(store, tmp_path, plan=plan)
    review = tmp_path / "review.txt"
    review.write_text("Review the saved B4 settings and source access.", encoding="utf-8")
    approval_file = tmp_path / "approval.json"
    approval_file.write_text(B4RunApproval(
        schema_id="b4_run_approval", reviewer_id="test-reviewer",
        plan_sha256=hash_bytes(write_model_json(plan)), review_path=review.name,
        review_sha256=hash_bytes(review.read_bytes()),
        b4_config_hashes={b4_config.config_id: b4_config.config_hash.value},
    ).model_dump_json(), encoding="utf-8")

    originals = review.read_bytes()
    review.write_bytes(b"changed after approval")
    with pytest.raises(ValueError, match="differs from the approved file"):
        check_b4_plan_approval(plan, approval_file)
    review.write_bytes(originals)
    check_b4_plan_approval(plan, approval_file)

    async def keep_result(_config: ObservedNativeConfig, _result: ObservedNativeAttempt) -> None:
        return None

    b4, = await run_selected_cases(
        installations={DIGITAL_TWIN_OFF: runs.campaign}, on_result=keep_result,
        baseline_ids=frozenset({B4}), requested_condition=DIGITAL_TWIN_OFF,
    )
    assert not runs.adapters[B3].received
    assert "reference_b3_run_id" not in b4.record.model_dump()
    assert "reference_b3" not in b4_config.model_dump()
    first = await save_run(
        tmp_path / "first_saved_result", plan=plan, attempts=(b4,), source=lambda _: case.scenario,
        check_run_artifacts=runs.check_saved_run, export_id="first_saved_result",
        created_at="2026-11-18T00:00:00Z",
    )
    assert not pair_saved_b3_b4(plan, first)
    b3, = await run_selected_cases(
        installations={DIGITAL_TWIN_OFF: runs.campaign}, on_result=keep_result,
        baseline_ids=frozenset({B3}), requested_condition=DIGITAL_TWIN_OFF,
    )
    saved_order = (b4, b3)

    assert b3.record.execution_status == RUN_COMPLETED, b3.record.failure_details
    assert b4.record.execution_status == RUN_COMPLETED, b4.record.failure_details
    assert b4.record.final_outcome == POLICY_HANDOFF
    assert b4.acceptance is None and not b4.calls and not runs.adapters[B4].received
    assert b4.record.incident_id != b3.record.incident_id
    history = await runs.get_role_store(runs.configs[B4]).inspect(b4.record.role_execution_id)
    routing = [event.observation for event in history.events if isinstance(event.observation, ObservedRouting)]
    assert len(routing) == 1 and routing[0].action == "a7" and routing[0].reason == "unknown"
    assert "unknown" in routing[0].facts.model_dump().values()
    decision_state = load_run_completion_state(b4.decision_files["decision/state.json"])
    assert decision_state.final_decision.outcome == HUMAN_HANDOFF
    await runs.check_saved_run(runs.configs[B4], b4)

    directory = tmp_path / "saved-comparison"
    plan = runs.campaign.plan
    saved = await save_run(
        directory, plan=plan, attempts=saved_order, source=lambda _: case.scenario,
        check_run_artifacts=runs.check_saved_run, export_id="scripted-comparison",
        created_at="2026-11-18T00:00:00Z",
    )
    reopened = await load_saved_run(
        directory, expected_plan=plan, source=lambda _: case.scenario,
        check_run_artifacts=runs.check_saved_run,
    )
    assert reopened == saved
    pairs = pair_saved_b3_b4(plan, reopened)
    if matching_limits:
        assert len(pairs) == 1
        assert pairs[0]["b3"]["run_id"] == b3.record.run_id
        assert pairs[0]["b4"]["run_id"] == b4.record.run_id
        assert pairs[0]["b4"]["model_calls"] == 0
    else:
        assert not pairs
    assert [attempt.record for attempt in reopened.attempts] == [attempt.record for attempt in saved_order]
    assert {item.config_id for item in reopened.manifest.missing_or_unexecuted} == {
        runs.configs[baseline].config_id for baseline in (B1, B2)
    }
    assert load_final_result(directory) is None
    finished_plan = plan.model_copy(update={"configs": (runs.configs[B3], runs.configs[B4])})
    final_directory = tmp_path / "finished-comparison"
    finished = await save_run(
        final_directory, plan=finished_plan, attempts=saved_order, source=lambda _: case.scenario,
        check_run_artifacts=runs.check_saved_run, export_id="finished-comparison",
        created_at="2026-11-18T00:00:00Z", final=True,
    )
    assert load_final_result(
        final_directory, expected_kind=COMPARISON_RESULT, expected_entry="manifest.json",
    ) is not None
    assert await load_saved_run(
        final_directory, expected_plan=finished_plan, source=lambda _: case.scenario,
        check_run_artifacts=runs.check_saved_run,
    ) == finished
    assert not finished.manifest.missing_or_unexecuted
    assert reopened.manifest.runs == finished.manifest.runs
    assert all(reopened.content[name] == finished.content[name] for name in finished.manifest.runs)
    assert len(runs.adapters[B3].received) == 6
    assert not runs.adapters[B4].received
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM decision_outbox"))).scalar_one() == 2


async def test_adaptive_run_checks_sources_and_saves_handoff(
    store: PostgresStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_setup = load_b4_routing_test_plan(ROOT / "run_data/run_inputs/b4_routing_cases.json", ROOT)
    case = select_fire_case(monkeypatch)
    runs = install_test_runs(store, tmp_path, sandbox=sample_setup)

    logs = MemoryLog()
    with use_run_logs(logs):
        attempt, _ = await runs.run(B4)
    assert attempt.record.schema_id == "selected_b4_run"
    assert "reference_b3_run_id" not in attempt.record.model_dump()
    assert attempt.record.execution_status == RUN_COMPLETED, (attempt.record.failure_details,
        [(tool.status, tool.error_code) for tool in attempt.tools])
    assert attempt.record.final_outcome == HUMAN_HANDOFF
    roles = [call.request.context.role for call in attempt.calls]
    assert ROLE_SITUATION_ASSESSMENT in roles and "planning" in roles
    assert roles.count("verification") == 1
    assert not runs.adapters[B2].received and not runs.adapters[B3].received
    assert len(runs.adapters[B4].received) == attempt.record.usage.llm_calls.value == len(roles)

    history = await runs.get_role_store(runs.configs[B4]).inspect(attempt.record.role_execution_id)
    route = [event.observation for event in history.events if isinstance(event.observation, ObservedRouting)]
    assert route[0].action == "a1"
    assert route[-2].action == "a5" and route[-1].action == "a6"
    assert all(item.facts.source == "incident_state_and_test_run" for item in route)
    assert attempt.acceptance is not None and attempt.acceptance.result.output is None
    requested_tools = [tool.name for call in attempt.calls if call.result is not None
                       for tool in call.result.tool_requests]
    assert requested_tools == [SOP_CHECK_TOOL]
    assert attempt.source_receipts and all(tool.status == TOOL_CALL_SUCCEEDED for tool in attempt.tools)
    assert logs.events[0].name == "run_started"
    assert logs.events[-1].name == LOG_EVENT_RUN_FINISHED and logs.events[-1].result == LOG_HANDOFF
    assert all(event.run and event.run.trace_id == attempt.record.trace_id for event in logs.events)
    assert [event.route_choice for event in logs.events if event.name == "route_chosen"] == [
        item.action for item in route
    ]
    assert sum(event.name == "fallback_used" for event in logs.events) == 1
    assert any(event.name == "tool_done" and event.source_kind == "sop" for event in logs.events)
    assert all(tool.effects == "read-only" for tool in runs.configs[B4].common_factors.resources.tools)
    _check_selected_b4(runs.configs[B4], attempt, case.scenario)
    await runs.check_saved_run(runs.configs[B4], attempt)


@pytest.fixture
async def prepare_guidance_logins(database: Database) -> AsyncIterator[tuple[GuidanceStore, URL]]:
    suffix = uuid4().hex
    writer, reader = f"guide_write_{suffix}", f"guide_read_{suffix}"
    password = uuid4().hex
    schema = database.schema
    async with database.store.engine.begin() as connection:
        for role, access in ((writer, "write"), (reader, "read")):
            await connection.execute(text(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'"))
            await connection.execute(text(f"GRANT USAGE ON SCHEMA {schema} TO {role}"))
            await connection.execute(text(
                f"GRANT EXECUTE ON FUNCTION {schema}.can_use_guidance(text, text, text[]) TO {role}"
            ))
            await connection.execute(text(
                f"GRANT EXECUTE ON FUNCTION {schema}.read_guidance_handoff(text, text, text) TO {role}"
            ))
            await connection.execute(text(
                f"GRANT SELECT ON {schema}.guidance_passages, {schema}.guidance_notes TO {role}"
            ))
            await connection.execute(text("""
                INSERT INTO guidance_access VALUES (:role, 'site-one', 'staff', :access)
            """), {"role": role, "access": access})
        await connection.execute(text(
            f"GRANT INSERT, UPDATE ON {schema}.guidance_notes TO {writer}"
        ))
    url = make_url(database.url).set(password=password)
    writer_engine = create_async_engine(
        url.set(username=writer), hide_parameters=True,
        connect_args={"server_settings": {"search_path": schema}},
    )
    try:
        yield GuidanceStore(writer_engine, GuideScope("site-one", "staff", "review-guide")), url.set(username=reader)
    finally:
        await writer_engine.dispose()
        async with database.store.engine.begin() as connection:
            for role in (writer, reader):
                await connection.execute(text(f"DROP OWNED BY {role}"))
                await connection.execute(text(f"DROP ROLE {role}"))


async def test_saved_handoff_adds_only_current_approved_guidance(
    database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    prepare_guidance_logins: tuple[GuidanceStore, URL],
) -> None:
    sample_setup = load_b4_routing_test_plan(ROOT / "run_data/run_inputs/b4_routing_cases.json", ROOT)
    case = select_fire_case(monkeypatch)
    runs = install_test_runs(database.store, tmp_path, sandbox=sample_setup)
    common = runs.configs[B4].common_factors.resources
    sop, = common.source_profile.sop
    phrase = "Điện khu vực: hãy hỏi nhân viên trực."
    writer, read_url = prepare_guidance_logins
    scope = writer.scope
    store = GuidanceStore(database.store.engine, scope)
    source_sql = text("""
        INSERT INTO guidance_passages (
            site_id, scope_id, passage_id, document_id, section_id, document_revision,
            sop_id, step_set, need, approved_by, approved_at, expires_at, withdrawn_at, body
        )
        VALUES (
            :site, 'staff', :passage, 'staff-guide', 'power-desk', 'approved', :sop_id,
            :step_set, 'unverified-claim', 'reviewer', now() - interval '1 day',
            now() + make_interval(hours => :hours), :withdrawn_at, :body
        )
    """)
    async with database.store.engine.begin() as connection:
        await connection.execute(text("""
            INSERT INTO guidance_access VALUES
                (session_user, 'site-one', 'staff', 'write'),
                (session_user, 'site-one', 'staff', 'read'),
                (session_user, 'site-two', 'staff', 'read')
        """))
        await connection.execute(text("""
            INSERT INTO guidance_service_scopes (service_id, site_id, scope_id) VALUES (:service_id, 'site-one', 'staff')
        """), {"service_id": runs.campaign.environment.service_id})
        for site, passage, hours, step_set, body in (
            ("site-one", "current", 1, sop.sop.step_set, phrase),
            ("site-two", "other-site", 1, sop.sop.step_set, "Điện khu vực other-site-secret"),
            ("site-one", "expired", -1, sop.sop.step_set, "Điện khu vực expired-secret"),
            ("site-one", "wrong-sop", 1, "other-approved-sop", "Điện khu vực wrong-sop-secret"),
        ):
            await connection.execute(source_sql, {
                "site": site, "passage": passage, "hours": hours, "body": body,
                "sop_id": sop.sop.sop_id, "step_set": step_set,
                "withdrawn_at": None,
            })

    fake = FakeInferenceAdapter((FakeReply(
        completion_text='{"passage":1,"note_format":"add_to_review"}',
    ),), provider=common.model.provider, supported_settings=frozenset(SETTING_NAMES))
    picker = ChooseWithModel(InferencePort(fake, limits=InferenceLimits(
        max_input_chars=8192, max_output_chars=512, max_tools=1,
        max_tool_requests=1, max_timeout_ms=400,
    )), common.model, common.settings, 400)
    service = GuidanceService(writer, words="dien khu vuc", choose=picker)
    installation = replace(runs.campaign, guidance=service)
    original = []
    times = {}

    async def on_result(_config, attempt):
        times["original"] = perf_counter()
        times["original_cpu"] = process_time()
        receipt = attempt.record.decision_command_id
        assert receipt is not None and attempt.record.state_commit_status == "confirmed_durable"
        assert not fake.received
        assert await store.read(receipt) is None
        original.append(attempt.decision_files.copy())

    logs = MemoryLog()
    start = perf_counter()
    start_cpu = process_time()
    with use_run_logs(logs):
        attempt, = await run_selected_cases(
            installations={"off": installation}, on_result=on_result,
            case_ids=frozenset({case.case_id}), requested_condition="off", baseline_ids=frozenset({B4}),
        )
    times["done"] = perf_counter()
    times["done_cpu"] = process_time()
    receipt = attempt.record.decision_command_id
    assert receipt is not None
    assert attempt.record.final_outcome == HUMAN_HANDOFF
    assert attempt.decision_files == original[0]
    assert sum(call.request.context.role == ROLE_VERIFICATION for call in attempt.calls) == 1
    assert len(attempt.calls) == len(runs.adapters[B4].received)
    assert any(tool.status == TOOL_CALL_SUCCEEDED for tool in attempt.tools)
    assert len(fake.received) == 1, [(event.name, event.code) for event in logs.events]
    request, = fake.received
    assert request.context.trace_id == attempt.record.trace_id
    assert request.allowed_tools == ()
    assert json.loads(request.messages[1].content) == [
        {"passage": 1, "approved_text": phrase},
    ]
    note = await store.read(receipt)
    assert note is not None and note.passage.body == phrase
    assert note.passage.document_id == "staff-guide" and note.passage.section_id == "power-desk"
    assert note.note_format == "add_to_review"
    event, = [event for event in logs.events if event.name == "guidance_ready"]
    assert event.run.trace_id == attempt.record.trace_id and event.call_count == 1
    assert all(phrase not in event.to_log_json() for event in logs.events)
    assert await GuidanceStore(database.store.engine, GuideScope(
        "site-two", "staff", "review-guide",
    )).read(receipt) is None

    settings = tmp_path / "guide-read.json"
    settings.write_text(GuidanceSettings(
        site_id=scope.site_id, scope_id=scope.scope_id, policy_id=scope.policy_id,
        words="dien khu vuc", database_env="GUIDANCE_TEST_DATABASE",
        database_schema=database.schema,
    ).model_dump_json())
    reader = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "incident_platform.guidance.read_guidance",
        "--settings", str(settings), receipt,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "GUIDANCE_TEST_DATABASE": read_url.render_as_string(hide_password=False)},
    )
    stdout, stderr = await asyncio.wait_for(reader.communicate(), timeout=10)
    assert reader.returncode == 0 and stderr == b""
    assert phrase in stdout.decode() and "staff-guide / power-desk (approved)" in stdout.decode()
    assert attempt.record.final_basis is not None and attempt.record.final_basis.kind == "state"
    guide_request = GuideRequest(
        receipt, attempt.record.run_id, attempt.record.incident_id, attempt.record.trace_id,
        installation.environment.service_id, sop.sop.sop_id, sop.sop.step_set,
        attempt.record.final_basis.state.state_version + 1,
    )
    await service.add(guide_request)
    assert len(fake.received) == 1
    no_match_store = GuidanceStore(database.store.engine, replace(scope, policy_id="unmatched-guide"))
    await GuidanceService(no_match_store, words="nonexistent word", choose=picker).add(guide_request)
    assert await no_match_store.read(receipt) is None
    assert len(fake.received) == 1

    invalid = FakeInferenceAdapter((FakeReply(
        completion_text='{"passage":3,"note_format":"add_to_review"}',
    ),), provider=common.model.provider, supported_settings=frozenset(SETTING_NAMES))
    invalid_picker = ChooseWithModel(InferencePort(invalid, limits=picker.port.limits),
                                    common.model, common.settings, 400)
    invalid_store = GuidanceStore(database.store.engine, replace(scope, policy_id="wrong-choice"))
    await GuidanceService(invalid_store, words="dien khu vuc", choose=invalid_picker).add(guide_request)
    invalid_note = await invalid_store.read(receipt)
    assert len(invalid.received) == 1 and invalid_note is not None
    assert invalid_note.note_format == "check_with_staff" and invalid_note.passage.body == phrase

    retry_store = GuidanceStore(database.store.engine, replace(scope, policy_id="staff-review"))
    slow_reply = asyncio.Event()

    async def wait_for_reply(_request: GuideRequest, _passages: tuple[Passage, ...]) -> None:
        slow_reply.set()
        await asyncio.Event().wait()

    fallback = GuidanceService(
        retry_store, words="dien khu vuc", choose=wait_for_reply,
        max_parallel=1, model_seconds=0.08,
    )
    with use_run_logs(logs):
        first = asyncio.create_task(fallback.add(guide_request))
        await asyncio.wait_for(slow_reply.wait(), timeout=2)
        await fallback.add(guide_request)
        await first
    assert any(event.name == "guidance_full" for event in logs.events)
    assert any(event.name == "guidance_failed" and event.code == "timeout" for event in logs.events)
    fallback_note = await retry_store.read(receipt)
    assert fallback_note is not None and fallback_note.note_format == "check_with_staff"

    review_store = GuidanceStore(database.store.engine, replace(scope, policy_id="awaiting-operator-review"))
    slow_reply.clear()
    review_guidance = GuidanceService(review_store, words="dien khu vuc", choose=wait_for_reply)
    interrupted = asyncio.create_task(review_guidance.add(guide_request))
    await asyncio.wait_for(slow_reply.wait(), timeout=2)
    interrupted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await interrupted
    await GuidanceService(review_store, words="dien khu vuc", choose=picker).add(guide_request)
    assert len(fake.received) == 1 and await review_store.read(receipt) is None
    async with database.store.engine.connect() as connection:
        assert (await connection.execute(text("""
            SELECT status FROM guidance_notes WHERE policy_id = 'awaiting-operator-review'
        """))).scalar_one() == "reserved"

    revoked_store = GuidanceStore(database.store.engine, replace(scope, policy_id="withdrawn-review"))

    async def withdraw_then_choose(_request: GuideRequest, passages: tuple[Passage, ...]) -> GuidanceChoice:
        async with database.store.engine.begin() as connection:
            await connection.execute(text(
                "UPDATE guidance_passages SET withdrawn_at = now() WHERE passage_id = 'current'"
            ))
        return GuidanceChoice(passages[0], "add_to_review")

    await GuidanceService(revoked_store, words="dien khu vuc", choose=withdraw_then_choose).add(guide_request)
    assert await revoked_store.read(receipt) is None
    assert await retry_store.read(receipt) is None and await store.read(receipt) is None
    async with database.store.engine.connect() as connection:
        assert (await connection.execute(text("""
            SELECT status FROM guidance_notes WHERE policy_id = 'withdrawn-review'
        """))).scalar_one() == "unavailable"
    if os.environ.get("SIMS_GUIDANCE_TIMING"):
        print(json.dumps({
            "original_wall_ms": (times["original"] - start) * 1000,
            "with_guidance_wall_ms": (times["done"] - start) * 1000,
            "guidance_wall_ms": event.duration_ms,
            "original_cpu_ms": (times["original_cpu"] - start_cpu) * 1000,
            "with_guidance_cpu_ms": (times["done_cpu"] - start_cpu) * 1000,
        }))


async def test_verifier_timeout_keeps_a_saved_model_reply(
    store: PostgresStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_setup = load_b4_routing_test_plan(ROOT / "run_data/run_inputs/b4_routing_cases.json", ROOT)
    case = select_fire_case(monkeypatch)
    runs = install_test_runs(store, tmp_path, sandbox=sample_setup)
    deadline: asyncio.Timeout | None = None
    published: list[str] = []
    post_check_cancelled: list[str] = []

    def controlled_deadline(_delay: float) -> asyncio.Timeout:
        nonlocal deadline
        deadline = asyncio.timeout(None)
        return deadline

    monkeypatch.setattr(observed_acceptance, "asyncio", SimpleNamespace(
        timeout=controlled_deadline, shield=asyncio.shield,
        ensure_future=asyncio.ensure_future, CancelledError=asyncio.CancelledError,
    ))
    publish_current = ModelCallRunner._publish_current
    verify_current = CaseModelCalls._check_installed_settings

    async def publish_then_mark(call_runner: ModelCallRunner) -> None:
        await publish_current(call_runner)
        last = call_runner.prefix[-1]
        if last.request.context.role == ROLE_VERIFICATION and last.result is not None:
            assert last.result.status == CALL_COMPLETED
            published.append(last.request.call_id)

    async def interrupt_only_original_post_check(model_calls: CaseModelCalls, selection: object) -> None:
        if not published:
            await verify_current(model_calls, selection)
            return
        assert len(published) == 1 and model_calls.timeout_tail_published(published[0]) is False
        assert model_calls._calls.result_publication_acknowledged(published[0])
        assert deadline is not None
        deadline.reschedule(asyncio.get_running_loop().time())
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            post_check_cancelled.append(published[0])
            raise

    monkeypatch.setattr(ModelCallRunner, "_publish_current", publish_then_mark)
    monkeypatch.setattr(CaseModelCalls, "_check_installed_settings", interrupt_only_original_post_check)
    failures: list[tuple[str, str]] = []
    with observed_acceptance.observe_acceptance_failures(
        lambda phase, reason: failures.append((phase, reason)),
    ):
        attempt, _ = await runs.run(B4)
    assert failures == [("assessor", "assessor-supervisor-timeout")]
    assert attempt.record.schema_id == "selected_b4_run"
    assert attempt.record.execution_status == attempt.record.failure_class == RUN_TIMED_OUT
    assert attempt.record.failure_details == {"stage": "verification", "code": "VERIFIER_SUPERVISOR_TIMEOUT_POST_RESULT"}
    assert attempt.record.final_outcome is None and not attempt.decision_files and attempt.acceptance is None
    verifier = attempt.calls[-1]
    assert published == post_check_cancelled == [verifier.request.call_id]
    assert verifier.request.context.role == ROLE_VERIFICATION
    assert verifier.result is not None and verifier.result.status == CALL_COMPLETED
    assert attempt.record.usage.llm_calls.value == len(attempt.calls) == len(runs.adapters[B4].received)
    history = await runs.get_role_store(runs.configs[B4]).inspect(attempt.record.role_execution_id)
    assert history.routing is not None and history.routing.action == "a5"
    _check_selected_b4(runs.configs[B4], attempt, case.scenario)
    await runs.check_saved_run(runs.configs[B4], attempt)

async def test_verifier_timeout_allows_the_next_case_to_run(
    store: PostgresStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_id = "smoke-in-corridor-complete-evidence"
    next_case_id = "smoke-near-power-panel-complete-evidence"
    case_ids = frozenset({case_id, next_case_id})
    cases = tuple(item for item in load_comparison_cases(ROOT) if item.case_id in case_ids)
    monkeypatch.setattr(plan_module, "load_comparison_cases", lambda _root: cases)
    first_deadline: asyncio.Timeout | None = None

    def timeout_after_actual_dispatch(delay: float) -> asyncio.Timeout:
        nonlocal first_deadline
        if first_deadline is not None:
            return asyncio.timeout(delay)
        first_deadline = asyncio.timeout(None)
        return first_deadline

    # Trigger the supervisor only once the original fake adapter was invoked.
    monkeypatch.setattr(observed_acceptance, "asyncio", SimpleNamespace(
        timeout=timeout_after_actual_dispatch, shield=asyncio.shield,
        ensure_future=asyncio.ensure_future, CancelledError=asyncio.CancelledError,
    ))
    cancelled_ids: list[str] = []

    class SlowVerifier(ScriptedObservedAdapter):
        async def generate(self, request: InferenceRequest) -> InferenceResult:
            if request.context.role == ROLE_VERIFICATION:
                assert first_deadline is not None
                first_deadline.reschedule(asyncio.get_running_loop().time())
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled_ids.append(request.call_id)
                    raise
            return await super().generate(request)

    # Use invalid candidates in the on arm only to settle its bookend cells
    # with the same input order and one setup for the sources and verifier.
    on_adapter = FakeInferenceAdapter((FakeReply(completion_text="{}"), FakeReply(completion_text="{}")),
                                      provider="openai", supported_settings=frozenset(SETTING_NAMES))
    on, off = build_scripted_plans()
    first = install_test_runs(store, tmp_path / "on", plan=on, namespace="observed-pg-bookend", b2_adapter=on_adapter)
    second = install_test_runs(store, tmp_path / "off", plan=off, namespace="observed-pg-timeout", b2_adapter=SlowVerifier())
    reported: list[ObservedNativeAttempt] = []

    async def on_result(_config: object, attempt: ObservedNativeAttempt) -> None:
        reported.append(attempt)

    try:
        attempts = await run_selected_cases(installations={"on": first.campaign, "off": second.campaign},
                                        case_ids=case_ids, baseline_ids=frozenset({B2}),
                                        max_new_attempts=3, on_result=on_result)
    except UnconfirmedCaseError as error:
        attempt = error.attempts[-1]
        statuses = [model_call.result.status if model_call.result is not None else None for model_call in attempt.calls]
        pytest.fail(f"cancellation did not settle: {attempt.record.failure_details}; "
                    f"calls={statuses}; adapter_cancellations={len(cancelled_ids)}")
    assert tuple(reported) == attempts and len(attempts) == 4
    previous, timeout, subsequent, final = attempts
    assert final.record.scenario_instance_id == next_case_id and final.record.dt_condition == DIGITAL_TWIN_OFF
    assert previous.record.execution_status == RUN_FAILED and previous.record.dt_condition == DIGITAL_TWIN_ON
    assert timeout.record.scenario_instance_id == case_id and timeout.record.dt_condition == DIGITAL_TWIN_OFF
    assert timeout.record.execution_status == timeout.record.failure_class == RUN_TIMED_OUT
    assert timeout.record.failure_details == {"stage": "verification", "code": "VERIFIER_SUPERVISOR_TIMEOUT"}
    assert timeout.record.final_outcome is None and timeout.acceptance is None
    assert not timeout.decision_files
    assert timeout.record.usage.llm_calls.value == len(timeout.calls) == 3
    assert len(cancelled_ids) == 1 and timeout.calls[-1].request.call_id == cancelled_ids[0]
    assert timeout.calls[-1].result is not None and timeout.calls[-1].result.status == CALL_CANCELLED
    assert subsequent.record.scenario_instance_id == next_case_id and subsequent.record.dt_condition == DIGITAL_TWIN_ON
    assert subsequent.record.execution_status == RUN_FAILED and subsequent.record.failure_class == "invalid_output"
    assert len(on_adapter.received) == 2 and subsequent.calls[0].result is not None
