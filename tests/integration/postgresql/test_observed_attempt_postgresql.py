"""Real PostgreSQL + original DEV30 ingestion, with scripted offline responses only.

These definitions require the existing explicit PostgreSQL suite fixture. They
do not select a live provider, assert model quality or represent campaign data.
"""

import asyncio
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import rfc8785
from observed_native_fixtures import ROOT, observed_template
from test_inference_port import fixed_clock, fixed_monotonic

from incident_platform.agents.router import StateV1RoutingDeriver
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments import observed_native_plan as plan_module
from incident_platform.experiments.b4_sandbox_routing import (
    B4SandboxFixture,
    B4SandboxRoutingDeriver,
    apply_b4_sandbox_profile,
    load_b4_sandbox_fixture,
    require_b4_sandbox_config,
)
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_final_only import FinalOnlyPendingError, run_final_only
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.experiments.dev30_source_checkpoint import OwnedDev30SourceCheckpoint
from incident_platform.experiments.dev30_source_installation import Dev30RunBinding, Dev30SourceInstallation
from incident_platform.experiments.observed_attempt_runner import run_b4_diagnostic_attempt, run_observed_attempt
from incident_platform.experiments.observed_call_integration import OwnedObservedCalls
from incident_platform.experiments.owned_common_calls import OwnedCommonCalls
from incident_platform.experiments.observed_native_archive import (
    ObservedNativeAttempt, ObservedPendingAttempt, _check_b4_diagnostic_attempt, observed_usage,
)
from incident_platform.experiments.observed_native_plan import ObservedCampaignTemplate, build_observed_plans
from incident_platform.experiments.observed_native_records import ObservedRoleConfiguration
from incident_platform.experiments.observed_owned_verification import verify_owned_observed_artifacts
from incident_platform.experiments.observed_runtime_types import (
    ObservedAttemptEnvironment, ObservedCampaignInstallation,
)
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import FactorReference, path_safe_id
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import SETTING_NAMES, InferenceRequest, InferenceResult, RunContext, ToolRequest
from incident_platform.output import observed_acceptance
from incident_platform.output.observed_context import ObservedAcceptancePolicy, observed_policy_version
from incident_platform.output.observed_model import parse_observed_output
from incident_platform.output.observed_verifier import ObservedVerifierProfile, observed_verifier_identity
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.observed_role_journal import ObservedRoleJournal
from incident_platform.persistence.observed_role_records import ObservedRoleProfile, ObservedRoleRound, ObservedRouting
from incident_platform.persistence.observed_terminal_commands import ObservedTerminalStore
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.sop.development_profile import memoize_development_source_inspection
from incident_platform.sop.location_io import evaluation_reference_v2
from incident_platform.sop.location_models import SopEvaluationV2
from incident_platform.state.observed_terminal import load_observed_terminal_state
from sqlalchemy import text


def frozen_offline_plans(*, sandbox: B4SandboxFixture | None = None):
    document = observed_template().model_dump(mode="json")
    common = document["common_factors"]
    # Explicit synthetic resource bounds, shared by every configuration. No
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
        template = apply_b4_sandbox_profile(template, sandbox)
    return build_observed_plans(ROOT, template)


class ScriptedObservedAdapter(FakeInferenceAdapter):
    """Fixture responses use only the actual request, never case labels or gold."""

    def __init__(self):
        super().__init__((), provider="openai", supported_settings=frozenset(SETTING_NAMES))

    async def generate(self, request):
        value = strict_json_loads(request.messages[1].content)
        if value.get("schema_id") == "observed_verifier_input":
            material = strict_json_loads(value["claim_material_json"])
            response = {"schema_id": "observed_verifier_response", "schema_version": "1.0.0",
                "basis": value["context"]["basis"], "judgments": [{
                    "claim_id": claim["claim_id"], "status": "uncertain",
                    "reason": "Scripted uncertainty, not a quality judgment.",
                    **{name: claim["original"][name] for name in ("evidence_refs", "sop_refs", "digital_twin_refs")},
                } for claim in material]}
        else:
            role = request.context.role
            observations = value["source_observations"]
            if role in (None, "sop_context_retrieval") and not observations:
                resource_id = value["source_resources"]["sop"][0]
                self._replies.append(FakeReply(tool_requests=(ToolRequest(name="source.sop.evaluate",
                    version="2.0.0", arguments_json=rfc8785.dumps({"resource_id": resource_id}).decode()),)))
                return await super().generate(request)
            if role not in (None, "planning"):
                response = {"schema_id": "role_response", "schema_version": "3.0.0", "role_id": role,
                    "role_version": "observed-output4-roles-r1", "basis": value["basis"]["state"],
                    "reason": "No domain mutation is proposed by this scripted fixture.",
                    "proposals": [], "output": None, "judgments": []}
            else:
                evaluation = SopEvaluationV2.model_validate(next(observation["artifact"]
                    for observation in observations if observation["artifact"]["schema_id"] == "sop_evaluation"))
                source = evaluation.selection.sop
                citation = {"evaluation": evaluation_reference_v2(evaluation).model_dump(mode="json"),
                    "step_ref": {"sop_id": source.sop_id, "sop_data_version": source.sop_data_version,
                                 "step_id": evaluation.steps[0].step_id}}
                state = value["state"]
                missing = [{**{key: item[key] for key in ("missing_information_id", "question", "required_by")},
                            "evidence_refs": []} for item in state["mandatory_missing_information"]]
                conflicts = [{key: item[key] for key in ("conflict_id", "propositions", "evidence_refs")}
                             for item in state["conflicts"] if item["status"] == "unresolved"]
                response = {"schema_id": "structured_output", "schema_version": "4.0.0",
                    "run_id": request.context.run_id, "incident_id": request.context.incident_id,
                    "basis": value["basis"], "assessment": {
                        "summary": "The selected source observations require independent review.",
                        "claims": [{"claim_id": "review", "statement": "Review the supplied SOP observations.",
                                    "evidence_refs": [], "sop_refs": [citation], "digital_twin_refs": []}]},
                    "recommended_decision": "human_handoff", "proposed_actions": [],
                    "unresolved_conflicts": conflicts, "mandatory_missing_information": missing,
                    "source_findings": value["source_findings"],
                    "terminal": {"status": "human_handoff", "reason": "Independent review is required.",
                                 "operator_decision_requested": "Review unresolved source observations."}}
                parse_observed_output(response)
        self._replies.append(FakeReply(completion_text=rfc8785.dumps(response).decode()))
        return await super().generate(request)


def installed(store, tmp_path, *, plan=None, namespace="observed-pg", b2_adapter=None, sandbox: B4SandboxFixture | None = None):
    if plan is None:
        _, plan = frozen_offline_plans(sandbox=sandbox)
    configs = {config.configuration: config for config in plan.configs
               if config.scenario.scenario_instance_id == "fire-corridor-smoke-01.clean"}
    if sandbox is not None:
        require_b4_sandbox_config(configs["B4"], sandbox)
    originals = {case.case_id: case.scenario for case in load_dev30_catalog(ROOT)}
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    sequence, clock, ticks = count(), fixed_clock(), fixed_monotonic()
    adapters = {baseline: ScriptedObservedAdapter() for baseline in ("B2", "B3", "B4")}

    if b2_adapter is not None:
        adapters["B2"] = b2_adapter

    def new_id():
        return f"{namespace}-{next(sequence)}"

    def checkpoint(config, ids, *, create=True):
        return OwnedDev30SourceCheckpoint(authority_directory=authority / "sources" / path_safe_id(ids.run_id),
            artifact_directory=bundles / "source-observations" / path_safe_id(ids.run_id),
            binding=bind_dev30_sources(ROOT, config.scenario.scenario_instance_id, config.dt_condition),
            ingestion_context=RunContext(run_id=ids.run_id, incident_id=ids.incident_id,
                trace_id=ids.ingestion_trace_id, state_version=None, role=None), create=create)

    def sources(config, ids, *, create=True):
        return Dev30SourceInstallation(ROOT, (Dev30RunBinding(ids.run_id, ids.incident_id,
            ids.ingestion_trace_id, config.scenario.scenario_instance_id, config.dt_condition),),
            checkpoints={ids.run_id: checkpoint(config, ids, create=create)})

    def raw(_context):
        raise AssertionError("State test cannot install a raw evidence owner")

    environment = ObservedAttemptEnvironment(repository_root=ROOT, catalog=load_seed_catalog(ROOT / "scenarios"),
        store=store, adapter_factory=lambda config: adapters[config.configuration], sources_for=sources,
        raw_for=raw, routing_deriver=B4SandboxRoutingDeriver() if sandbox else StateV1RoutingDeriver(),
        owner_id="observed-pg-owner",
        new_id=new_id, clock=lambda: next(clock), monotonic=lambda: next(ticks))

    async def run(baseline, *, reference=None):
        config = configs[baseline]
        pending = ObservedPendingAttempt(reservation=ReservedAttempt(config_id=config.config_id,
            run_id=new_id(), trace_id=new_id(), retry_of_run_id=None, usage=observed_usage((), ())),
            incident_id=new_id(), ingestion_trace_id=new_id(), execution_id=new_id(), reference_b3_run_id=reference,
            started_at=environment.clock().isoformat(), scenario=originals[config.scenario.scenario_instance_id],
            stage="reserved", initial_snapshot_id=None, current_basis=None, execution=None,
            action_trace=None, ingestion_trace=None, inputs={}, journals={}, terminal_artifacts={}, completed_attempt=None)
        published = []

        async def publish(value):
            # Original application callback captures its immutable invocation,
            # not an imported result or a replacement inference owner.
            published.append(ObservedPendingAttempt.model_validate(value))

        if sandbox is not None:
            assert baseline == "B4" and reference is None
            return await run_b4_diagnostic_attempt(config, pending, environment, publish=publish), published
        result = await run_observed_attempt(config, pending, environment, publish=publish)
        return result, published

    async def inspect(config, attempt):
        # This direct live-test inspector is intentionally not a campaign-origin
        # claim. Production first verifies the private native checkpoint chain.
        await verify_owned_observed_artifacts(store=store, config=config, attempt=attempt,
            sources_for=lambda selected, ids: sources(selected, ids, create=False), raw_for=raw,
            source_checkpoint=lambda selected, ids: checkpoint(selected, ids, create=False),
            authority_directory=authority, owner_id=environment.owner_id)

    def journal(config):
        specific = config.configuration_specific
        profile = ObservedRoleProfile(schema_id="owned_role_episode_profile", schema_version="5.0.0",
            config_id=config.config_id, config_hash=config.config_hash.value, configuration=config.configuration,
            roles=specific.roles if isinstance(specific, ObservedRoleConfiguration) else (),
            orchestration=specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None,
            max_agent_calls=config.common_factors.resources.max_calls, bounds=config.common_factors.acceptance.policy)
        return ObservedRoleJournal(store, owner_id=environment.owner_id, profile=profile, calls=None,
                                   clock=lambda: "2026-11-18T00:00:00Z")

    async def admit_b4(_config, _archive):
        pytest.fail("B2 test may not admit B4")

    async def close() -> None:
        return None

    runtime = ObservedCampaignInstallation(plan, environment, inspect, admit_b4, close, verify_live_artifacts=inspect)
    return configs, adapters, run, inspect, journal, runtime


@pytest.mark.parametrize("baseline,expected_calls", (("B2", 3), ("B3", 6)))
async def test_actual_source2_roles_verification_and_terminal_commit(store, tmp_path, monkeypatch, baseline, expected_calls):
    original_submit = ObservedTerminalStore.submit
    reconciled = []

    async def submit_twice(owner, execution_id):
        outcomes = await asyncio.gather(original_submit(owner, execution_id), original_submit(owner, execution_id))
        assert outcomes[0] == outcomes[1]
        reconciled.extend(outcomes)
        return outcomes[0]

    monkeypatch.setattr(ObservedTerminalStore, "submit", submit_twice)
    configs, adapters, run, inspect, journal_factory, _runtime = installed(store, tmp_path)
    attempt, published = await run(baseline)
    assert attempt.record.execution_status == "completed", attempt.record.failure_details
    assert attempt.record.terminal_outcome == "human_handoff"
    assert len(reconciled) == 2
    assert attempt.acceptance.result.output is None
    assert len(adapters[baseline].received) == len(attempt.calls) == expected_calls
    assert attempt.source_receipts and all(tool.status == "succeeded" for tool in attempt.tools)
    assert sum(call.request.context.role == "verification" for call in attempt.calls) == 1
    terminal = load_observed_terminal_state(attempt.terminal_artifacts["terminal/state.json"])
    assert terminal.active_basis == attempt.record.final_basis.state
    assert terminal.state_version == terminal.active_basis.state_version + 1
    await inspect(configs[baseline], attempt)  # Historical sources still verify after terminal3.
    journal = journal_factory(configs[baseline])
    history = await journal.inspect(attempt.record.role_execution_id)
    if baseline == "B3":
        roles = [event.observation.role_id for event in history.events
                 if isinstance(event.observation, ObservedRoleRound) and event.observation.complete]
        assert roles == ["situation_assessment", "evidence_checking", "sop_context_retrieval", "planning"]
        assert history.acceptance.verifier_call_id == attempt.acceptance.verifier_call_id
    active = await store.state_at(terminal.active_basis)
    assert not active.sop_applicability and not active.digital_twin_context_refs
    assert active.mandatory_missing_information == configs[baseline].configuration_specific.initial_state_declarations.mandatory_missing_information
    assert active.routing_metadata.retrieval_count == (1 if baseline == "B3" else 0)
    terminal_reader = ObservedTerminalStore(journal, sources=None, clock=lambda: "never")
    assert await terminal_reader.artifacts(history.execution.execution_id) == attempt.terminal_artifacts
    changed = dict(attempt.terminal_artifacts)
    changed["terminal/outcome.json"] = b"{}"
    with pytest.raises(ValueError, match="original installed owner"):
        await inspect(configs[baseline], replace(attempt, terminal_artifacts=changed))
    assert len(adapters[baseline].received) == expected_calls
    assert any(snapshot.execution and snapshot.execution.call_prefix and snapshot.execution.call_prefix[-1].result is None
               for snapshot in published)


async def test_b4_original_unknown_gate_policy_stop_after_actual_same_condition_b3(store, tmp_path):
    configs, adapters, run, inspect, journal_factory, _runtime = installed(store, tmp_path)
    b3, _ = await run("B3")
    assert b3.record.execution_status == "completed", b3.record.failure_details
    b4, _ = await run("B4", reference=b3.record.run_id)
    assert b4.record.execution_status == "completed", b4.record.failure_details
    assert b4.record.reference_b3_run_id == b3.record.run_id
    assert configs["B4"].reference_b3 == configs["B3"]
    assert b4.record.terminal_outcome == "policy_handoff"
    assert b4.acceptance is None and not b4.calls and not adapters["B4"].received
    assert b4.record.incident_id != b3.record.incident_id
    history = await journal_factory(configs["B4"]).inspect(b4.record.role_execution_id)
    routing = [event.observation for event in history.events if isinstance(event.observation, ObservedRouting)]
    assert len(routing) == 1 and routing[0].action == "a7" and routing[0].reason == "unknown"
    assert "unknown" in routing[0].facts.model_dump().values()
    terminal = load_observed_terminal_state(b4.terminal_artifacts["terminal/state.json"])
    assert terminal.terminal.outcome == "human_handoff"
    await inspect(configs["B4"], b4)
    async with store.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM terminal_outbox"))).scalar_one() == 2


async def test_b4_sandbox_executes_owned_roles_and_verifier_without_external_actions(
    store: PostgresStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = load_b4_sandbox_fixture(ROOT / "experiments/dev30-b4-sandbox-r1/dev10.json", ROOT)
    case = next(case for case in load_dev30_catalog(ROOT) if case.case_id == "fire-corridor-smoke-01.clean")
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    configs, adapters, run, inspect, journal = installed(store, tmp_path, sandbox=fixture)

    with memoize_development_source_inspection():
        attempt, _published = await run("B4")
    assert attempt.record.schema_id == "observed_b4_diagnostic_run"
    assert attempt.record.reference_b3_run_id is None
    assert attempt.record.execution_status == "completed", (attempt.record.failure_details,
        [(tool.status, tool.error_code) for tool in attempt.tools])
    assert attempt.record.terminal_outcome == "human_handoff"
    roles = [call.request.context.role for call in attempt.calls]
    assert "situation_assessment" in roles and "planning" in roles
    assert roles.count("verification") == 1
    assert not adapters["B2"].received and not adapters["B3"].received
    assert len(adapters["B4"].received) == attempt.record.usage.llm_calls.value == len(roles)

    history = await journal(configs["B4"]).inspect(attempt.record.role_execution_id)
    route = [event.observation for event in history.events if isinstance(event.observation, ObservedRouting)]
    assert route[0].action == "a1"
    assert route[-2].action == "a5" and route[-1].action == "a6"
    assert all(item.facts.source == "synthetic_benchmark_owned_journal" for item in route)
    assert attempt.acceptance is not None and attempt.acceptance.result.output is None
    requested_tools = [tool.name for call in attempt.calls if call.result is not None
                       for tool in call.result.tool_requests]
    assert requested_tools == ["source.sop.evaluate"]
    assert attempt.source_receipts and all(tool.status == "succeeded" for tool in attempt.tools)
    assert all(tool.effects == "read-only" for tool in configs["B4"].common_factors.resources.tools)
    _check_b4_diagnostic_attempt(configs["B4"], attempt, case.scenario)
    await inspect(configs["B4"], attempt)


async def test_b4_diagnostic_verifier_timeout_after_published_completed_result(
    store: PostgresStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = load_b4_sandbox_fixture(ROOT / "experiments/dev30-b4-sandbox-r1/dev10.json", ROOT)
    case = next(case for case in load_dev30_catalog(ROOT) if case.case_id == "fire-corridor-smoke-01.clean")
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    configs, adapters, run, inspect, journal = installed(store, tmp_path, sandbox=fixture)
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
    publish_current = OwnedCommonCalls._publish_current
    verify_current = OwnedObservedCalls._verify_frozen_selection

    async def publish_then_mark(owner: OwnedCommonCalls) -> None:
        await publish_current(owner)
        last = owner.prefix[-1]
        if last.request.context.role == "verification" and last.result is not None:
            assert last.result.status == "completed"
            published.append(last.request.call_id)

    async def interrupt_only_original_post_check(owner: OwnedObservedCalls, selection: object) -> None:
        if not published:
            await verify_current(owner, selection)
            return
        assert len(published) == 1 and owner.timeout_tail_published(published[0]) is False
        assert owner._calls.result_publication_acknowledged(published[0])
        assert deadline is not None
        deadline.reschedule(asyncio.get_running_loop().time())
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            post_check_cancelled.append(published[0])
            raise

    monkeypatch.setattr(OwnedCommonCalls, "_publish_current", publish_then_mark)
    monkeypatch.setattr(OwnedObservedCalls, "_verify_frozen_selection", interrupt_only_original_post_check)
    failures: list[tuple[str, str]] = []
    with memoize_development_source_inspection(), observed_acceptance.observe_acceptance_failures(
        lambda phase, reason: failures.append((phase, reason)),
    ):
        attempt, _ = await run("B4")
    assert failures == [("assessor", "assessor-supervisor-timeout")]
    assert attempt.record.schema_id == "observed_b4_diagnostic_run"
    assert attempt.record.execution_status == attempt.record.failure_class == "timeout"
    assert attempt.record.failure_details == {"stage": "verification", "code": "VERIFIER_SUPERVISOR_TIMEOUT_POST_RESULT"}
    assert attempt.record.terminal_outcome is None and not attempt.terminal_artifacts and attempt.acceptance is None
    verifier = attempt.calls[-1]
    assert published == post_check_cancelled == [verifier.request.call_id]
    assert verifier.request.context.role == "verification"
    assert verifier.result is not None and verifier.result.status == "completed"
    assert attempt.record.usage.llm_calls.value == len(attempt.calls) == len(adapters["B4"].received)
    history = await journal(configs["B4"]).inspect(attempt.record.role_execution_id)
    assert history.routing is not None and history.routing.action == "a5"
    _check_b4_diagnostic_attempt(configs["B4"], attempt, case.scenario)
    await inspect(configs["B4"], attempt)

async def test_cancelled_owned_verifier_times_out_and_next_b2_cell_runs(
    store: PostgresStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_id = "fire-corridor-smoke-01.clean"
    next_case_id = "fire-panel-smoke-01.clean"
    case_ids = frozenset({case_id, next_case_id})
    cases = tuple(item for item in load_dev30_catalog(ROOT) if item.case_id in case_ids)
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: cases)
    first_deadline: asyncio.Timeout | None = None

    def timeout_after_actual_dispatch(delay: float) -> asyncio.Timeout:
        nonlocal first_deadline
        if first_deadline is not None:
            return asyncio.timeout(delay)
        first_deadline = asyncio.timeout(None)
        return first_deadline

    # Trigger the supervisor only once the original fake adapter was invoked.
    # Neither WSL performance nor pre-provider proof timing drives this test.
    monkeypatch.setattr(observed_acceptance, "asyncio", SimpleNamespace(
        timeout=timeout_after_actual_dispatch, shield=asyncio.shield,
        ensure_future=asyncio.ensure_future, CancelledError=asyncio.CancelledError,
    ))
    cancelled_ids: list[str] = []

    class SlowVerifier(ScriptedObservedAdapter):
        async def generate(self, request: InferenceRequest) -> InferenceResult:
            if request.context.role == "verification":
                assert first_deadline is not None
                first_deadline.reschedule(asyncio.get_running_loop().time())
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled_ids.append(request.call_id)
                    raise
            return await super().generate(request)

    # Use invalid candidates in the on arm only to settle its bookend cells
    # deterministically without running a second source/assessor fixture.
    on_adapter = FakeInferenceAdapter((FakeReply(completion_text="{}"), FakeReply(completion_text="{}")),
                                      provider="openai", supported_settings=frozenset(SETTING_NAMES))
    on, off = frozen_offline_plans()
    *_, first = installed(store, tmp_path / "on", plan=on, namespace="observed-pg-bookend", b2_adapter=on_adapter)
    *_, second = installed(store, tmp_path / "off", plan=off, namespace="observed-pg-timeout", b2_adapter=SlowVerifier())
    reported: list[ObservedNativeAttempt] = []

    async def on_final(_config: object, attempt: ObservedNativeAttempt) -> None:
        reported.append(attempt)

    try:
        attempts = await run_final_only(installations={"on": first, "off": second},
                                        case_ids=case_ids, baseline_ids=frozenset({"B2"}),
                                        max_new_attempts=3, on_final=on_final)
    except FinalOnlyPendingError as error:
        attempt = error.attempts[-1]
        statuses = [capture.result.status if capture.result is not None else None for capture in attempt.calls]
        pytest.fail(f"cancellation did not settle: {attempt.record.failure_details}; "
                    f"calls={statuses}; adapter_cancellations={len(cancelled_ids)}")
    assert tuple(reported) == attempts and len(attempts) == 3
    previous, timeout, subsequent = attempts
    assert previous.record.execution_status == "failed" and previous.record.dt_condition == "on"
    assert timeout.record.scenario_instance_id == case_id and timeout.record.dt_condition == "off"
    assert timeout.record.execution_status == timeout.record.failure_class == "timeout"
    assert timeout.record.failure_details == {"stage": "verification", "code": "VERIFIER_SUPERVISOR_TIMEOUT"}
    assert timeout.record.terminal_outcome is None and timeout.acceptance is None
    assert not timeout.terminal_artifacts
    assert timeout.record.usage.llm_calls.value == len(timeout.calls) == 3
    assert len(cancelled_ids) == 1 and timeout.calls[-1].request.call_id == cancelled_ids[0]
    assert timeout.calls[-1].result is not None and timeout.calls[-1].result.status == "cancelled"
    assert subsequent.record.scenario_instance_id == next_case_id and subsequent.record.dt_condition == "on"
    assert subsequent.record.execution_status == "failed" and subsequent.record.failure_class == "invalid_output"
    assert len(on_adapter.received) == 2 and subsequent.calls[0].result is not None
