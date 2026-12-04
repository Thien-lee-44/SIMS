"""Effective B3/B4 resources and the fixed role runner with scripted inputs."""

import dataclasses
import json
from hashlib import sha256
from itertools import count
from typing import Any  # Adversarial nested JSON contract tests.

import pytest
import rfc8785
from output_test_data import make_test_output
from pydantic import Field, ValidationError
from test_batch_runs_with_sources import configuration
from test_fixed_workflow import script, workflow
from test_paired_batch_plans import make_plan_with_replay_start, selected_source
from test_raw_evidence_runs import CATALOG, ORIGIN

from incident_platform.agents.checked_role_workflow import (
    build_checked_role_workflow,
    verification_role_identity,
)
from incident_platform.agents.role_settings import RoleResources, read_role_resources
from incident_platform.agents.router import (
    PICK_NEXT_STEP_FROM_STATE,
    STATE_FACT_RULES,
    AdaptivePolicy,
)
from incident_platform.agents.workflow import (
    ROLE_STEP_ERROR,
    WORKFLOW_CANCELLED,
    WORKFLOW_COMPLETED,
    WORKFLOW_FAILED,
)
from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.inputs.input_hashes import ExperimentIdentityError
from incident_platform.experiments.inputs.paired_hashes import build_raw_or_state_config
from incident_platform.experiments.inputs.role_hashes import (
    build_five_role_config,
    check_five_role_hashes,
    compare_role_configs,
    hash_five_role_config,
    hash_role_comparison_settings,
)
from incident_platform.experiments.inputs.role_settings import (
    FiveRoleRunSettings,
    dump_five_role_settings,
    load_five_role_settings_json,
    parse_five_role_settings,
)
from incident_platform.experiments.runs.prepare_evidence_batch import build_evidence_run_settings
from incident_platform.experiments.storage.paired_records import parse_raw_and_state_settings
from incident_platform.experiments.storage.run_records import FactorReference
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.model import CALL_CANCELLED
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import AcceptancePolicyBundle, acceptance_policy_hash
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tracing.errors import TraceValidationError
from incident_platform.tracing.loader import (
    dump_five_role_trace,
    load_five_role_trace_json,
    parse_basic_run_trace,
    parse_raw_and_state_trace,
)
from incident_platform.tracing.model import TRACE_ACTION_ERROR, FiveRoleTrace, ValidationOperation
from incident_platform.tracing.session import TraceSession


def setup(*, timeout_ms: int = 5000) -> tuple[Any, ...]:
    value = make_test_output()
    flow, adapter, recorder, trace = workflow(value)
    plan = make_plan_with_replay_start()
    common = plan.common_factors.model_dump(mode="json", exclude_unset=True)
    common["model"] = flow.executor.inference.model.model_dump(mode="json")
    common["sop"] = FactorReference.unresolved("The test data has no saved source reference.").model_dump(mode="json")
    common["digital_twin"] = FactorReference.unresolved("The test data has no saved source reference.").model_dump(mode="json")
    common["inference"]["settings"] = flow.executor.inference.settings.model_dump(mode="json")
    common["inference"]["limits"] = flow.executor.port.limits.model_dump(mode="json")
    common["inference"]["timeout_ms"] = flow.executor.inference.timeout_ms
    plan = make_plan_with_replay_start(common_factors=common)
    old = build_evidence_run_settings(plan, CATALOG)[0]
    source = selected_source(old)
    base = build_raw_or_state_config(old, source, configuration().configuration_specific)
    resources = read_role_resources(flow.executor.tools, flow.executor.state_session, trace.read_trace().limits)
    acceptance = AcceptancePolicyBundle(
        schema_id="state_output_policy",
        policy=value.context.policy, assessor={
            "kind": "verification_role", "implementation_id": "fixed-role-verification",
            "implementation_version": resources.roles[-1].version,
            "settings": {
                "role": resources.roles[-1].model_dump(mode="json"),
                "model": base.common_factors.model.model_dump(mode="json"),
                "settings": base.common_factors.inference.settings.model_dump(mode="json"),
                "timeout_ms": base.common_factors.inference.timeout_ms,
            },
        }, assessor_timeout_ms=timeout_ms,
        handoff_decision_requested=value.context.handoff_decision_requested,
    )
    config = build_five_role_config(
        base, source, resources=resources, orchestration=flow.policy, acceptance=acceptance,
    )
    return value, flow, adapter, recorder, trace, base, source, resources, acceptance, config


def trace_for(old: TraceSession, config: FiveRoleRunSettings) -> TraceSession:
    doc = old.read_trace().model_dump(mode="json")
    doc.update(schema_id="role_run_trace", config={
        "config_id": config.config_id, "config_hash": config.config_hash.model_dump(mode="json"),
    })
    ids, ticks = count(), count()
    return TraceSession(
        FiveRoleTrace.model_validate(doc), new_id=lambda: f"new-{next(ids)}",
        clock=lambda: ORIGIN, monotonic=lambda: float(next(ticks)),
    )


def build(parts: tuple[Any, ...], **changes: Any) -> Any:
    _, flow, _, recorder, old_trace, _, source, _, _, config = parts
    args = {
        "config": config, "scenario": source, "replay_origin": ORIGIN,
        "state_session": flow.executor.state_session, "port": flow.executor.port,
        "trace": trace_for(old_trace, config), "tools": flow.executor.tools,
        "output_context": flow.executor.output_context, "new_call_id": flow.executor.new_call_id, "recorder": recorder,
    }
    args.update(changes)
    return build_checked_role_workflow(**args)


def rehash(doc: dict[str, Any]) -> FiveRoleRunSettings:
    acceptance = AcceptancePolicyBundle.model_validate(doc["common_factors"]["acceptance"])
    doc["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance", acceptance_policy_hash(acceptance),
    ).model_dump(mode="json")
    value = parse_five_role_settings(doc)
    doc["config_hash"] = hash_five_role_config(value).model_dump(mode="json")
    doc["comparison_inputs_hash"] = hash_role_comparison_settings(value).model_dump(mode="json")
    return parse_five_role_settings(doc)


def adaptive(parts: tuple[Any, ...]) -> FiveRoleRunSettings:
    *_, base, source, resources, acceptance, config = parts
    specific = config.configuration_specific
    return build_five_role_config(
        base, source, resources=resources, acceptance=acceptance,
        orchestration=AdaptivePolicy(
            **specific.orchestration.model_dump(include={
                "max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response",
            }), policy_id=PICK_NEXT_STEP_FROM_STATE,
            fact_rules=STATE_FACT_RULES,
            unknown_policy="handoff_proposal", max_retrievals=3, max_replans=2,
            max_agent_calls=10, max_steps=10,
        ),
    )


def test_saved_role_settings_round_trip_and_check_hashes() -> None:
    parts = setup()
    config, source = parts[-1], parts[6]
    raw = json.dumps(dump_five_role_settings(config))
    assert load_five_role_settings_json(raw) == config
    assert check_five_role_hashes(config, source, replay_origin=ORIGIN) == config
    assert config.common_factors.acceptance.assessor == verification_role_identity(config)
    assert config.comparison_inputs_hash.hash_fields == "five-role-comparison-settings"
    assert config.config_hash.hash_fields == "five-role-run-settings"
    with pytest.raises(ArtifactRejectedError):
        parse_raw_and_state_settings(json.loads(raw))
    with pytest.raises(ArtifactRejectedError):
        parse_five_role_settings(configuration().model_dump(mode="json", exclude_unset=True))
    with pytest.raises(ArtifactRejectedError):
        load_five_role_settings_json('{"schema_id":"role_run_settings","schema_id":"x"}')
    with pytest.raises(ExperimentIdentityError):
        build_five_role_config(
            configuration(B1), source, resources=parts[7],
            orchestration=parts[1].policy, acceptance=parts[8],
        )


@pytest.mark.parametrize("field", ["instructions", "state_fields", "allowed_operations", "allowed_tools"])
def test_same_role_version_does_not_hide_effective_drift(field: str) -> None:
    parts = setup()
    b3, b4 = parts[-1], adaptive(parts)
    doc = dump_five_role_settings(b4)
    role = doc["configuration_specific"]["resources"]["roles"][0]
    if field == "instructions":
        role[field] += " Additional instruction."
    elif field == "allowed_tools":
        role[field] = [{"name": "sop.read", "source_kind": None}]
    else:
        role[field] = role[field][:-1]
    changed = rehash(doc)
    assert changed.comparison_inputs_hash == b3.comparison_inputs_hash
    assert changed.config_hash != b4.config_hash
    assert compare_role_configs(b3, changed, parts[6]).status == "not_comparable"


@pytest.mark.parametrize("field", ["max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"])
def test_both_role_strategies_use_the_same_limits(field: str) -> None:
    parts = setup()
    doc = dump_five_role_settings(adaptive(parts))
    doc["configuration_specific"]["orchestration"][field] += 1
    result = compare_role_configs(parts[-1], rehash(doc), parts[6])
    assert result.differences == ("orchestration." + field,)


def test_parity_reports_unknown_and_checks_pairing_and_full_policy_values() -> None:
    parts = setup()
    b3, b4, source = parts[-1], adaptive(parts), parts[6]
    result = compare_role_configs(b3, b4, source)
    assert result.status in ("unverified", "declared_match")
    doc = dump_five_role_settings(b4)
    doc["common_factors"]["acceptance"]["policy"]["max_agent_calls"] += 1
    changed = rehash(doc)
    assert changed.comparison_inputs_hash != b3.comparison_inputs_hash
    assert "common_factors" in compare_role_configs(b3, changed, source).differences
    doc = dump_five_role_settings(b4)
    doc["batch_id"] = "another-batch"
    assert compare_role_configs(b3, rehash(doc), source).differences == ("batch_id",)
    with pytest.raises(ExperimentIdentityError):
        compare_role_configs(b3, b3, source)
    for current in (b3, b4):
        doc = dump_five_role_settings(current)
        doc["common_factors"]["sop"] = FactorReference.unresolved("not selected").model_dump(mode="json")
        if current == b3:
            b3 = rehash(doc)
        else:
            b4 = rehash(doc)
    assert compare_role_configs(b3, b4, source).status == "unverified"


@pytest.mark.parametrize("field", ["config_hash", "comparison_inputs_hash"])
def test_source_recomputation_rejects_forged_digest(field: str) -> None:
    parts = setup()
    doc = dump_five_role_settings(parts[-1])
    doc[field]["value"] = "0" * 64
    with pytest.raises(ExperimentIdentityError):
        check_five_role_hashes(parse_five_role_settings(doc), parts[6], replay_origin=ORIGIN)


@pytest.mark.parametrize("field", ["scenario_id", "event_sequence_identity"])
def test_source_linkage_is_recomputed(field: str) -> None:
    parts = setup()
    doc = dump_five_role_settings(parts[-1])
    if field == "scenario_id":
        doc["scenario"][field] = "wrong-scenario"
    else:
        doc["scenario"][field]["value"] = "0" * 64
    with pytest.raises(ExperimentIdentityError):
        check_five_role_hashes(rehash(doc), parts[6], replay_origin=ORIGIN)


@pytest.mark.parametrize("case", ["flag", "seed", "seed_policy", "output", "validator", "not_object"])
def test_config_rejects_inconsistent_semantics(case: str) -> None:
    doc = dump_five_role_settings(setup()[-1])
    if case == "flag":
        doc["configuration"] = B1
    elif case == "seed":
        doc["common_factors"]["inference"]["settings"]["seed"] = 1
    elif case == "seed_policy":
        doc["common_factors"]["inference"]["seed_policy"] = "different"
    elif case == "output":
        doc["common_factors"]["output"] = OutputKind.REPORT
    elif case == "validator":
        doc["common_factors"]["validator"]["version"] = "different"
    else:
        doc = []
    with pytest.raises(ArtifactRejectedError):
        parse_five_role_settings(doc)


def test_unsafe_model_subclass_cannot_hide_extra_fields() -> None:
    config = setup()[-1]

    class Hidden(FiveRoleRunSettings):
        extra: str = Field(default="hidden", exclude=True)

    contaminated = Hidden.model_validate(dump_five_role_settings(config))
    with pytest.raises(ArtifactRejectedError):
        dump_five_role_settings(contaminated)


async def test_installed_settings_run_all_five_roles() -> None:
    parts = setup()
    configured = build(parts)
    result = await configured.run()
    assert result.status == WORKFLOW_COMPLETED
    assert result.acceptance is not None and result.acceptance.is_accepted
    assert len(parts[2].received) == 5
    assert parts[3].results == [result]
    assert result.action_trace.schema_id == "role_run_trace"
    assert "schema_version" not in result.action_trace.model_dump()
    assert result.action_trace.config.config_hash == parts[-1].config_hash
    validation = next(
        event.details.operation for event in result.action_trace.events
        if isinstance(event.details.operation, ValidationOperation)
    )
    checked_policy = rfc8785.dumps(parts[8].policy.model_dump(mode="json"))
    assert validation.validator_settings_hash == f"sha256-{sha256(checked_policy).hexdigest()}"
    raw = json.dumps(dump_five_role_trace(result.action_trace))
    assert load_five_role_trace_json(raw) == result.action_trace
    for reader in (parse_basic_run_trace, parse_raw_and_state_trace):
        with pytest.raises(TraceValidationError):
            reader(json.loads(raw))
    with pytest.raises(TraceValidationError):
        load_five_role_trace_json('{"x":1,"x":2}')


@pytest.mark.parametrize("kind", ["policy", "question", "counts", "tools", "port", "assessor", "trace", "b4"])
def test_constructor_rejects_drift_before_dispatch(kind: str) -> None:
    parts = setup()
    _, flow, adapter, _, old_trace, _, _, _, _, config = parts
    overrides = {}
    if kind in ("policy", "question", "counts"):
        def changed(state: Any, counts: Any) -> Any:
            original = flow.executor.output_context(state, counts)
            if kind == "policy":
                return original.model_copy(update={"policy": original.policy.model_copy(update={"max_agent_calls": 11})})
            if kind == "question":
                return original.model_copy(update={"handoff_decision_requested": "Different decision"})
            return original.model_copy(update={"counts": counts.model_copy(update={"agent_call_count": 1})})
        overrides["output_context"] = changed
    elif kind == "tools":
        overrides["tools"] = dataclasses.replace(flow.executor.tools, timeout_ms=4999)
    elif kind == "port":
        flow.executor.port._limits = flow.executor.port.limits.model_copy(update={"max_input_chars": 1})
    elif kind == "assessor":
        doc = dump_five_role_settings(config)
        doc["common_factors"]["acceptance"]["assessor"]["settings"]["timeout_ms"] = 100
        overrides["config"] = changed_config = rehash(doc)
        overrides["trace"] = trace_for(old_trace, changed_config)
    elif kind == "trace":
        overrides["trace"] = old_trace
    else:
        overrides["config"] = adaptive(parts)
    with pytest.raises((ExperimentIdentityError, ValueError)):
        build(parts, **overrides)
    assert adapter.received == []


async def test_context_mutation_after_constructor_fails_before_provider() -> None:
    parts = setup()
    flow = parts[1]
    calls = 0

    def changing(state: Any, counts: Any) -> Any:
        nonlocal calls
        calls += 1
        context = flow.executor.output_context(state, counts)
        return context if calls == 1 else context.model_copy(update={
            "policy": context.policy.model_copy(update={"max_agent_calls": 11}),
        })

    configured = build(parts, output_context=changing)
    result = await configured.run()
    assert result.status == WORKFLOW_FAILED
    assert not parts[2].received


@pytest.mark.parametrize("after_first_role", [False, True])
async def test_runtime_inference_limit_drift_stops_before_next_dispatch(
    after_first_role: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parts = setup()
    flow, adapter = parts[1], parts[2]
    configured = build(parts)

    def drift() -> None:
        flow.executor.port._limits = flow.executor.port.limits.model_copy(update={
            "max_input_chars": flow.executor.port.limits.max_input_chars + 1,
        })

    if after_first_role:
        generate = adapter.generate

        async def changed(request: Any) -> Any:
            response = await generate(request)
            drift()
            return response

        monkeypatch.setattr(adapter, "generate", changed)
    else:
        drift()
    result = await configured.run()
    assert result.status == WORKFLOW_FAILED
    assert result.acceptance is None
    assert len(adapter.received) == int(after_first_role)
    assert parts[3].results == [result]


async def test_assessor_timeout_is_cancelled_and_saved_as_failure() -> None:
    parts = setup(timeout_ms=1)
    replies = script(parts[0])
    from collections import deque

    parts[2]._replies = deque([*replies[:-1], FakeReply(hang=True)])
    result = await build(parts).run()
    assert result.status == WORKFLOW_FAILED
    assert result.acceptance is not None and not result.acceptance.is_accepted
    assert len(parts[2].received) == 5
    assert parts[3].results == [result]


@pytest.mark.parametrize("kind", ["order", "tool_order", "timeout", "missing_tool"])
def test_resource_shape_and_installed_definitions_are_exact(kind: str) -> None:
    parts = setup()
    resources = parts[7]
    doc = resources.model_dump(mode="json")
    if kind == "order":
        doc["roles"].reverse()
    elif kind == "tool_order":
        doc["tools"].reverse()
    elif kind == "timeout":
        doc["tool_timeout_ms"] += 1
    else:
        flow = parts[1]
        with pytest.raises(ValueError, match="missing"):
            read_role_resources(dataclasses.replace(flow.executor.tools, registry=ToolRegistry(())), flow.executor.state_session, resources.trace_limits)
        return
    with pytest.raises(ValidationError):
        RoleResources.model_validate(doc)


def test_declared_match_is_not_a_runtime_comparability_claim() -> None:
    parts = setup()
    configs = []
    for value in (parts[-1], adaptive(parts)):
        doc = dump_five_role_settings(value)
        for field in ("sop", "digital_twin", "evaluation"):
            doc["common_factors"][field] = FactorReference.resolved(field, "test_settings").model_dump(mode="json")
        configs.append(rehash(doc))
    result = compare_role_configs(*configs, parts[6])
    assert result.status == "declared_match"
    assert result.differences == ()


def test_json_boolean_number_descriptor_drift_is_not_conflated() -> None:
    parts = setup()
    docs = [dump_five_role_settings(parts[-1]), dump_five_role_settings(adaptive(parts))]
    for doc, flag in zip(docs, (True, 1), strict=True):
        doc["common_factors"]["acceptance"]["assessor"]["settings"]["flag"] = flag
    assert compare_role_configs(rehash(docs[0]), rehash(docs[1]), parts[6]).status == "not_comparable"
    doc = dump_five_role_settings(parts[-1])
    doc["common_factors"]["inference"]["settings"]["temperature"] = 1.0
    doc["common_factors"]["acceptance"]["assessor"]["settings"]["settings"]["temperature"] = True
    config = rehash(doc)
    with pytest.raises(ExperimentIdentityError):
        build(parts, config=config, trace=trace_for(parts[4], config))
    assert parts[2].received == []


@pytest.mark.parametrize("baseline", [B1, B2])
def test_saved_settings_keep_raw_and_state_inputs_separate(baseline: str) -> None:
    parts = setup()
    doc = dump_five_role_settings(parts[-1])
    old = configuration(baseline)
    doc.update(configuration=baseline, configuration_specific=old.configuration_specific.model_dump(mode="json"))
    config = rehash(doc)
    assert config.configuration == baseline
    assert config.configuration_specific == old.configuration_specific
    with pytest.raises(ExperimentIdentityError):
        verification_role_identity(config)


@pytest.mark.parametrize("timeout", [0, -1, True])
def test_role_executor_rejects_invalid_explicit_assessor_timeout(timeout: object) -> None:
    parts = setup()
    flow = parts[1]
    from incident_platform.agents.workflow import RoleExecutor

    with pytest.raises(ValueError, match="timeout"):
        RoleExecutor(
            flow.executor.state_session, inference=flow.executor.inference, policy=flow.policy,
            port=flow.executor.port, trace=flow.executor.trace, tools=flow.executor.tools, output_context=flow.executor.output_context,
            new_call_id=flow.executor.new_call_id, assessor_timeout_ms=timeout,
        )


async def test_external_verifier_cancellation_is_saved_and_raised() -> None:
    import asyncio
    from collections import deque

    parts = setup()
    replies = script(parts[0])
    parts[2]._replies = deque([*replies[:-1], FakeReply(hang=True)])
    configured = build(parts)
    task = asyncio.create_task(configured.run())
    await parts[2].call_started(4).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert configured.result.status == CALL_CANCELLED
    assert parts[3].results == [configured.result]


@pytest.mark.parametrize("kind", ["instructions", "source_policy", "tool_contract", "provider"])
def test_actual_installed_resource_drift_blocks_before_dispatch(kind: str) -> None:
    parts = setup()
    overrides = {}
    flow = parts[1]
    if kind == "instructions":
        doc = dump_five_role_settings(parts[-1])
        doc["configuration_specific"]["resources"]["roles"][0]["instructions"] += " Changed."
        config = rehash(doc)
        overrides.update(config=config, trace=trace_for(parts[4], config))
    elif kind == "source_policy":
        flow.executor.state_session.source_factory.policy = flow.executor.state_session.source_factory.policy.model_copy(
            update={"max_evaluations": 20},
        )
    elif kind == "tool_contract":
        registry = flow.executor.tools.registry
        key = ("sop.read", None)
        definition = registry._definitions[key]
        registry._definitions[key] = dataclasses.replace(
            definition, input_contract=definition.input_contract.model_copy(update={"schema_id": "different_source_request"}),
        )
    else:
        parts[2]._provider = "another-provider"
    with pytest.raises(ExperimentIdentityError):
        build(parts, **overrides)
    assert parts[2].received == []


def test_source_context_cannot_contradict_not_applicable_factor() -> None:
    parts = setup()
    doc = dump_five_role_settings(parts[-1])
    doc["common_factors"]["sop"] = FactorReference.not_applicable("no source use").model_dump(mode="json")
    config = rehash(doc)
    with pytest.raises(ExperimentIdentityError, match="ROLE_SETTINGS_MISMATCH"):
        build(parts, config=config, trace=trace_for(parts[4], config))
    assert not parts[2].received


def test_role_tool_registry_must_match_the_installed_tool_settings() -> None:
    doc = dump_five_role_settings(setup()[-1])
    doc["common_factors"]["tool_registry"] = FactorReference.not_applicable("no tools").model_dump(mode="json")
    with pytest.raises(ArtifactRejectedError):
        parse_five_role_settings(doc)


@pytest.mark.parametrize("mutation", ["permission", "awaited_tool", "verification", "tool_continuation"])
async def test_last_dispatch_guard_rejects_drift_after_preparation(
    mutation: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import deque

    from incident_platform.inference.model import ToolRequest
    from incident_platform.sop.evaluation import load_sop_evaluation_json
    from incident_platform.state.transition import StateTransitionError
    from incident_platform.tracing.model import FinishedEvent, LlmOperation

    parts = setup()
    value, flow, adapter = parts[:3]

    def drift() -> None:
        flow.executor.port._limits = flow.executor.port.limits.model_copy(update={
            "max_input_chars": flow.executor.port.limits.max_input_chars + 1,
        })

    if mutation == "permission":
        original = flow.executor.tools.permissions

        class DriftPermissions:
            def authorize(self, *args: Any) -> Any:
                drift()
                return original.authorize(*args)

        flow.executor.tools = dataclasses.replace(flow.executor.tools, permissions=DriftPermissions())
    if mutation == "tool_continuation":
        replies = script(value)
        evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
        replies.insert(2, FakeReply(tool_requests=(ToolRequest(
            name="sop.read",
            arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
        ),)))
        adapter._replies = deque(replies)
    expected_calls = 4 if mutation == "verification" else 3 if mutation == "tool_continuation" else 2
    new_id = flow.executor.new_call_id

    def changed_id() -> str:
        if mutation in ("verification", "tool_continuation") and len(adapter.received) == expected_calls:
            drift()
        return new_id()

    configured = build(parts, new_call_id=changed_id)
    if mutation == "awaited_tool":
        execute = configured.executor._execute_tool

        async def changed_tool(*args: Any, **kwargs: Any) -> Any:
            result = await execute(*args, **kwargs)
            drift()
            return result

        monkeypatch.setattr(configured.executor, "_execute_tool", changed_tool)
    result = await configured.run()
    assert result.status == WORKFLOW_FAILED
    assert len(adapter.received) == expected_calls
    assert result.acceptance is None or not result.acceptance.is_accepted
    assert parts[3].results == [result]
    finished_calls = [event for event in result.action_trace.events
                      if isinstance(event, FinishedEvent)
                      and isinstance(event.details.operation, LlmOperation)]
    assert len(finished_calls) == expected_calls + 1
    assert finished_calls[-1].details.status == TRACE_ACTION_ERROR
    # A consumed session cannot restart and evade the guard or append another attempt.
    with pytest.raises(StateTransitionError):
        await configured.run()
    assert len(adapter.received) == expected_calls and parts[3].results == [result]


@pytest.mark.parametrize("field", [
    "state_session", "inference", "execution_policy", "port", "trace", "tools", "output_context",
    "new_call_id", "before_inference", "before_publication",
    "assessor_timeout_ms", "max_agent_calls",
])
async def test_workflow_rejects_missing_or_swapped_dependencies(field: str) -> None:
    parts = setup()
    configured = build(parts)
    original = getattr(configured.executor, field)
    replacement = (
        configured.executor.inference.model_copy(update={"timeout_ms": 5001})
        if field == "inference" else object()
    )
    with pytest.raises(AttributeError, match="checked role settings"):
        setattr(configured.executor, field, replacement)
    with pytest.raises(AttributeError, match="checked role settings"):
        delattr(configured.executor, field)
    assert getattr(configured.executor, field) is original
    result = await configured.run()
    assert result.status == WORKFLOW_COMPLETED and result.acceptance.is_accepted
    assert len(parts[2].received) == 5
    assert all(request.timeout_ms == 5000 for request in parts[2].received)
    assert configured.result is result and parts[3].results == [result]


@pytest.mark.parametrize("reader_location", ["session", "factory"])
@pytest.mark.parametrize("field", ["source_reader", "evaluation_reader", "context_service"])
async def test_changing_a_source_reader_after_setup_stops_the_run(reader_location: str, field: str) -> None:
    parts = setup()
    configured = build(parts)
    session = configured.executor.state_session
    target = session if reader_location == "session" else session.source_factory
    setattr(target, field, object())
    result = await configured.run()
    assert result.status == WORKFLOW_FAILED and not parts[2].received
    assert parts[3].results == [result]


async def test_source_factory_substitution_is_rejected() -> None:
    parts = setup()
    configured = build(parts)
    configured.executor.state_session.source_factory = setup()[1].executor.state_session.source_factory
    result = await configured.run()
    assert result.status == WORKFLOW_FAILED and not parts[2].received


def test_default_runner_can_receive_updated_limits() -> None:
    flow = setup()[1]
    replacement = flow.executor.inference.model_copy(update={"timeout_ms": 5001})
    flow.executor.inference = replacement
    flow.executor.assessor_timeout_ms = 123
    assert flow.executor.inference is replacement and flow.executor.assessor_timeout_ms == 123


async def test_nested_source_policy_change_is_rejected_before_dispatch() -> None:
    parts = setup()
    configured = build(parts)
    factory = configured.executor.state_session.source_factory
    factory.policy = factory.policy.model_copy(update={
        "max_evaluations": factory.policy.max_evaluations + 1,
    })
    result = await configured.run()
    assert result.status == WORKFLOW_FAILED and not parts[2].received
    assert parts[3].results == [result]


@pytest.mark.parametrize("field", ["model", "settings", "timeout_ms"])
def test_installed_model_settings_cannot_be_changed(field: str) -> None:
    configured = build(setup())
    with pytest.raises(ValidationError):
        setattr(configured.executor.inference, field, object())
    with pytest.raises(ValidationError):
        configured.executor.inference.settings.seed = 1
    with pytest.raises(ValidationError):
        configured.executor.inference.model.provider = "different"


@pytest.mark.parametrize("change", ["source_policy", "source_reader", "inference_limits"])
async def test_final_await_drift_never_publishes_accepted_result(change: str) -> None:
    import asyncio

    from incident_platform.tracing.model import DecisionResult, FinishedEvent

    parts = setup()
    configured = build(parts)

    async def drift() -> None:
        await parts[2].call_started(4).wait()
        factory = configured.executor.state_session.source_factory
        if change == "source_policy":
            factory.policy = factory.policy.model_copy(update={
                "max_evaluations": factory.policy.max_evaluations + 1,
            })
        elif change == "source_reader":
            factory.evaluation_reader = object()
        else:
            configured.executor.port._limits = configured.executor.port.limits.model_copy(update={
                "max_input_chars": configured.executor.port.limits.max_input_chars + 1,
            })

    task = asyncio.create_task(drift())
    result = await configured.run()
    await task
    assert result.status == WORKFLOW_FAILED and len(parts[2].received) == 5
    assert result.acceptance is None or not result.acceptance.is_accepted
    assert result.stages[-1].status == ROLE_STEP_ERROR
    assert len(result.stages[-1].inference_results) == 1  # actual usage is saved
    assert parts[3].results == [result] and configured.result is result
    assert not any(isinstance(e, FinishedEvent) and isinstance(e.details.result, DecisionResult)
                   and e.details.result.disposition == "accepted"
                   for e in result.action_trace.events)


@pytest.mark.parametrize("cancel", [False, True])
async def test_finish_clock_callback_drift_cannot_publish_accepted_trace(cancel: bool) -> None:
    import asyncio

    from incident_platform.tracing.model import DecisionResult, FinishedEvent

    async def execute(drift_at: int | None) -> tuple[Any, int]:
        parts = setup()
        ticks, ids = count(), count()
        calls = 0

        def clock() -> Any:
            nonlocal calls
            calls += 1
            if calls == drift_at:
                if cancel:
                    raise asyncio.CancelledError("final publication cancelled")
                factory = parts[1].executor.state_session.source_factory
                factory.policy = factory.policy.model_copy(update={
                    "max_evaluations": factory.policy.max_evaluations + 1,
                })
            return ORIGIN

        trace = TraceSession(
            trace_for(parts[4], parts[-1]).read_trace(),
            new_id=lambda: f"final-test-{next(ids)}", clock=clock,
            monotonic=lambda: float(next(ticks)),
        )
        configured = build(parts, trace=trace)
        if cancel and drift_at is not None:
            with pytest.raises(asyncio.CancelledError, match="final publication cancelled"):
                await configured.run()
            result = configured.result
        else:
            result = await configured.run()
        assert parts[3].results == [result]
        return result, calls

    baseline, calls = await execute(None)
    assert baseline.status == WORKFLOW_COMPLETED and baseline.acceptance.is_accepted
    assert isinstance(baseline.action_trace.events[-1].details.result, DecisionResult)
    result, _ = await execute(calls)  # The final finish's injected clock callback.
    assert result.status == (WORKFLOW_CANCELLED if cancel else WORKFLOW_FAILED) and result.acceptance is None
    assert not any(isinstance(e, FinishedEvent) and isinstance(e.details.result, DecisionResult)
                   and e.details.result.disposition == "accepted"
                   for e in result.action_trace.events)
