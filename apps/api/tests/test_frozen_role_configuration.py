"""Effective B3/B4 resources and an actual frozen B3 callable, using scripted inputs."""

import dataclasses
import json
from itertools import count
from typing import Any  # Adversarial nested JSON contract tests.

import pytest
from full_output_fixtures import fixture
from pydantic import Field, ValidationError
from test_b1_pilot_runner import CATALOG, ORIGIN
from test_fixed_workflow import script, workflow
from test_paired_batch_planning import make_v2_plan, selected_source
from test_source_bound_batch_runner import configuration

from incident_platform.agents.router import AdaptivePolicy
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.fixed_role_config import (
    ExperimentConfigV4,
    dump_experiment_config_v4,
    load_experiment_config_v4_json,
    parse_experiment_config_v4,
)
from incident_platform.experiments.fixed_role_identities import (
    _config_hash,
    _shared_hash,
    compare_role_configs,
    configure_roles_v4,
    verify_identities_v4,
)
from incident_platform.experiments.fixed_role_workflow import (
    build_frozen_fixed_workflow,
    verification_role_identity,
)
from incident_platform.experiments.identities import ExperimentIdentityError
from incident_platform.experiments.paired_identities import configure_input_v3
from incident_platform.experiments.paired_records import parse_experiment_config_v3
from incident_platform.experiments.pilot_batch import plan_configs_v2
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.role_configuration import RoleResources, freeze_role_resources
from incident_platform.inference.fake import FakeReply
from incident_platform.output.policy import AcceptancePolicyBundle, acceptance_policy_version
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tracing.errors import TraceValidationError
from incident_platform.tracing.loader import (
    dump_trace_record_v4,
    load_trace_record_v4_json,
    parse_trace_record_v2,
    parse_trace_record_v3,
)
from incident_platform.tracing.model import TraceRecordV4
from incident_platform.tracing.session import TraceSession


def setup(*, timeout_ms: int = 5000) -> tuple[Any, ...]:
    value = fixture()
    flow, adapter, recorder, trace = workflow(value)
    plan = make_v2_plan()
    common = plan.common_factors.model_dump(mode="json", exclude_unset=True)
    common["model"] = flow.inference.model.model_dump(mode="json")
    common["sop"] = FactorReference.unresolved("synthetic corpus not frozen").model_dump(mode="json")
    common["digital_twin"] = FactorReference.unresolved("synthetic corpus not frozen").model_dump(mode="json")
    common["inference"]["settings"] = flow.inference.settings.model_dump(mode="json")
    common["inference"]["limits"] = flow.port.limits.model_dump(mode="json")
    common["inference"]["timeout_ms"] = flow.inference.timeout_ms
    plan = make_v2_plan(common_factors=common)
    old = plan_configs_v2(plan, CATALOG)[0]
    source = selected_source(old)
    base = configure_input_v3(old, source, configuration().configuration_specific)
    resources = freeze_role_resources(flow.tools, flow.state_session, trace.snapshot().limits)
    acceptance = AcceptancePolicyBundle(
        schema_id="acceptance_policy_bundle", schema_version="1.0.0",
        validator_version="full-output-validator-r1", output_schema_version="2.0.0",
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
    config = configure_roles_v4(
        base, source, resources=resources, orchestration=flow.policy, acceptance=acceptance,
    )
    return value, flow, adapter, recorder, trace, base, source, resources, acceptance, config


def trace_for(old: TraceSession, config: ExperimentConfigV4) -> TraceSession:
    doc = old.snapshot().model_dump(mode="json")
    doc.update(schema_version="4.0.0", config={
        "schema_id": "experiment_config", "schema_version": "4.0.0",
        "config_id": config.config_id, "config_hash": config.config_hash.model_dump(mode="json"),
    })
    ids, ticks = count(), count()
    return TraceSession(
        TraceRecordV4.model_validate(doc), new_id=lambda: f"new-{next(ids)}",
        clock=lambda: ORIGIN, monotonic=lambda: float(next(ticks)),
    )


def build(parts: tuple[Any, ...], **changes: Any) -> Any:
    _, flow, _, recorder, old_trace, _, source, _, _, config = parts
    args = {
        "config": config, "scenario": source, "replay_origin": ORIGIN,
        "state_session": flow.state_session, "port": flow.port,
        "trace": trace_for(old_trace, config), "tools": flow.tools,
        "output_context": flow.output_context, "new_call_id": flow.new_call_id, "recorder": recorder,
    }
    args.update(changes)
    return build_frozen_fixed_workflow(**args)


def rehash(doc: dict[str, Any]) -> ExperimentConfigV4:
    acceptance = AcceptancePolicyBundle.model_validate(doc["common_factors"]["acceptance"])
    doc["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance", acceptance_policy_version(acceptance),
    ).model_dump(mode="json")
    value = parse_experiment_config_v4(doc)
    doc["config_hash"] = _config_hash(value).model_dump(mode="json")
    doc["shared_factors_fingerprint"] = _shared_hash(value).model_dump(mode="json")
    return parse_experiment_config_v4(doc)


def adaptive(parts: tuple[Any, ...]) -> ExperimentConfigV4:
    *_, base, source, resources, acceptance, config = parts
    specific = config.configuration_specific
    return configure_roles_v4(
        base, source, resources=resources, acceptance=acceptance,
        orchestration=AdaptivePolicy(
            **specific.orchestration.model_dump(include={
                "max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response",
            }), policy_id="b4-experimental-state-router", policy_version="report-3.7-trial-r1",
            derivation_id="state1-inspection", derivation_version="state1-inspection-r1",
            unknown_policy="handoff_proposal", max_retrievals=3, max_replans=2,
            max_agent_calls=10, max_steps=10,
        ),
    )


def test_exact_roundtrip_computed_identity_and_legacy_rejection() -> None:
    parts = setup()
    config, source = parts[-1], parts[6]
    raw = json.dumps(dump_experiment_config_v4(config))
    assert load_experiment_config_v4_json(raw) == config
    assert verify_identities_v4(config, source, replay_origin=ORIGIN) == config
    assert config.common_factors.acceptance.assessor == verification_role_identity(config)
    assert config.shared_factors_fingerprint.projection_id == "shared-factors-r3"
    assert config.config_hash.projection_id == "experiment-config-r4"
    with pytest.raises(EnvelopeError):
        parse_experiment_config_v3(json.loads(raw))
    with pytest.raises(EnvelopeError):
        parse_experiment_config_v4(configuration().model_dump(mode="json", exclude_unset=True))
    with pytest.raises(ArtifactRejectedError):
        load_experiment_config_v4_json('{"schema_id":"experiment_config","schema_id":"x"}')
    with pytest.raises(ExperimentIdentityError):
        configure_roles_v4(
            configuration("B1"), source, resources=parts[7],
            orchestration=parts[1].policy, acceptance=parts[8],
        )


@pytest.mark.parametrize("field", ["instructions", "state_fields", "allowed_operations", "allowed_tools"])
def test_same_role_version_does_not_hide_effective_drift(field: str) -> None:
    parts = setup()
    b3, b4 = parts[-1], adaptive(parts)
    doc = dump_experiment_config_v4(b4)
    role = doc["configuration_specific"]["resources"]["roles"][0]
    if field == "instructions":
        role[field] += " Additional instruction."
    elif field == "allowed_tools":
        role[field] = [{"name": "sop.read", "version": "1.0.0"}]
    else:
        role[field] = role[field][:-1]
    changed = rehash(doc)
    assert changed.shared_factors_fingerprint == b3.shared_factors_fingerprint
    assert changed.config_hash != b4.config_hash
    assert compare_role_configs(b3, changed, parts[6]).status == "not_comparable"


@pytest.mark.parametrize("field", ["max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"])
def test_role_execution_bounds_are_not_an_orchestration_difference(field: str) -> None:
    parts = setup()
    doc = dump_experiment_config_v4(adaptive(parts))
    doc["configuration_specific"]["orchestration"][field] += 1
    result = compare_role_configs(parts[-1], rehash(doc), parts[6])
    assert result.differences == ("orchestration." + field,)


def test_parity_reports_unknown_and_checks_pairing_and_full_policy_values() -> None:
    parts = setup()
    b3, b4, source = parts[-1], adaptive(parts), parts[6]
    result = compare_role_configs(b3, b4, source)
    assert result.status in ("unverified", "declared_match")
    doc = dump_experiment_config_v4(b4)
    doc["common_factors"]["acceptance"]["policy"]["max_agent_calls"] += 1
    changed = rehash(doc)
    assert changed.shared_factors_fingerprint != b3.shared_factors_fingerprint
    assert "common_factors" in compare_role_configs(b3, changed, source).differences
    doc = dump_experiment_config_v4(b4)
    doc["batch_id"] = "another-batch"
    assert compare_role_configs(b3, rehash(doc), source).differences == ("batch_id",)
    with pytest.raises(ExperimentIdentityError):
        compare_role_configs(b3, b3, source)
    for current in (b3, b4):
        doc = dump_experiment_config_v4(current)
        doc["common_factors"]["sop"] = FactorReference.unresolved("not selected").model_dump(mode="json")
        if current == b3:
            b3 = rehash(doc)
        else:
            b4 = rehash(doc)
    assert compare_role_configs(b3, b4, source).status == "unverified"


@pytest.mark.parametrize("field", ["config_hash", "shared_factors_fingerprint"])
def test_source_recomputation_rejects_forged_digest(field: str) -> None:
    parts = setup()
    doc = dump_experiment_config_v4(parts[-1])
    doc[field]["value"] = "0" * 64
    with pytest.raises(ExperimentIdentityError):
        verify_identities_v4(parse_experiment_config_v4(doc), parts[6], replay_origin=ORIGIN)


@pytest.mark.parametrize("field", ["scenario_id", "event_sequence_identity"])
def test_source_linkage_is_recomputed(field: str) -> None:
    parts = setup()
    doc = dump_experiment_config_v4(parts[-1])
    if field == "scenario_id":
        doc["scenario"][field] = "wrong-scenario"
    else:
        doc["scenario"][field]["value"] = "0" * 64
    with pytest.raises(ExperimentIdentityError):
        verify_identities_v4(rehash(doc), parts[6], replay_origin=ORIGIN)


@pytest.mark.parametrize("case", ["flag", "seed", "seed_policy", "output", "validator", "not_object"])
def test_config_rejects_inconsistent_semantics(case: str) -> None:
    doc = dump_experiment_config_v4(setup()[-1])
    if case == "flag":
        doc["configuration"] = "B1"
    elif case == "seed":
        doc["common_factors"]["inference"]["settings"]["seed"] = 1
    elif case == "seed_policy":
        doc["common_factors"]["inference"]["seed_policy"] = "different"
    elif case in ("output", "validator"):
        doc["common_factors"][case]["version"] = "different"
    else:
        doc = []
    with pytest.raises(ArtifactRejectedError):
        parse_experiment_config_v4(doc)


def test_unsafe_model_subclass_cannot_hide_extra_fields() -> None:
    config = setup()[-1]

    class Hidden(ExperimentConfigV4):
        extra: str = Field(default="hidden", exclude=True)

    contaminated = Hidden.model_validate(dump_experiment_config_v4(config))
    with pytest.raises(ArtifactRejectedError):
        dump_experiment_config_v4(contaminated)


async def test_frozen_constructor_runs_existing_five_role_executor() -> None:
    parts = setup()
    configured = build(parts)
    result = await configured.run()
    assert result.status == "completed"
    assert result.acceptance is not None and result.acceptance.is_accepted
    assert len(parts[2].received) == 5
    assert parts[3].results == [result]
    assert result.action_trace.schema_version == "4.0.0"
    assert result.action_trace.config.config_hash == parts[-1].config_hash
    raw = json.dumps(dump_trace_record_v4(result.action_trace))
    assert load_trace_record_v4_json(raw) == result.action_trace
    for reader in (parse_trace_record_v2, parse_trace_record_v3):
        with pytest.raises(TraceValidationError):
            reader(json.loads(raw))
    with pytest.raises(TraceValidationError):
        load_trace_record_v4_json('{"x":1,"x":2}')


@pytest.mark.parametrize("kind", ["policy", "question", "counts", "tools", "port", "assessor", "trace", "b4"])
def test_constructor_rejects_drift_before_dispatch(kind: str) -> None:
    parts = setup()
    _, flow, adapter, _, old_trace, _, _, _, _, config = parts
    overrides = {}
    if kind in ("policy", "question", "counts"):
        def changed(state: Any, counts: Any) -> Any:
            original = flow.output_context(state, counts)
            if kind == "policy":
                return original.model_copy(update={"policy": original.policy.model_copy(update={"max_agent_calls": 11})})
            if kind == "question":
                return original.model_copy(update={"handoff_decision_requested": "Different decision"})
            return original.model_copy(update={"counts": counts.model_copy(update={"agent_call_count": 1})})
        overrides["output_context"] = changed
    elif kind == "tools":
        overrides["tools"] = dataclasses.replace(flow.tools, timeout_ms=4999)
    elif kind == "port":
        flow.port._limits = flow.port.limits.model_copy(update={"max_input_chars": 1})
    elif kind == "assessor":
        doc = dump_experiment_config_v4(config)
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
        context = flow.output_context(state, counts)
        return context if calls == 1 else context.model_copy(update={
            "policy": context.policy.model_copy(update={"max_agent_calls": 11}),
        })

    configured = build(parts, output_context=changing)
    result = await configured.run()
    assert result.status == "failed"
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
        flow.port._limits = flow.port.limits.model_copy(update={
            "max_input_chars": flow.port.limits.max_input_chars + 1,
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
    assert result.status == "failed"
    assert result.acceptance is None
    assert len(adapter.received) == int(after_first_role)
    assert parts[3].results == [result]


async def test_frozen_assessor_timeout_cancels_and_retains_failed_result() -> None:
    parts = setup(timeout_ms=1)
    replies = script(parts[0])
    from collections import deque

    parts[2]._replies = deque([*replies[:-1], FakeReply(hang=True)])
    result = await build(parts).run()
    assert result.status == "failed"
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
            freeze_role_resources(dataclasses.replace(flow.tools, registry=ToolRegistry(())), flow.state_session, resources.trace_limits)
        return
    with pytest.raises(ValidationError):
        RoleResources.model_validate(doc)


def test_declared_match_is_not_a_runtime_comparability_claim() -> None:
    parts = setup()
    configs = []
    for value in (parts[-1], adaptive(parts)):
        doc = dump_experiment_config_v4(value)
        for field in ("sop", "digital_twin", "evaluation"):
            doc["common_factors"][field] = FactorReference.resolved(field, "synthetic-r1").model_dump(mode="json")
        configs.append(rehash(doc))
    result = compare_role_configs(*configs, parts[6])
    assert result.status == "declared_match"
    assert result.differences == ()


def test_json_boolean_number_descriptor_drift_is_not_conflated() -> None:
    parts = setup()
    docs = [dump_experiment_config_v4(parts[-1]), dump_experiment_config_v4(adaptive(parts))]
    for doc, flag in zip(docs, (True, 1), strict=True):
        doc["common_factors"]["acceptance"]["assessor"]["settings"]["flag"] = flag
    assert compare_role_configs(rehash(docs[0]), rehash(docs[1]), parts[6]).status == "not_comparable"
    doc = dump_experiment_config_v4(parts[-1])
    doc["common_factors"]["inference"]["settings"]["temperature"] = 1.0
    doc["common_factors"]["acceptance"]["assessor"]["settings"]["settings"]["temperature"] = True
    config = rehash(doc)
    with pytest.raises(ExperimentIdentityError):
        build(parts, config=config, trace=trace_for(parts[4], config))
    assert parts[2].received == []


@pytest.mark.parametrize("baseline", ["B1", "B2"])
def test_config4_retains_raw_and_state_single_agent_branches_without_conversion(baseline: str) -> None:
    parts = setup()
    doc = dump_experiment_config_v4(parts[-1])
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
    from incident_platform.agents.workflow import FixedWorkflow

    with pytest.raises(ValueError, match="timeout"):
        FixedWorkflow(
            flow.state_session, inference=flow.inference, policy=flow.policy,
            port=flow.port, trace=flow.trace, tools=flow.tools, output_context=flow.output_context,
            new_call_id=flow.new_call_id, recorder=parts[3], assessor_timeout_ms=timeout,
        )


async def test_external_verifier_cancellation_is_preserved_with_frozen_timeout() -> None:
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
    assert configured.result.status == "cancelled"
    assert parts[3].results == [configured.result]


@pytest.mark.parametrize("kind", ["instructions", "source_policy", "tool_contract", "provider"])
def test_actual_installed_resource_drift_blocks_before_dispatch(kind: str) -> None:
    parts = setup()
    overrides = {}
    flow = parts[1]
    if kind == "instructions":
        doc = dump_experiment_config_v4(parts[-1])
        doc["configuration_specific"]["resources"]["roles"][0]["instructions"] += " Changed."
        config = rehash(doc)
        overrides.update(config=config, trace=trace_for(parts[4], config))
    elif kind == "source_policy":
        flow.state_session.source_factory.policy = flow.state_session.source_factory.policy.model_copy(
            update={"max_evaluations": 20},
        )
    elif kind == "tool_contract":
        registry = flow.tools.registry
        key = ("sop.read", "1.0.0")
        definition = registry._definitions[key]
        registry._definitions[key] = dataclasses.replace(
            definition, input_contract=definition.input_contract.model_copy(update={"schema_version": "2.0.0"}),
        )
    else:
        parts[2]._provider = "another-provider"
    with pytest.raises(ExperimentIdentityError):
        build(parts, **overrides)
    assert parts[2].received == []


def test_source_context_cannot_contradict_not_applicable_factor() -> None:
    parts = setup()
    doc = dump_experiment_config_v4(parts[-1])
    doc["common_factors"]["sop"] = FactorReference.not_applicable("no source use").model_dump(mode="json")
    config = rehash(doc)
    with pytest.raises(ExperimentIdentityError, match="FROZEN_ROLE_CONFIG_MISMATCH"):
        build(parts, config=config, trace=trace_for(parts[4], config))
    assert not parts[2].received


def test_role_tool_registry_claim_must_match_effective_snapshot() -> None:
    doc = dump_experiment_config_v4(setup()[-1])
    doc["common_factors"]["tool_registry"] = FactorReference.not_applicable("no tools").model_dump(mode="json")
    with pytest.raises(ArtifactRejectedError):
        parse_experiment_config_v4(doc)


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
        flow.port._limits = flow.port.limits.model_copy(update={
            "max_input_chars": flow.port.limits.max_input_chars + 1,
        })

    if mutation == "permission":
        original = flow.tools.permissions

        class DriftPermissions:
            def authorize(self, *args: Any) -> Any:
                drift()
                return original.authorize(*args)

        flow.tools = dataclasses.replace(flow.tools, permissions=DriftPermissions())
    if mutation == "tool_continuation":
        replies = script(value)
        evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
        replies.insert(2, FakeReply(tool_requests=(ToolRequest(
            name="sop.read", version="1.0.0",
            arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
        ),)))
        adapter._replies = deque(replies)
    expected_calls = 4 if mutation == "verification" else 3 if mutation == "tool_continuation" else 2
    new_id = flow.new_call_id

    def changed_id() -> str:
        if mutation in ("verification", "tool_continuation") and len(adapter.received) == expected_calls:
            drift()
        return new_id()

    configured = build(parts, new_call_id=changed_id)
    if mutation == "awaited_tool":
        execute = configured._execute_tool

        async def changed_tool(*args: Any, **kwargs: Any) -> Any:
            result = await execute(*args, **kwargs)
            drift()
            return result

        monkeypatch.setattr(configured, "_execute_tool", changed_tool)
    result = await configured.run()
    assert result.status == "failed"
    assert len(adapter.received) == expected_calls
    assert result.acceptance is None or not result.acceptance.is_accepted
    assert parts[3].results == [result]
    finished_calls = [event for event in result.action_trace.events
                      if isinstance(event, FinishedEvent)
                      and isinstance(event.details.operation, LlmOperation)]
    assert len(finished_calls) == expected_calls + 1
    assert finished_calls[-1].details.status == "error"
    # A consumed session cannot restart and evade the guard or append another attempt.
    with pytest.raises(StateTransitionError):
        await configured.run()
    assert len(adapter.received) == expected_calls and parts[3].results == [result]


@pytest.mark.parametrize("field", [
    "state_session", "inference", "policy", "port", "trace", "tools", "output_context",
    "new_call_id", "recorder", "before_inference", "before_publication",
    "assessor_timeout_ms", "max_agent_calls",
])
async def test_frozen_installation_cannot_be_substituted_or_removed(field: str) -> None:
    parts = setup()
    configured = build(parts)
    original = getattr(configured, field)
    replacement = (
        configured.inference.model_copy(update={"timeout_ms": 5001})
        if field == "inference" else object()
    )
    with pytest.raises(AttributeError, match="frozen workflow installation"):
        setattr(configured, field, replacement)
    with pytest.raises(AttributeError, match="frozen workflow installation"):
        delattr(configured, field)
    assert getattr(configured, field) is original
    result = await configured.run()
    assert result.status == "completed" and result.acceptance.is_accepted
    assert len(parts[2].received) == 5
    assert all(request.timeout_ms == 5000 for request in parts[2].received)
    assert configured.result is result and parts[3].results == [result]


@pytest.mark.parametrize("owner", ["session", "factory"])
@pytest.mark.parametrize("field", ["source_reader", "evaluation_owner", "context_service"])
async def test_nested_source_owner_substitution_is_rejected(owner: str, field: str) -> None:
    parts = setup()
    configured = build(parts)
    session = configured.state_session
    target = session if owner == "session" else session.source_factory
    setattr(target, field, object())
    result = await configured.run()
    assert result.status == "failed" and not parts[2].received
    assert parts[3].results == [result]


async def test_source_factory_substitution_is_rejected() -> None:
    parts = setup()
    configured = build(parts)
    configured.state_session.source_factory = setup()[1].state_session.source_factory
    result = await configured.run()
    assert result.status == "failed" and not parts[2].received


def test_legacy_workflow_installation_remains_mutable() -> None:
    flow = setup()[1]
    replacement = flow.inference.model_copy(update={"timeout_ms": 5001})
    flow.inference = replacement
    flow.assessor_timeout_ms = 123
    assert flow.inference is replacement and flow.assessor_timeout_ms == 123


async def test_nested_source_policy_change_is_rejected_before_dispatch() -> None:
    parts = setup()
    configured = build(parts)
    factory = configured.state_session.source_factory
    factory.policy = factory.policy.model_copy(update={
        "max_evaluations": factory.policy.max_evaluations + 1,
    })
    result = await configured.run()
    assert result.status == "failed" and not parts[2].received
    assert parts[3].results == [result]


@pytest.mark.parametrize("field", ["model", "settings", "timeout_ms"])
def test_installed_inference_values_are_deeply_frozen(field: str) -> None:
    configured = build(setup())
    with pytest.raises(ValidationError):
        setattr(configured.inference, field, object())
    with pytest.raises(ValidationError):
        configured.inference.settings.seed = 1
    with pytest.raises(ValidationError):
        configured.inference.model.provider = "different"


@pytest.mark.parametrize("change", ["source_policy", "source_owner", "inference_limits"])
async def test_final_await_drift_never_publishes_accepted_result(change: str) -> None:
    import asyncio

    from incident_platform.tracing.model import FinishedEvent, TerminalResult

    parts = setup()
    configured = build(parts)

    async def drift() -> None:
        await parts[2].call_started(4).wait()
        factory = configured.state_session.source_factory
        if change == "source_policy":
            factory.policy = factory.policy.model_copy(update={
                "max_evaluations": factory.policy.max_evaluations + 1,
            })
        elif change == "source_owner":
            factory.evaluation_owner = object()
        else:
            configured.port._limits = configured.port.limits.model_copy(update={
                "max_input_chars": configured.port.limits.max_input_chars + 1,
            })

    task = asyncio.create_task(drift())
    result = await configured.run()
    await task
    assert result.status == "failed" and len(parts[2].received) == 5
    assert result.acceptance is None or not result.acceptance.is_accepted
    assert result.stages[-1].status == "error"
    assert len(result.stages[-1].inference_results) == 1  # actual usage is retained
    assert parts[3].results == [result] and configured.result is result
    assert not any(isinstance(e, FinishedEvent) and isinstance(e.details.result, TerminalResult)
                   and e.details.result.disposition == "accepted"
                   for e in result.action_trace.events)


@pytest.mark.parametrize("cancel", [False, True])
async def test_terminal_clock_callback_drift_cannot_publish_accepted_trace(cancel: bool) -> None:
    import asyncio

    from incident_platform.tracing.model import FinishedEvent, TerminalResult

    async def execute(drift_at: int | None) -> tuple[Any, int]:
        parts = setup()
        ticks, ids = count(), count()
        calls = 0

        def clock() -> Any:
            nonlocal calls
            calls += 1
            if calls == drift_at:
                if cancel:
                    raise asyncio.CancelledError("terminal publication cancelled")
                factory = parts[1].state_session.source_factory
                factory.policy = factory.policy.model_copy(update={
                    "max_evaluations": factory.policy.max_evaluations + 1,
                })
            return ORIGIN

        trace = TraceSession(
            trace_for(parts[4], parts[-1]).snapshot(),
            new_id=lambda: f"terminal-test-{next(ids)}", clock=clock,
            monotonic=lambda: float(next(ticks)),
        )
        configured = build(parts, trace=trace)
        if cancel and drift_at is not None:
            with pytest.raises(asyncio.CancelledError, match="terminal publication cancelled"):
                await configured.run()
            result = configured.result
        else:
            result = await configured.run()
        assert parts[3].results == [result]
        return result, calls

    baseline, calls = await execute(None)
    assert baseline.status == "completed" and baseline.acceptance.is_accepted
    assert isinstance(baseline.action_trace.events[-1].details.result, TerminalResult)
    result, _ = await execute(calls)  # The terminal finish's injected clock callback.
    assert result.status == ("cancelled" if cancel else "failed") and result.acceptance is None
    assert not any(isinstance(e, FinishedEvent) and isinstance(e.details.result, TerminalResult)
                   and e.details.result.disposition == "accepted"
                   for e in result.action_trace.events)
