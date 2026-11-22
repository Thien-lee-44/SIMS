"""Original B4 scenario/factory ownership with explicit transactional test storage."""

import json
from dataclasses import replace
from types import SimpleNamespace

import neutral_terminal_probe
import pytest
from neutral_role_benchmark_probe import installed
from sop_engine_fixtures import Sources
from test_adaptive_router import facts
from test_policy_handoff import profile as stop_profile

from incident_platform.agents.router import AdaptivePolicy, StateV1RoutingDeriver
from incident_platform.experiments.b4_native_records import freeze_b4_native_config
from incident_platform.experiments.b4_native_scenario import run_b4_native_scenario
from incident_platform.experiments.b4_workflow_installation import b4_bridge_factory
from incident_platform.persistence import (
    adaptive_acceptance,
    adaptive_child,
    adaptive_store,
    adaptive_terminal,
    adaptive_workflow,
    policy_handoff_commands,
    policy_handoff_owner,
    role_tool_store,
    terminal_commands,
)
from incident_platform.persistence.adaptive_records import AdaptiveAdmissionProfile
from incident_platform.persistence.adaptive_workflow import (
    OwnedAdaptiveWorkflowProfile,
    WorkflowSourceBinding,
)
from incident_platform.persistence.associations import SopResolverIdentity
from incident_platform.state.policy_terminal import (
    apply_policy_terminal_delta,
    load_policy_terminal_delta,
)
from incident_platform.tracing.session import TraceSession


def scenario_installation(monkeypatch, *, synthetic=False):
    plan, environment, adapter, store, observations, storage, _assessor = installed(monkeypatch)
    observations._resolver = SopResolverIdentity(Sources.resolver_id, Sources.resolver_rules_version)
    observations._dt = None
    episode = plan.configs[0].configuration_specific.profile
    bounds = episode.bounds
    routing = AdaptivePolicy(
        policy_id="b4-experimental-state-router", policy_version="report-3.7-trial-r1",
        derivation_id="synthetic-state-policy" if synthetic else "state1-inspection",
        derivation_version="synthetic-r1" if synthetic else "state1-inspection-r1",
        unknown_policy="handoff_proposal", max_agent_calls=bounds.max_agent_calls,
        max_retrievals=bounds.max_retrievals, max_replans=bounds.max_replans,
        max_steps=10, **episode.role_execution.model_dump(),
    )
    workflow_profile = OwnedAdaptiveWorkflowProfile(
        schema_id="owned_adaptive_workflow_profile", schema_version="1.0.0",
        capability="owned-adaptive-assessed-and-policy-terminal-r1",
        adaptive=AdaptiveAdmissionProfile(
            schema_id="adaptive_admission_profile", schema_version="1.0.0",
            capability="owned-adaptive-nonterminal-episodes-r1", policy=routing,
            episode=episode, max_handler_calls=6,
        ),
        sources=WorkflowSourceBinding(sop_resolver_id=Sources.resolver_id,
            sop_resolver_rules_version=Sources.resolver_rules_version, dt_owner="absent"),
        assessed_terminal="original-output3-state2-r1", policy_terminal=stop_profile(),
    )
    config = freeze_b4_native_config(config_id="fixture-b4-owner", reference_b3=plan.configs[0],
                                     workflow_profile=workflow_profile)
    transaction = role_tool_store.write_transaction
    for module in (adaptive_store, adaptive_workflow, adaptive_acceptance, adaptive_terminal,
                   policy_handoff_commands):
        for name in ("write_transaction", "read_transaction"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, transaction)
    for module in (adaptive_store, adaptive_workflow):
        monkeypatch.setattr(module, "_current", terminal_commands._current)
    monkeypatch.setattr(adaptive_store, "_version", role_tool_store._version)
    monkeypatch.setattr(adaptive_store, "_state", lambda value: value)
    for module in (adaptive_store, adaptive_child, policy_handoff_owner):
        monkeypatch.setattr(module, "_known", role_tool_store._known)
    # Extend only the storage double's update decoder to the actual policy State3
    # family. The production policy owner still validates and commits the delta.
    load_assessed = neutral_terminal_probe.load_terminal_delta
    apply_assessed = neutral_terminal_probe.apply_terminal_delta
    def load_terminal(raw):
        return load_policy_terminal_delta(raw) if json.loads(raw)["schema_version"] == "3.0.0" else load_assessed(raw)
    def apply_terminal(state, delta):
        return apply_policy_terminal_delta(state, delta) if delta.schema_version == "3.0.0" else apply_assessed(state, delta)
    monkeypatch.setattr(neutral_terminal_probe, "load_terminal_delta", load_terminal)
    monkeypatch.setattr(neutral_terminal_probe, "apply_terminal_delta", apply_terminal)
    return config, environment, adapter, store, storage


async def test_original_native_scenario_factory_defaults_to_unknown_without_inference(monkeypatch):
    config, environment, adapter, _store, storage = scenario_installation(monkeypatch)
    factory = b4_bridge_factory(config, environment, deriver=StateV1RoutingDeriver())
    captured = []

    async def build(context, session, trace):
        # SQL-shape storage exposes the head already produced by the genuine
        # canonical ingestion store; this does not invent a routing fact.
        state = session.current_state
        storage.rows["incident_heads"] = [{"run_id": state.run_id,
            "incident_id": state.incident_id, "state_version": state.state_version}]
        bridge = await factory(context, session, trace)
        captured.append(bridge)
        return bridge

    attempt = await run_b4_native_scenario(
        config, environment.common, build, run_id="native-b4-run", incident_id="native-b4-incident",
        trace_id="native-b4-parent", ingestion_trace_id="native-b4-ingestion", workflow_id="native-b4-workflow",
    )
    assert attempt.record.workflow_disposition == "policy_terminal"
    assert attempt.record.usage.llm_calls.value == 0 and adapter.received == []
    assert attempt.observed.result.policy.state.observation.trigger == "unknown"
    assert attempt.observed.result.policy.state.observation.accepted_content is None
    assert attempt.record.terminal_state.schema_version == "3.0.0"
    assert attempt.ingestion_trace.events and attempt.parent_trace.events
    recovered = await captured[0].recover_observed("native-b4-workflow")
    assert recovered.result == attempt.observed.result and adapter.received == []


async def test_modal_factory_rejects_before_sources_state_or_http(monkeypatch):
    from test_modal_chat_adapter import adapter as modal_adapter

    config, environment, _adapter, _store, storage = scenario_installation(monkeypatch)
    modal = modal_adapter(lambda _: pytest.fail("unsupported installation must not call HTTP"))
    environment = replace(environment, common=replace(environment.common, adapter_factory=lambda: modal))
    factory = b4_bridge_factory(config, environment, deriver=StateV1RoutingDeriver())
    with pytest.raises(ValueError, match="reviewed neutral-verifier transport"):
        # None makes accidental State/trace use before unsupported-transport
        # rejection observable, without creating any invented owner records.
        await factory(None, None, None)
    assert not storage.rows


async def test_native_factory_installs_same_adapter_for_actual_children_and_verifier(monkeypatch):
    config, environment, adapter, _store, _storage = scenario_installation(monkeypatch, synthetic=True)
    def derive(state):
        # Explicit engineering controls, not State-derived routing evidence.
        planned = any(request.context.role == "planning" for request in adapter.received)
        verified = any(request.context.role == "verification" for request in adapter.received)
        return facts(state, retrieval_needed="true" if state.routing_metadata.retrieval_count == 0 else "false",
            plan_current="true" if planned else "false",
            verification_pending="true" if planned and not verified else "false")
    factory = b4_bridge_factory(config, environment, deriver=SimpleNamespace(derive=derive))
    attempt = await run_b4_native_scenario(
        config, environment.common, factory, run_id="sourceful-b4-run", incident_id="sourceful-b4-incident",
        trace_id="sourceful-b4-parent", ingestion_trace_id="sourceful-b4-ingestion", workflow_id="sourceful-b4-workflow",
    )
    assert attempt.record.workflow_disposition == "assessed_terminal"
    assert attempt.record.usage.llm_calls.value == len(adapter.received) == 4
    assert attempt.record.terminal_state.schema_version == "2.0.0"
    assert [request.context.role for request in adapter.received] == [
        "sop_context_retrieval", "sop_context_retrieval", "planning", "verification",
    ]
    assert len({request.settings.settings_version for request in adapter.received}) == 1


@pytest.mark.parametrize("drift", ["state_context", "trace_scope", "trace_config", "source_engine"])
async def test_native_factory_rejects_original_binding_drift_before_workflow_or_dispatch(monkeypatch, drift):
    config, environment, adapter, store, storage = scenario_installation(monkeypatch)
    if drift == "source_engine":
        original_roles = environment.session_roles
        async def changed_roles(context, session, trace):
            selected = await original_roles(context, session, trace)
            # Independent storage-owner mismatch, not a model-supplied claim.
            selected.sources.engine = object()
            return selected
        environment = replace(environment, session_roles=changed_roles)
    factory = b4_bridge_factory(config, environment, deriver=StateV1RoutingDeriver())

    async def changed_binding(context, session, trace):
        if drift == "state_context":
            context = context.model_copy(update={"state_version": context.state_version + 1})
        elif drift == "trace_scope":
            context = context.model_copy(update={"trace_id": "another-parent"})
        elif drift == "trace_config":
            header = trace.snapshot()
            trace = TraceSession(header.model_copy(update={
                "config": header.config.model_copy(update={"config_id": "another-config"}),
            }), new_id=environment.common.new_id, clock=environment.common.clock,
                monotonic=environment.common.monotonic)
        return await factory(context, session, trace)

    message = "actual ingested State" if drift == "state_context" else "canonical ingestion storage" if drift == "source_engine" else "original parent trace"
    with pytest.raises(ValueError, match=message):
        await run_b4_native_scenario(
            config, environment.common, changed_binding, run_id="drift-run", incident_id="drift-incident",
            trace_id="drift-parent", ingestion_trace_id="drift-ingestion", workflow_id="drift-workflow",
        )
    assert store.snapshots  # The rejection was reached after actual scenario ingestion.
    assert not storage.rows.get("role_episode_executions")
    assert not storage.rows.get("terminal_commands") and adapter.received == []
