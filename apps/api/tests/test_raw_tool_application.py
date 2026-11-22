"""Concrete raw source composition; no State projection and no asserted quality."""

from itertools import count

import pytest
from test_common_output3 import Recorder, raw_setup

from incident_platform.experiments.raw_tool_application import (
    RawDtResource,
    RawSopResource,
    RawToolApplication,
    SourceToolSelection,
)
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.output.common_acceptance import assess_common_output
from incident_platform.output.full_validator import ExecutionCounts
from incident_platform.tools.model import ToolExecution


async def test_actual_raw_application_owns_fresh_candidate_but_not_source_authority() -> None:
    env, document, ctx, binding, assessor = raw_setup()
    ids = count()
    app = RawToolApplication(
        scope=env.scope, sop_service=env.service, context_service=env.contexts,
        sop_resources=(RawSopResource("sop-main", env.selection),), dt_resources=(),
        acceptance=binding, new_id=lambda: f"owned-{next(ids)}",
    )
    counts = ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0)
    before = await app.prepare(counts)
    assert before.retained_state is None and not before.context.sop_evaluations
    context = RunContext(run_id=ctx.run_id, incident_id=ctx.incident_id, trace_id="t",
                         state_version=None, role=None)
    selection = SourceToolSelection(resource_id="sop-main")
    declaration = ToolDeclaration(name="source.sop.evaluate", version="1.0.0")
    assert app.authorize(context, declaration, selection)
    definition = before.registry.resolve(declaration)
    assert definition is not None
    observation = await definition.handler(context, selection)
    await app.consume(ToolExecution("tool-1", "succeeded", observation, None, True))
    after = await app.prepare(counts)
    assert after.retained_state is None
    document["proposed_actions"][0]["sop_refs"][0]["evaluation"] = (
        after.context.sop_evaluations[0].model_dump(mode="json")
    )
    assessor.status = "uncertain"
    result = await assess_common_output(document, after.context, binding=after.acceptance,
                                       recorder=Recorder())
    assert result.outcome == "human_handoff" and result.output is None and assessor.calls == 1
    env.evidence.denied = True
    with pytest.raises(ValueError):
        await app.prepare(counts)


async def test_actual_raw_dt_application_keeps_independent_historical_permission_required() -> None:
    env, _document, ctx, binding, _assessor = raw_setup()
    env.context()
    request = env.policy.current.request
    ids = count()
    app = RawToolApplication(
        scope=env.scope, sop_service=env.service, context_service=env.contexts,
        sop_resources=(RawSopResource("sop-main", env.selection),),
        dt_resources=(RawDtResource("dt-main", request),), acceptance=binding,
        new_id=lambda: f"owned-{next(ids)}",
    )
    counts = ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0)
    turn = await app.prepare(counts)
    definition = turn.registry.resolve(ToolDeclaration(name="source.dt.retrieve", version="1.0.0"))
    context = RunContext(run_id=ctx.run_id, incident_id=ctx.incident_id, trace_id="t",
                         state_version=None, role=None)
    observation = await definition.handler(context, SourceToolSelection(resource_id="dt-main"))
    await app.consume(ToolExecution("tool-1", "succeeded", observation, None, True))
    turn = await app.prepare(counts)
    assert len(turn.context.dt_contexts) == 1
    reference = turn.context.dt_contexts[0]
    assert turn.acceptance.sources.raw_context.verify_retained(reference)
    env.policy.historical = None
    with pytest.raises(ValueError):
        turn.acceptance.sources.raw_context.verify_retained(reference)


async def test_source_replay_recomputes_original_observation_without_model_or_hidden_state() -> None:
    env, _output, ctx, binding, _assessor = raw_setup()

    def installed_app():
        return RawToolApplication(scope=env.scope, sop_service=env.service,
            context_service=env.contexts, sop_resources=(RawSopResource("sop-main", env.selection),),
            dt_resources=(), acceptance=binding, new_id=lambda: "original-evaluation")

    original = installed_app()
    turn = await original.prepare(ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0))
    tool = turn.registry.resolve(ToolDeclaration(name="source.sop.evaluate", version="1.0.0"))
    observed = await tool.handler(RunContext(run_id=ctx.run_id, incident_id=ctx.incident_id,
        trace_id="trace", state_version=None, role=None), SourceToolSelection(resource_id="sop-main"))
    replay = installed_app()
    await replay.verify_replayed_observation(observed)
    after = await replay.prepare(ExecutionCounts(retrieval_count=1, replan_count=0, agent_call_count=2))
    assert after.retained_state is None
    assert after.context.sop_evaluations[0].evaluation_id == "original-evaluation"
    env.evidence.denied = True
    with pytest.raises(ValueError):
        await installed_app().verify_replayed_observation(observed)


@pytest.mark.parametrize("change", ["duplicate", "foreign_sop", "foreign_dt"])
def test_raw_resources_require_complete_exact_ingestion_selection(change):
    from incident_platform.digital_twin.raw_context import RawContextQuery
    from incident_platform.sop.raw_sources import RawSourceSelection

    env, _, _, binding, _ = raw_setup()
    env.context()
    selection = env.selection
    query = env.policy.current.request
    sops = (RawSopResource("sop-main", selection),)
    dts = (RawDtResource("dt-main", query),)
    if change == "duplicate":
        sops *= 2
    elif change == "foreign_sop":
        value = selection.model_dump(mode="json")
        value["scope"]["selection"]["incident_id"] = "foreign-incident"
        sops = (RawSopResource("sop-main", RawSourceSelection.model_validate(value)),)
    else:
        value = query.model_dump(mode="json")
        value["scope"]["selection"]["incident_id"] = "foreign-incident"
        dts = (RawDtResource("dt-main", RawContextQuery.model_validate(value)),)
    with pytest.raises(ValueError):
        RawToolApplication(scope=env.scope, sop_service=env.service, context_service=env.contexts,
            sop_resources=sops, dt_resources=dts, acceptance=binding, new_id=lambda: "unused")


@pytest.mark.parametrize("change", ["uninvoked", "error", "foreign_result", "reused_identity", "unowned_result"])
async def test_raw_consumption_requires_one_actual_owned_successful_observation(change):
    env, _, ctx, binding, _ = raw_setup()
    app = RawToolApplication(scope=env.scope, sop_service=env.service, context_service=None,
        sop_resources=(RawSopResource("sop-main", env.selection),), dt_resources=(), acceptance=binding,
        new_id=lambda: "one-original-evaluation")
    turn = await app.prepare(ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0))
    tool = turn.registry.resolve(ToolDeclaration(name="source.sop.missing", version="1.0.0"))
    context = RunContext(run_id=ctx.run_id, incident_id=ctx.incident_id, trace_id="t", state_version=None, role=None)
    args = SourceToolSelection(resource_id="sop-main")
    observed = await tool.handler(context, args)
    if change == "reused_identity":
        with pytest.raises(ValueError, match="identity cannot be reused"):
            await tool.handler(context, args)
        return
    if change == "foreign_result":
        observed = observed.model_copy(update={"resource_id": "foreign-resource"})
    elif change == "unowned_result":
        await app.consume(ToolExecution("first", "succeeded", observed, None, True))
    with pytest.raises(ValueError):
        await app.consume(ToolExecution("second", "error" if change == "error" else "succeeded", observed,
            "SYNTHETIC_ERROR" if change == "error" else None, change != "uninvoked"))


async def test_raw_dt_original_replay_recomputes_from_independent_snapshot():
    env, _, ctx, binding, _ = raw_setup()
    env.context()
    query = env.policy.current.request

    def installed_app():
        return RawToolApplication(scope=env.scope, sop_service=env.service, context_service=env.contexts,
            sop_resources=(), dt_resources=(RawDtResource("dt-main", query),), acceptance=binding,
            new_id=lambda: "original-dt-context")

    original = installed_app()
    turn = await original.prepare(ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0))
    tool = turn.registry.resolve(ToolDeclaration(name="source.dt.retrieve", version="1.0.0"))
    observed = await tool.handler(RunContext(run_id=ctx.run_id, incident_id=ctx.incident_id, trace_id="t",
        state_version=None, role=None), SourceToolSelection(resource_id="dt-main"))
    replay = installed_app()
    await replay.verify_replayed_observation(observed)
    after = await replay.prepare(ExecutionCounts(retrieval_count=1, replan_count=0, agent_call_count=1))
    assert after.retained_state is None and after.context.dt_contexts[0].context_id == "original-dt-context"
    assert replay.source_material[0].family == "dt_snapshot"


@pytest.mark.parametrize("fault", ["operation", "material", "state_artifact", "dt_operation", "dt_owner", "consume_owner"])
async def test_raw_replay_rejects_wrong_operation_material_or_representation(fault):
    from full_output_fixtures import CurrentEvaluations, fixture

    from incident_platform.experiments.source_tool_model import SourceToolObservation
    from incident_platform.sop.evaluation import load_sop_evaluation_json

    env, _, ctx, binding, _ = raw_setup()
    env.context()
    def installed_app():
        return RawToolApplication(scope=env.scope, sop_service=env.service, context_service=env.contexts,
            sop_resources=(RawSopResource("sop-main", env.selection),),
            dt_resources=(RawDtResource("dt-main", env.policy.current.request),),
            acceptance=binding, new_id=lambda: "original-source")
    app = installed_app()
    turn = await app.prepare(ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0))
    dt = fault.startswith("dt_") or fault == "consume_owner"
    tool = turn.registry.resolve(ToolDeclaration(name="source.dt.retrieve" if dt else "source.sop.evaluate", version="1.0.0"))
    observed = await tool.handler(RunContext(run_id=ctx.run_id, incident_id=ctx.incident_id, trace_id="t",
        state_version=None, role=None), SourceToolSelection(resource_id="dt-main" if dt else "sop-main"))
    replay = installed_app()
    if fault in ("operation", "dt_operation"):
        observed = observed.model_copy(update={"operation": "sop_evaluate" if dt else "dt_retrieve"})
    elif fault == "material":
        observed = observed.model_copy(update={"artifact": observed.artifact.model_copy(update={"steps": ()})})
    elif fault == "state_artifact":
        value = fixture()
        artifact = load_sop_evaluation_json(CurrentEvaluations(value).load(value.context.sop_evaluations[0]))
        observed = SourceToolObservation(schema_id="source_tool_observation", schema_version="1.0.0",
            resource_id="sop-main", operation="sop_evaluate", artifact=artifact)
    elif fault == "dt_owner":
        replay._contexts = None
    else:
        app._owned_contexts = None
        with pytest.raises(ValueError, match="context owner"):
            await app.consume(ToolExecution("original", "succeeded", observed, None, True))
        return
    with pytest.raises((ValueError, TypeError)):
        await replay.verify_replayed_observation(observed)
    assert not replay._evaluations and not replay._context_refs


@pytest.mark.parametrize("narrow", ["entities", "relations", "attributes", "types", "complete", "denied", "callback", "snapshot_callback", "renewed", "broader"])
async def test_raw_current_material_requires_full_retained_proof_coverage(narrow):
    from dataclasses import replace

    from incident_platform.contracts.raw_evidence import raw_documents_equal
    from incident_platform.experiments.payload_scope import freeze_payload_scope

    env, _, ctx, binding, _ = raw_setup()
    env.context()
    initial_grant = env.policy.current
    query = initial_grant.request.query.model_copy(update={"kind": "location", "relation_types": ("located_in", "contains"), "max_depth": 4})
    request = initial_grant.request.model_copy(update={"query": query})
    access = initial_grant.access.model_copy(update={"bound_query": query, "permitted_relation_types": query.relation_types})
    env.policy.current = env.policy.historical = initial_grant.model_copy(update={"request": request, "access": access})
    app = RawToolApplication(scope=env.scope, sop_service=env.service, context_service=env.contexts,
        sop_resources=(), dt_resources=(RawDtResource("dt-main", request),), acceptance=binding,
        new_id=lambda: "owned-original-context")
    counts = ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0)
    turn = await app.prepare(counts)
    handler = turn.registry.resolve(ToolDeclaration(name="source.dt.retrieve", version="1.0.0"))
    observation = await handler.handler(RunContext(run_id=ctx.run_id, incident_id=ctx.incident_id,
        trace_id="t", state_version=None, role=None), SourceToolSelection(resource_id="dt-main"))
    await app.consume(ToolExecution("original", "succeeded", observation, None, True))
    assert len(observation.artifact.result.entities) == 4
    assert len(observation.artifact.result.relations) == 3
    original = env.policy.current
    access = original.access.model_dump(mode="json")
    if narrow == "entities":
        access["permitted_entity_ids"] = [request.query.target_entity_id]
    elif narrow == "relations":
        access["permitted_relation_ids"] = []
    elif narrow == "attributes":
        access["permitted_attribute_ids"] = []
    elif narrow == "types":
        access["permitted_relation_types"] = []
    elif narrow in ("complete", "callback", "snapshot_callback"):
        access["scope_complete"] = False
    elif narrow == "broader":
        access["permitted_entity_ids"].append("extra-authorized-entity")
    grant = original.model_copy(update={"decision_id": "new-current-decision", "access": type(original.access).model_validate(access)})
    env.policy.current = None if narrow == "denied" else grant
    if narrow == "callback":
        env.policy.current = original
        resolve = env.policy.resolve_recorded
        def drift(permission):
            value = resolve(permission)
            env.policy.current = grant
            return value
        env.policy.resolve_recorded = drift
    elif narrow == "snapshot_callback":
        env.policy.current = original
        read = env.sources.snapshot_json
        def drift_snapshot(identity):
            value = read(identity)
            env.policy.current = grant
            return value
        env.sources.snapshot_json = drift_snapshot
    # Historical verification still has the unchanged independently retained grant.
    reference = app._context_refs["dt-main"]
    historical = replace(binding.sources, raw_context=env.contexts)
    env.sources.contexts[reference.context_id] = observation.artifact.model_dump_json().encode()
    assert historical.raw_context.verify_retained(reference) == observation.artifact
    if narrow in ("callback", "snapshot_callback"):
        env.policy.current = original
    if narrow in ("renewed", "broader"):
        after = await app.prepare(counts)
        assert freeze_payload_scope(after.context, after.acceptance.sources, None).context.dt_contexts == (reference,)
        assert raw_documents_equal(app._contexts.verify_retained(reference), observation.artifact)
    else:
        with pytest.raises(ValueError):
            await app.prepare(counts)
        # An acceptance consumer cannot bypass prepare's opt-in current owner.
        with pytest.raises(ValueError):
            app._binding.sources.raw_context.verify_retained(reference)
