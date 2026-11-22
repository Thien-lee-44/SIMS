"""Actual source/command composition using an explicitly in-memory storage probe."""

from itertools import count

import rfc8785
from persistence_fixtures import evidence as delivery
from persistence_fixtures import snapshot_bytes
from sop_engine_fixtures import History, evidence, setup
from test_action_trace_runtime import new_session
from test_common_output3 import raw_setup
from test_tool_state import SourceCommandProbe
from trace_fixtures import trace_doc

from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.loader import parse_evidence
from incident_platform.experiments.b2 import evidence_registration_delta
from incident_platform.experiments.source_tool_model import SourceToolSelection
from incident_platform.experiments.state_tool_application import (
    StateToolApplication,
    StateToolSources,
)
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.ingestion.service import AcceptedEvidence, validated_evidence_identity
from incident_platform.output.full_validator import ExecutionCounts
from incident_platform.persistence.associations import AcceptedAuditArtifact
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.persistence.tool_commands import apply_owned_tool_delta, owned_tool_cause
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import DeltaActor, StateDelta
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import EvidenceReference, IncidentState
from incident_platform.state.snapshot import load_state_snapshot_json
from incident_platform.tools.model import ToolExecution


async def test_state_tool_commits_each_original_then_produces_visible_owned_fresh_query() -> None:
    record = parse_evidence(evidence({"samples": [{"flag": True}]}))
    sources, state_doc, original_input = setup([record.model_dump(mode="json")])
    state_doc["evidence_refs"] = []
    initial = parse_incident_state(state_doc)

    class Store(SourceCommandProbe):
        async def commit_owned_source_tool_delta(
            self, expected: StateBinding, delta: StateDelta, *, observation_receipt_id: str,
            receipt_id: str, operation,
        ) -> StateCommitReceipt:
            produced = observations.records[observation_receipt_id]
            assert produced.basis == expected
            assert delta.cause == owned_tool_cause(produced.receipt_id, operation)
            apply_owned_tool_delta(await self.state_at(expected), delta, produced.artifact,
                                   operation, reader=sources, context_service=None)
            receipt = await self.commit_delta(expected, delta, receipt_id=receipt_id)
            self.audit[receipt_id] = AcceptedAuditArtifact(receipt, produced.artifact, produced.reference)
            sources.history = History(tuple(a.artifact for a in self.audit.values()))
            return receipt

    store = Store()
    await store.register_incident(load_state_snapshot_json(snapshot_bytes(initial, "initial", None)))
    await store.register(AcceptedEvidence(record, delivery(record.evidence_id).delivery),
                         validated_evidence_identity(record)[1])
    command = evidence_registration_delta(
        initial, DeltaActor(kind="service", actor_id="b2-state-builder", role=None),
        EvidenceReference(run_id=initial.run_id, evidence_id=record.evidence_id),
        delta_id="registration", created_at="2026-10-24T10:00:00Z",
    )
    receipt = await store.commit_delta(bind_incident_state(initial), command, receipt_id="register")
    session = await DurableToolStateSession.recover(
        store, snapshot_id="initial", target=receipt.after, receipt_ids=("register",)
    )

    async def factory(state: IncidentState, contexts: tuple[DtContext, ...]) -> StateToolSources:
        document = original_input.model_dump(mode="json")
        document["state"] = bind_incident_state(state).model_dump(mode="json")
        return StateToolSources(sources, {"sop-main": EvaluationInput.model_validate(document)},
                                None, {}, lambda context: None)

    # This probe validates composition only, not database ownership/durability.
    from incident_platform.experiments.owned_tool_sources import SelectedObservationOwner
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.persistence.observation_records import SourceObservationReceipt
    from incident_platform.persistence.observation_view import VerifiedObservationView
    from incident_platform.persistence.observations import SourceObservationStore
    from incident_platform.sop.evaluator import evaluate_sop
    from incident_platform.state.canonical import canonical_incident_state_bytes

    class Observations(SourceObservationStore):
        def __init__(self):
            self.records = {}

        async def receipt(self, identity):
            return self.records.get(identity)

        async def observe_sop(self, receipt_id, evaluation_id, input):
            state = await store.state_at(input.state)
            artifact = evaluate_sop(evaluation_id, input, retained_state=state, source_reader=sources)
            _raw, reference, basis = artifact_identity(artifact)
            receipt = SourceObservationReceipt(receipt_id, basis, reference, artifact, rfc8785.dumps({
                "operation": "sop_evaluate", "evaluation_id": evaluation_id,
                "input": input.model_dump(mode="json"), "resolver_id": sources.resolver_id,
                "resolver_rules_version": sources.resolver_rules_version}))
            self.records[receipt_id] = receipt
            return receipt

        async def load_verified_view(self, receipt_ids, basis, *, position):
            assert position == "current"
            state = await store.current_state(basis.run_id, basis.incident_id)
            assert bind_incident_state(state) == basis
            return VerifiedObservationView(receipts=tuple(self.records[i] for i in receipt_ids),
                basis=basis, state=canonical_incident_state_bytes(state), snapshots={}, readers=(),
                position=position, policy=None, clock=lambda: "2026-10-24T10:00:00Z",
                new_context_id=lambda: "unused")

    observations = Observations()
    store.productions = observations.records

    _env, _output, _ctx, acceptance, _assessor = raw_setup()
    ids = count()
    template = trace_doc(sealed=False)
    template.update(run_id=initial.run_id, incident_id=initial.incident_id)
    app = StateToolApplication(observations=observations, observation_owner=SelectedObservationOwner(observations), trace=new_session(template),session=session, sources=factory, acceptance=acceptance,
                               new_id=lambda: f"owned-{next(ids)}",
                               clock=lambda: "2026-10-24T10:00:00Z")
    counts = ExecutionCounts(retrieval_count=0, replan_count=0, agent_call_count=0)
    declaration = ToolDeclaration(name="source.sop.evaluate", version="1.0.0")
    for ordinal in range(2):
        turn = await app.prepare(counts)
        current = session.current_state
        context = RunContext(run_id=current.run_id, incident_id=current.incident_id,
                             trace_id="t", state_version=current.state_version, role=None)
        definition = turn.registry.resolve(declaration)
        result = await definition.handler(context, SourceToolSelection(resource_id="sop-main"))
        await app.consume(ToolExecution(f"tool-{ordinal}", "succeeded", result, None, True))
        after = await app.prepare(counts)
        assert len(after.context.sop_evaluations) == 1
        assert after.context.basis.state.state_version == ordinal + 2
        assert session.current_state.routing_metadata.retrieval_count == ordinal + 1
    assert session.current_state.state_version == 3
    assert len(session.history.audit_artifacts) == 2
    assert len(observations.records) == 4
    assert [r.basis.state_version for r in observations.records.values()] == [1, 2, 2, 3]
    assert [a.artifact.input.state.state_version for a in session.history.audit_artifacts] == [1, 2]
    assert session.history.audit_artifacts[0].artifact.input.state.state_version == 1
    assert after.context.basis.state.state_version == 3
    assert after.context.sop_evaluations[0].evaluation_id != (
        session.history.audit_artifacts[0].artifact.evaluation_id
    )
    recovered = await DurableToolStateSession.recover(
        store, snapshot_id="initial", target=bind_incident_state(session.current_state),
        receipt_ids=tuple(r.receipt_id for r in session.history.receipts),
    )
    assert recovered.current_state == session.current_state
    assert store.commands == 3  # One registration and two logical retrieval transitions.


async def test_dt_compound_noop_still_counts_once_and_refreshes_owned_new_basis():
    """Explicit memory probe: source production/reverification, not a DB durability claim."""
    import json

    from state_fixtures import initial_state

    from incident_platform.digital_twin.context_model import ContextQuery
    from incident_platform.digital_twin.context_service import ContextService
    from incident_platform.experiments.owned_tool_sources import SelectedObservationOwner
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.persistence.observation_records import SourceObservationReceipt
    from incident_platform.persistence.observation_view import VerifiedObservationView
    from incident_platform.persistence.observations import SourceObservationStore
    from incident_platform.state.canonical import canonical_incident_state_bytes

    store = SourceCommandProbe()
    state = initial_state()
    await store.register_incident(load_state_snapshot_json(snapshot_bytes(state, "initial", None)))
    session = await DurableToolStateSession.recover(store, snapshot_id="initial",
        target=bind_incident_state(state), receipt_ids=())
    ids = count()
    env = store.env
    from test_digital_twin_context import _access

    from incident_platform.digital_twin.context_model import AccessScopeProjection, BoundQuery

    original_scope = env.policy.access.model_dump(mode="json")
    original_scope.pop("identity")

    class Policy:
        # Explicit synthetic current/historical grants, bound independently per query.
        def __init__(self):
            self.recorded = {}

        def authorize(self, query):
            value = dict(original_scope)
            value["bound_query"] = {name: getattr(query, name) for name in BoundQuery.model_fields}
            grant = _access(AccessScopeProjection.model_validate(value),
                            decision_id=f"decision-{query.state.state_version}")
            self.recorded[grant.identity.decision_id] = grant
            return grant

        def resolve_recorded_permission(self, identity, query):
            return self.recorded.get(identity.decision_id)

    env.policy = Policy()
    env.service = ContextService(sources=env.sources, policy=env.policy,
        clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: f"context-{next(ids)}")

    class Observations(SourceObservationStore):
        def __init__(self):
            self.records = store.productions

        async def receipt(self, identity):
            return self.records.get(identity)

        async def observe_dt(self, identity, query):
            artifact = env.service.retrieve(query)
            env.sources.retain(artifact)
            _raw, reference, basis = artifact_identity(artifact)
            result = SourceObservationReceipt(identity, basis, reference, artifact,
                rfc8785.dumps({"operation": "dt_retrieve", "query": query.model_dump(mode="json")}))
            self.records[identity] = result
            return result

        async def load_verified_view(self, receipt_ids, basis, *, position):
            actual = await store.state_at(basis)
            if position == "current":
                assert bind_incident_state(await store.current_state(basis.run_id, basis.incident_id)) == basis
            selected = tuple(self.records[i] for i in receipt_ids)
            snapshot = env.snapshot
            view = VerifiedObservationView(receipts=selected, basis=basis,
                state=canonical_incident_state_bytes(actual),
                snapshots={(snapshot.dt_snapshot_id, snapshot.dt_snapshot_version): json.dumps(env.sources.snapshot).encode()},
                readers=(), position=position, policy=env.policy,
                clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: "unused")
            for receipt in selected:
                view.context_service.verify_retained_current(receipt.reference)
            return view

    sources, _, _ = setup([])

    async def factory(actual, contexts):
        env.sources.state = actual
        value = env.query.model_dump(mode="json")
        value["state"] = bind_incident_state(actual).model_dump(mode="json")
        return StateToolSources(sources, {}, env.service, {"dt-main": ContextQuery.model_validate(value)},
                                env.sources.retain)

    observations = Observations()
    _, _, _, acceptance, _ = raw_setup()
    trace = trace_doc(sealed=False)
    trace.update(run_id=state.run_id, incident_id=state.incident_id)
    app = StateToolApplication(session=session, sources=factory, acceptance=acceptance,
        observations=observations, observation_owner=SelectedObservationOwner(observations), trace=new_session(trace),
        new_id=lambda: f"owned-{next(ids)}", clock=lambda: "2026-10-24T03:00:10Z")
    for ordinal in range(2):
        counts = ExecutionCounts(retrieval_count=ordinal, replan_count=0, agent_call_count=ordinal + 1)
        turn = await app.prepare(counts)
        definition = turn.registry.resolve(ToolDeclaration(name="source.dt.retrieve", version="1.0.0"))
        context = RunContext(run_id=state.run_id, incident_id=state.incident_id, trace_id="trace-dt",
            state_version=session.current_state.state_version, role=None)
        observed = await definition.handler(context, SourceToolSelection(resource_id="dt-main"))
        update = await app.consume(ToolExecution(f"tool-{ordinal}", "succeeded", observed, None, True))
        assert update.before == observed.artifact.query.state
        assert update.after == update.refresh.artifact.query.state
        assert update.after.state_version == update.before.state_version + 1
        assert update.refresh.artifact.context_id != observed.artifact.context_id
        assert session.current_state.routing_metadata.retrieval_count == ordinal + 1
    assert len(store.audit) == 2 and len(store.productions) == 4
    assert len(session.history.receipts[1].delta.changes) == 1  # The successful no-op still counts.
    assert len(app.source_material) == 1 and app.source_material[0].family == "dt_snapshot"
    receipts = await app.retained_owned_observations(app.observation_receipt_ids)
    await app.verify_owned_selection(update.refresh, receipts[-1], receipts, turn.source_profile)


async def test_consume_selects_exact_owned_dt_dependencies_before_command():
    """Selection probe only: independent owner must still reload and verify ledger rows."""
    from dataclasses import replace
    from types import SimpleNamespace

    import pytest
    from test_digital_twin_context import _environment

    from incident_platform.experiments.source_tool_model import SourceToolObservation
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.persistence.observation_records import SourceObservationReceipt
    from incident_platform.sop.evaluator import evaluate_sop

    reader, state_doc, inp = setup([])
    state = parse_incident_state(state_doc)
    basis = bind_incident_state(state)
    dt_env = _environment(state=basis)
    dt_env.sources.state = state
    context = dt_env.service.retrieve(dt_env.query)
    _, context_ref, _ = artifact_identity(context)
    evaluation = evaluate_sop("dependency-selection", inp, retained_state=state, source_reader=reader)
    # This narrow inventory fixture is not an accepted/recomputed SOP result.
    # The owner below always refuses before any State command can occur.
    evaluation = evaluation.model_copy(update={"input": evaluation.input.model_copy(update={
        "dt_contexts": (context_ref,), "dt_snapshots": (context.query.snapshot,),
    })})
    _, reference, _ = artifact_identity(evaluation)
    sop_receipt = SourceObservationReceipt("owned-sop", basis, reference, evaluation, b"{}")
    dt_receipt = SourceObservationReceipt("owned-dt", basis, context_ref, context, b"{}")
    source = StateToolSources(reader, {"sop-main": evaluation.input}, None, {}, lambda _: None)
    _, _, _, acceptance, _ = raw_setup()

    async def current():
        return state

    class OwnerRefusal(RuntimeError):
        pass

    class Owner:
        def __init__(self):
            self.calls = []

        async def select(self, identities, selected_basis):
            self.calls.append((identities, selected_basis))
            raise OwnerRefusal("ledger verification deliberately refuses")

    for defect in (None, "missing", "stale", "duplicate", "wrong-reference"):
        owner = Owner()
        app = StateToolApplication(session=SimpleNamespace(check_current=current), sources=None,
            acceptance=acceptance, new_id=lambda: pytest.fail("no command may start"),
            clock=lambda: "2026-10-24T10:00:00Z", trace=None, observations=None,
            observation_owner=owner)
        observed = app._observe("sop-main", "sop_evaluate", evaluation, source)
        assert isinstance(observed, SourceToolObservation)
        app._receipts[sop_receipt.receipt_id] = sop_receipt
        if defect != "missing":
            dependency = dt_receipt
            if defect == "stale":
                dependency = replace(dependency, basis=basis.model_copy(update={"state_version": basis.state_version + 1}))
            if defect == "wrong-reference":
                dependency = replace(dependency, reference=context_ref.model_copy(update={"context_id": "foreign"}))
            app._receipts[dependency.receipt_id] = dependency
        if defect == "duplicate":
            app._receipts["duplicate"] = replace(dt_receipt, receipt_id="duplicate")
        execution = ToolExecution("tool", "succeeded", observed, None, True)
        if defect is None:
            with pytest.raises(OwnerRefusal):
                await app.consume(execution)
            assert owner.calls == [(("owned-sop", "owned-dt"), basis)]
        else:
            with pytest.raises(ValueError, match="unique same-basis DT dependency"):
                await app.consume(execution)
            assert owner.calls == []
        assert app.tool_updates == ()
