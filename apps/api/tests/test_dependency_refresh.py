"""Sourceful in-memory ownership probe; real PostgreSQL durability has separate tests."""

import asyncio
from copy import deepcopy
from dataclasses import replace
from itertools import count
from types import SimpleNamespace

import pytest
import rfc8785
from full_output_fixtures import fixture
from persistence_fixtures import counter_delta
from sop_engine_fixtures import definition
from test_digital_twin_context import _environment

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.experiments.dependency_refresh import DependencyRefreshKernel
from incident_platform.experiments.source_tool_profile import state_source_profile
from incident_platform.experiments.state_tool_application import StateToolSources
from incident_platform.persistence.associations import artifact_identity
from incident_platform.persistence.dependency_refresh_history import replay_refresh
from incident_platform.persistence.dependency_refresh_records import (
    DependencyRefreshEvent,
    DependencyRefreshPlan,
    DependencyRefreshProfile,
    DependencySelection,
    RefreshObserved,
)
from incident_platform.persistence.dependency_refresh_store import (
    DependencyRefreshStore,
    RefreshParent,
    same,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.sop.evaluation import load_sop_evaluation_json
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.transition import apply_state_delta

NOW = "2026-01-01T00:00:00.000000Z"


def owned_request(artifact):
    value = ({"operation": "sop_evaluate", "evaluation_id": artifact.evaluation_id,
              "input": artifact.input.model_dump(mode="json"),
              "resolver_id": artifact.input.resolver_id,
              "resolver_rules_version": artifact.input.resolver_rules_version}
             if isinstance(artifact, SopEvaluation) else
             {"operation": "dt_retrieve", "query": artifact.query.model_dump(mode="json")})
    return rfc8785.dumps(value)


def installed(*, with_dependency=True, multiple_steps=False):
    sop = definition()
    if multiple_steps:
        extra = deepcopy(sop["steps"][0])
        extra["step_id"] = "step-z"
        sop["steps"].append(extra)
    value = fixture(sop=sop)
    original = load_sop_evaluation_json(value.sources.history.evaluation_json(value.context.sop_evaluations[0]))
    before = parse_incident_state(value.state)
    environment = _environment(state=bind_incident_state(before))
    environment.sources.state = before
    dt = environment.service.retrieve(environment.query)
    environment.sources.retain(dt)
    # The existing full-output fixture provides real evaluator/source ports.
    inp = original.input.model_dump(mode="json")
    inp["dt_contexts"] = [artifact_identity(dt)[1].model_dump(mode="json")] if with_dependency else []
    inp["dt_snapshots"] = [dt.query.snapshot.model_dump(mode="json")] if with_dependency else []
    if multiple_steps:
        target = deepcopy(inp["targets"][0])
        target["step_ref"]["step_id"] = "step-z"
        inp["targets"].insert(0, target)
        bindings = []
        for binding in inp["item_bindings"]:
            changed = deepcopy(binding)
            changed["requirement_ref"]["step_id"] = "step-z"
            changed["missing_information_id"] += "-z"
            bindings.append(changed)
        inp["item_bindings"].extend(bindings)
    original_input = EvaluationInput.model_validate(inp)
    original = evaluate_sop("original-selected", original_input, retained_state=before,
                            source_reader=value.sources, context_service=environment.service)
    change = counter_delta(before.state_version).model_copy(update={
        "run_id": before.run_id, "incident_id": before.incident_id})
    after = apply_state_delta(before, change)
    profile = DependencyRefreshProfile(schema_id="source_dependency_refresh_profile", schema_version="1.0.0", profile_id="test-closure", policy="owned-referenced-dt-then-selected-sop-r1",
        sources=state_source_profile({"sop": original_input}, {"dt": dt.query}))
    parent = RefreshParent(bind_incident_state(before), bind_incident_state(after), ("original-sop",))
    plan = DependencyRefreshPlan(schema_id="source_dependency_refresh_plan", schema_version="1.0.0", refresh_id="refresh", owner_id="owner", parent_owner_id="test-parent",
        parent_id="parent", before=parent.before, after=parent.after,
        original_sop_receipt_id="original-sop", sop_resource_id="sop",
        dependencies=(DependencySelection(receipt_id="original-dt", resource_id="dt"),) if with_dependency else (), profile=profile)
    objects = {}
    for name, artifact in (("original-sop", original), ("original-dt", dt)):
        _raw, ref, basis = artifact_identity(artifact)
        objects[name] = SourceObservationReceipt(name, basis, ref, artifact, owned_request(artifact))
    calls = []
    failure = SimpleNamespace(kind=None, at=0)
    history = SimpleNamespace(value=None)
    state = SimpleNamespace(value=after)
    sequence = count()

    class Observations:
        async def receipt(self, identity):
            receipt = objects.get(identity)
            return None if receipt is None else replace(receipt,
                artifact=type(receipt.artifact).model_validate(source_snapshot(receipt.artifact)))

        async def load_verified_view(self, identities, basis, *, position):
            assert position == "current" and basis == bind_incident_state(state.value)
            assert all(objects[i].basis == basis for i in identities)
            return SimpleNamespace(receipt_ids=identities)

        async def observe_dt(self, identity, query):
            calls.append("dt")
            fresh = _environment(state=bind_incident_state(state.value))
            fresh.sources.state = state.value
            fresh.service._new_context_id = lambda: "fresh-" + str(next(sequence))
            artifact = fresh.service.retrieve(query)
            return self.produced(identity, artifact)

        async def observe_sop(self, identity, evaluation_id, input):
            calls.append("sop")
            fresh = _environment(state=bind_incident_state(state.value))
            fresh.sources.state = state.value
            for receipt in objects.values():
                if isinstance(receipt.artifact, DtContext) and receipt.basis == input.state:
                    fresh.sources.retain(receipt.artifact)
            artifact = evaluate_sop(evaluation_id, input, retained_state=state.value,
                                   source_reader=value.sources, context_service=fresh.service)
            return self.produced(identity, artifact)

        def produced(self, identity, artifact):
            if failure.kind == "before" and len(calls) == failure.at:
                raise ValueError("actual source failure")
            _raw, ref, basis = artifact_identity(artifact)
            receipt = SourceObservationReceipt(identity, basis, ref, artifact, owned_request(artifact))
            objects[identity] = receipt
            if len(calls) == failure.at:
                if failure.kind == "unknown":
                    raise CommitOutcomeUnknown()
                if failure.kind == "cancel":
                    raise asyncio.CancelledError()
            return receipt

    class Store(DependencyRefreshStore):
        def __init__(self):
            self.sources = Observations()
            self.profile = profile

        def check(self):
            assert exact_bytes(self.profile) == exact_bytes(plan.profile)

        async def begin(self, identity, **selection):
            assert identity == plan.refresh_id
            assert selection["original_sop_receipt_id"] == "original-sop"
            if history.value is None:
                history.value = replay_refresh(plan, ())
                return history.value, True
            return history.value, False

        async def history(self, identity):
            assert identity == plan.refresh_id
            return history.value

        async def current_state(self, basis):
            if bind_incident_state(state.value) != basis:
                raise ValueError("captured basis changed")
            return deepcopy(state.value)

        async def append(self, previous, observation):
            if previous.last_hash != history.value.last_hash:
                raise ValueError("another operation advanced history")
            if isinstance(observation, RefreshObserved):
                self.check_receipt(previous.pending, objects.get(observation.receipt_id))
            event = DependencyRefreshEvent(schema_id="source_dependency_refresh_event", schema_version="1.0.0", refresh_id=plan.refresh_id, sequence=len(previous.events),
                previous_hash=previous.last_hash, observation=observation)
            history.value = replay_refresh(plan, (*previous.events, event))
            return history.value

        async def verified(self, completed):
            assert completed.completed
            await self.current_state(completed.plan.after)
            receipts = tuple(objects[r.receipt_id] for r in completed.results)
            assert all(r.basis == completed.plan.after for r in receipts)
            assert same(receipts[-1].artifact.input.dt_contexts, tuple(r.reference for r in receipts[:-1]))
            return SimpleNamespace(receipt_ids=tuple(r.receipt_id for r in receipts))

    store = Store()

    async def factory(current, contexts):
        # Recompute from actual current state, not original input rebinding.
        current_input = original_input.model_dump(mode="json")
        current_input["state"] = bind_incident_state(current).model_dump(mode="json")
        current_input["dt_contexts"] = [artifact_identity(c)[1].model_dump(mode="json") for c in contexts]
        current_input["dt_snapshots"] = [dt.query.snapshot.model_dump(mode="json")] if contexts else []
        query = dt.query.model_dump(mode="json")
        query["state"] = bind_incident_state(current).model_dump(mode="json")
        return StateToolSources(value.sources, {"sop": EvaluationInput.model_validate(current_input)},
            None, {"dt": ContextQuery.model_validate(query)}, lambda c: None)

    kernel = DependencyRefreshKernel(store, sources=factory, clock=lambda: NOW, monotonic=lambda: 1.0)
    return SimpleNamespace(kernel=kernel, store=store, plan=plan, calls=calls, objects=objects,
                           failure=failure, state=state, history=history, before=before)


async def run(env):
    return await env.kernel.run("refresh", parent_id="parent", original_sop_receipt_id="original-sop",
        sop_resource_id="sop", dependencies=env.plan.dependencies)


async def test_genuine_current_dt_then_sop_and_restart_without_redispatch():
    env = installed()
    result = await run(env)
    assert env.calls == ["dt", "sop"] and result.owned_production_count == 2
    assert result.current_view is not None and result.verification_read_count is None
    assert env.objects["original-sop"].basis == env.plan.before
    assert env.objects["original-dt"].basis == env.plan.before
    resumed = await run(env)
    assert resumed.history == result.history and env.calls == ["dt", "sop"]


@pytest.mark.parametrize("fault", ["before", "unknown", "cancel"])
@pytest.mark.parametrize("phase", [1, 2])
async def test_failure_reservations_preserve_real_progress_and_never_redispatch(fault, phase):
    env = installed()
    env.failure.kind, env.failure.at = fault, phase
    with pytest.raises(asyncio.CancelledError if fault == "cancel" else (ValueError, PersistenceError)):
        await run(env)
    original_calls = list(env.calls)
    if fault == "before":
        with pytest.raises(CommitOutcomeUnknown):
            await env.kernel.inspect("refresh")
    else:
        result = await env.kernel.inspect("refresh")
        assert result.owned_production_count == phase
        assert result.history.results[-1].duration_ms is None
        assert result.current_view is None if phase == 1 else result.current_view is not None
    assert env.calls == original_calls


@pytest.mark.parametrize("fault", ["query", "targets", "basis", "extra"])
async def test_factory_profile_drift_rejects_before_any_production(fault):
    env = installed()
    original = env.kernel.sources

    async def changed(state, contexts):
        selected = await original(state, contexts)
        if fault == "query":
            selected.queries["dt"] = selected.queries["dt"].model_copy(update={"max_nodes": 1})
        elif fault == "targets":
            selected.evaluations["sop"] = selected.evaluations["sop"].model_copy(update={"targets": ()})
        elif fault == "basis":
            selected.queries["dt"] = selected.queries["dt"].model_copy(update={"state": env.plan.before})
        else:
            selected.queries["unrelated"] = selected.queries["dt"]
        return selected

    env.kernel.sources = changed
    with pytest.raises(ValueError):
        await run(env)
    assert env.calls == []


async def test_current_basis_change_between_phases_never_relabels_or_continues():
    env = installed()
    original = env.store.sources.observe_dt

    async def observed(identity, query):
        result = await original(identity, query)
        env.state.value = apply_state_delta(env.state.value,
            counter_delta(env.state.value.state_version).model_copy(update={
                "run_id": env.state.value.run_id, "incident_id": env.state.value.incident_id}))
        return result

    env.store.sources.observe_dt = observed
    with pytest.raises(ValueError, match="basis changed"):
        await run(env)
    assert env.calls == ["dt"]
    assert len(env.history.value.results) == 1 and not env.history.value.completed


async def test_source_callback_receives_detached_reservation_selector():
    env = installed()
    original = env.store.sources.observe_dt

    async def observed(identity, query):
        result = await original(identity, query)
        query.__dict__["max_nodes"] = 1
        return result

    env.store.sources.observe_dt = observed
    result = await run(env)
    assert result.history.reservations[0].query.max_nodes != 1
    assert env.calls == ["dt", "sop"]


@pytest.mark.parametrize("fault", ["chain", "extra", "result", "scope", "basis", "duplicate"])
async def test_exact_history_rejects_corrupt_or_unbounded_phases(fault):
    env = installed()
    result = await run(env)
    events = list(result.history.events)
    if fault == "chain":
        events[1] = events[1].model_copy(update={"previous_hash": events[0].previous_hash})
    elif fault == "extra":
        events.append(events[-1])
    elif fault == "result":
        events[0] = events[0].model_copy(update={"observation": events[1].observation})
    else:
        reserved = events[0].observation
        if fault == "scope":
            reserved = reserved.model_copy(update={"resource_id": "unrelated"})
        elif fault == "basis":
            reserved = reserved.model_copy(update={"query": reserved.query.model_copy(update={"state": env.plan.before})})
        else:
            reserved = reserved.model_copy(update={"receipt_id": "original-dt"})
        events[0] = events[0].model_copy(update={"observation": reserved})
    with pytest.raises(PersistenceError):
        replay_refresh(result.history.plan, tuple(events))


async def test_sop_without_referenced_dt_does_not_query_available_unrelated_resource():
    env = installed(with_dependency=False)
    result = await run(env)
    assert result.owned_production_count == 1 and env.calls == ["sop"]
    assert result.history.plan.profile.sources.digital_twin  # Available is not requested.


async def test_lost_result_event_ack_preserves_interruption_and_does_not_continue():
    from incident_platform.persistence.dependency_refresh_records import RefreshObserved

    env = installed()
    append = env.store.append
    fired = False

    async def lose(previous, observed):
        nonlocal fired
        result = await append(previous, observed)
        if isinstance(observed, RefreshObserved) and not fired:
            fired = True
            raise CommitOutcomeUnknown()
        return result

    env.store.append = lose
    with pytest.raises(CommitOutcomeUnknown):
        await run(env)
    assert env.history.value.interrupted and len(env.history.value.results) == 1
    result = await env.kernel.inspect("refresh")
    assert result.current_view is None and env.calls == ["dt"]


@pytest.mark.parametrize("fault", ["same-basis", "duplicate", "duplicate-resource", "sop-scope"])
def test_exact_plan_boundaries_reject_invalid_selections(fault):
    env = installed()
    document = env.plan.model_dump(mode="json")
    if fault == "same-basis":
        document["after"] = document["before"]
    elif fault == "duplicate":
        document["dependencies"] *= 2
    elif fault == "duplicate-resource":
        document["dependencies"].append({"receipt_id": "other", "resource_id": "dt"})
    else:
        document["sop_resource_id"] = "unrelated"
    with pytest.raises(ValueError):
        DependencyRefreshPlan.model_validate(document)


@pytest.mark.parametrize("fault", ["neither", "native-id", "duration"])
async def test_phase_measurements_and_selectors_are_explicit(fault):
    from incident_platform.persistence.dependency_refresh_records import (
        RefreshObserved,
        RefreshReserved,
    )

    env = installed()
    result = await run(env)
    reserved = result.history.reservations[0].model_dump(mode="json")
    if fault == "duration":
        observed = result.history.results[0].model_dump(mode="json")
        observed["duration_ms"] = None
        with pytest.raises(ValueError):
            RefreshObserved.model_validate(observed)
    else:
        reserved["query"] = None if fault == "neither" else reserved["query"]
        reserved["evaluation_id"] = "unexpected" if fault == "native-id" else None
        with pytest.raises(ValueError):
            RefreshReserved.model_validate(reserved)


async def test_duplicate_live_run_cannot_reconcile_or_repeat_an_inflight_source():
    env = installed()
    entered, release = asyncio.Event(), asyncio.Event()
    original = env.store.sources.observe_dt

    async def waiting(*args):
        entered.set()
        await release.wait()
        return await original(*args)
    env.store.sources.observe_dt = waiting
    task = asyncio.create_task(run(env))
    await entered.wait()
    try:
        with pytest.raises(CommitOutcomeUnknown):
            await run(env)
    finally:
        release.set()
    result = await task
    assert result.current_view is not None and env.calls == ["dt", "sop"]


async def test_missing_owned_dependency_blocks_following_sop():
    env = installed()
    original = env.store.sources.receipt

    async def missing(identity):
        if identity.startswith("refresh-"):
            return None
        return await original(identity)
    env.store.sources.receipt = missing
    with pytest.raises(ValueError, match="lost its owning"):
        await run(env)
    assert env.calls == ["dt"]


async def test_failed_diagnostic_publication_preserves_original_cancellation():
    from incident_platform.persistence.dependency_refresh_records import RefreshInterrupted

    env = installed()
    env.failure.kind, env.failure.at = "cancel", 1
    original = env.store.append

    async def reject(previous, observation):
        if isinstance(observation, RefreshInterrupted):
            raise OSError("journal unavailable")
        return await original(previous, observation)
    env.store.append = reject
    with pytest.raises(asyncio.CancelledError) as caught:
        await run(env)
    assert "DEPENDENCY_REFRESH_INTERRUPTION_NOT_RECORDED" in caught.value.__notes__
    assert env.history.value.pending is not None and env.calls == ["dt"]


@pytest.mark.parametrize("family", ["profile", "plan", "event"])
@pytest.mark.parametrize("fault", ["missing-id", "missing-version", "future"])
async def test_new_wire_families_require_exact_explicit_identity(family, fault):
    env = installed()
    result = await run(env)
    record = {"profile": result.history.plan.profile, "plan": result.history.plan,
              "event": result.history.events[0]}[family]
    document = record.model_dump(mode="json")
    if fault == "future":
        document["schema_version"] = "2.0.0"
    else:
        document.pop("schema_id" if fault == "missing-id" else "schema_version")
    with pytest.raises(ValueError):
        type(record).model_validate(document)


async def test_current_permission_error_preserves_reservation_without_receipt(monkeypatch):
    env = installed()
    original = exact_bytes(env.objects["original-sop"].artifact)
    calls = []

    async def denied(identity, query):
        calls.append(identity)
        fresh = _environment(state=bind_incident_state(env.state.value))
        fresh.sources.state = env.state.value
        fresh.service._policy.authorize = lambda selected: None
        fresh.service.retrieve(query)
        pytest.fail("denied current permission produced a context")

    monkeypatch.setattr(env.store.sources, "observe_dt", denied)
    with pytest.raises(DtContextValidationError) as rejected:
        await run(env)
    assert [item.code for item in rejected.value.violations] == ["UNTRUSTED_DT_PERMISSION"]
    history = await env.store.history("refresh")
    assert history.pending is not None and not history.results
    assert history.interrupted and not history.completed
    assert history.events[-1].observation.failure == "source_error"
    assert await env.store.sources.receipt(history.pending.receipt_id) is None
    with pytest.raises(CommitOutcomeUnknown):
        await env.kernel.inspect("refresh")
    with pytest.raises(CommitOutcomeUnknown):
        await run(env)
    assert calls == [history.pending.receipt_id]
    assert exact_bytes(env.objects["original-sop"].artifact) == original
