"""Pure owned-source/count invariants; these are not PostgreSQL durability tests."""

import pytest
from sop_engine_fixtures import setup
from state_fixtures import delta

from incident_platform.persistence.tool_commands import apply_owned_tool_delta, source_changes
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import IncrementRoutingCounter
from incident_platform.state.loader import parse_incident_state


def test_success_and_genuine_noop_each_increment_one_without_relabeling_source() -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    for ordinal in range(2):
        before = bind_incident_state(state)
        inp = selection.model_dump(mode="json")
        inp["state"] = before.model_dump(mode="json")
        observed = evaluate_sop(f"observed-{ordinal}", EvaluationInput.model_validate(inp),
                                retained_state=state, source_reader=sources)
        changes = source_changes(state, observed, "sop_applicability")
        assert bool(changes) == (ordinal == 0)
        command = delta(state.state_version, [c.model_dump(mode="json") for c in (
            *changes, IncrementRoutingCounter(op="increment_routing_counter", counter="retrieval"))])
        state = apply_owned_tool_delta(state, command, observed, "sop_applicability",
                                      reader=sources, context_service=None)
        assert state.routing_metadata.retrieval_count == ordinal + 1
        assert observed.input.state == before
        assert observed.input.state != bind_incident_state(state)


@pytest.mark.parametrize("counters", [0, 2])
def test_counter_omission_or_double_count_rejected(counters: int) -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, retained_state=state, source_reader=sources)
    changes = source_changes(state, observed, "sop_applicability")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}] * counters)
    with pytest.raises(ValueError, match="exact source changes and one retrieval"):
        apply_owned_tool_delta(state, command, observed, "sop_applicability",
                               reader=sources, context_service=None)


@pytest.mark.parametrize("operation", ["sop_missing", "sop_applicability"])
def test_unknown_source_findings_remain_unknown_with_true_retrieval_count(operation: str) -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, retained_state=state, source_reader=sources)
    changes = source_changes(state, observed, operation)
    command = delta(0, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    after = apply_owned_tool_delta(state, command, observed, operation,
                                  reader=sources, context_service=None)
    assert after.routing_metadata.retrieval_count == 1
    if operation == "sop_missing":
        assert after.mandatory_missing_information
    else:
        assert all(s.applicability == "unknown" for s in after.sop_applicability)


def test_missing_owner_stale_basis_or_wrong_family_cannot_accept() -> None:
    from incident_platform.state.transition import apply_state_delta

    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, retained_state=state, source_reader=sources)
    command = delta(0, [{"op": "increment_routing_counter", "counter": "retrieval"}])
    with pytest.raises(ValueError, match="installed SOP sources"):
        apply_owned_tool_delta(state, command, observed, "sop_applicability", reader=None, context_service=None)
    with pytest.raises(ValueError, match="another State"):
        apply_owned_tool_delta(apply_state_delta(state, command), command, observed,
                               "sop_applicability", reader=sources, context_service=None)
    with pytest.raises(ValueError, match="SOP operation"):
        source_changes(state, observed, "dt_context")


def test_dt_success_noop_and_permission_revocation_require_actual_service() -> None:
    from state_fixtures import initial_state
    from test_digital_twin_context import _environment

    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.digital_twin.context_model import ContextQuery

    state = initial_state()
    for ordinal in range(2):
        env = _environment(state=bind_incident_state(state))
        env.sources.state = state
        selected = env.query.model_dump(mode="json")
        selected["state"] = bind_incident_state(state).model_dump(mode="json")
        observed = env.service.retrieve(ContextQuery.model_validate(selected))
        env.sources.retain(observed)
        changes = source_changes(state, observed, "dt_context")
        assert bool(changes) == (ordinal == 0)
        command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
            {"op": "increment_routing_counter", "counter": "retrieval"}])
        with pytest.raises(ValueError, match="permission owner"):
            apply_owned_tool_delta(state, command, observed, "dt_context", reader=None, context_service=None)
        with pytest.raises(ValueError, match="DT operation"):
            source_changes(state, observed, "sop_missing")
        env.policy.current_denied = True
        with pytest.raises(DtContextValidationError):
            apply_owned_tool_delta(state, command, observed, "dt_context", reader=None, context_service=env.service)
        env.policy.current_denied = False
        state = apply_owned_tool_delta(state, command, observed, "dt_context", reader=None, context_service=env.service)
        assert state.routing_metadata.retrieval_count == ordinal + 1


def test_source_callback_cannot_mutate_caller_delta_to_add_extra_counter() -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, retained_state=state, source_reader=sources)
    changes = source_changes(state, observed, "sop_applicability")
    command = delta(0, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    original = sources.sop_json

    def mutate(reference):
        object.__setattr__(command, "changes", (*command.changes, command.changes[-1]))
        return original(reference)

    sources.sop_json = mutate
    after = apply_owned_tool_delta(state, command, observed, "sop_applicability",
                                  reader=sources, context_service=None)
    assert after.routing_metadata.retrieval_count == 1


@pytest.mark.parametrize("fault", [None, "wrong-source", "wrong-basis", "wrong-operation", "wrong-count", "wrong-after"])
def test_historical_receipt_consistency_requires_complete_original_transition(fault: str | None) -> None:
    from dataclasses import replace

    from incident_platform.persistence import PersistenceError
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.persistence.observation_records import SourceObservationReceipt
    from incident_platform.persistence.records import StateCommitReceipt
    from incident_platform.persistence.tool_commands import _check_owned_commit, owned_tool_cause
    from incident_platform.state.delta import parse_state_delta

    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, retained_state=state, source_reader=sources)
    _, ref, basis = artifact_identity(observed)
    production = SourceObservationReceipt("owned", basis, ref, observed, b"unit-observation")
    changes = source_changes(state, observed, "sop_applicability")
    value = delta(0, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}]).model_dump(mode="json")
    value["cause"] = owned_tool_cause("owned", "sop_applicability")
    command = parse_state_delta(value)
    after = apply_owned_tool_delta(state, command, observed, "sop_applicability",
                                  reader=sources, context_service=None)
    receipt = StateCommitReceipt("commit", basis, bind_incident_state(after), command)
    audit = observed
    if fault == "wrong-source":
        audit = evaluate_sop("other", selection, retained_state=state, source_reader=sources)
    elif fault == "wrong-basis":
        production = replace(production, basis=bind_incident_state(after))
    elif fault == "wrong-operation":
        value["cause"] = "Not the actual source operation"
        receipt = replace(receipt, delta=parse_state_delta(value))
    elif fault == "wrong-count":
        value["changes"].pop()
        receipt = replace(receipt, delta=parse_state_delta(value))
    elif fault == "wrong-after":
        after = state
    if fault is None:
        result = _check_owned_commit(receipt, audit, production, state, after)
        assert result.receipt == receipt and result.production == production
    else:
        with pytest.raises(PersistenceError):
            _check_owned_commit(receipt, audit, production, state, after)


@pytest.mark.parametrize("restriction", ["entities", "relations", "complete"])
def test_owned_dt_command_cannot_consume_historically_broad_currently_narrow_proof(restriction: str) -> None:
    from state_fixtures import initial_state
    from test_current_context_proof import grant
    from test_digital_twin_context import _environment

    from incident_platform.digital_twin.context import DtContextValidationError

    state = initial_state()
    env = _environment(state=bind_incident_state(state))
    env.sources.state = state
    artifact = env.service.retrieve(env.query)
    reference = env.sources.retain(artifact)
    changes = source_changes(state, artifact, "dt_context")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    changes = {"entities": {"permitted_entity_ids": ("asset-1",)},
               "relations": {"permitted_relation_ids": ()}, "complete": {"scope_complete": False}}
    env.policy.access = grant(env, **changes[restriction])
    assert env.service.verify_retained(reference) == artifact  # historical inspection unchanged
    with pytest.raises(DtContextValidationError):
        apply_owned_tool_delta(state, command, artifact, "dt_context", reader=None, context_service=env.service)
    assert state.routing_metadata.retrieval_count == 0


@pytest.mark.parametrize("during_recompute", [None, False, True])
def test_owned_sop_command_checks_context_scope_before_and_after_source_callbacks(
    during_recompute: bool | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_digital_twin_context import _access
    from test_sop_dt_adapter import Environment, catalog, evaluate, sop

    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.digital_twin.context_model import (
        AccessScopeProjection,
        TrustedAccessContext,
    )

    sources, state_doc, inp = setup([], sop=sop())
    state = parse_incident_state(state_doc)
    env = Environment()
    reference = env.context(state_doc)
    inp = catalog(inp, env, (reference,))
    artifact = evaluate(sources, state_doc, inp, env)
    retained = env.service.verify_retained(reference)
    old = env.policy.by_query[retained.query.query_id]
    assert isinstance(old, TrustedAccessContext)
    value = old.model_dump(mode="json")
    value.pop("identity")
    value["scope_complete"] = False
    narrowed = _access(AccessScopeProjection.model_validate(value), decision_id="new-incomplete")
    if during_recompute:
        original = sources.sop_json

        def callback(selector: object) -> object:
            result = original(selector)
            env.policy.by_query[retained.query.query_id] = narrowed
            return result

        monkeypatch.setattr(sources, "sop_json", callback)
    elif during_recompute is False:
        env.policy.by_query[retained.query.query_id] = narrowed
    changes = source_changes(state, artifact, "sop_applicability")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    if during_recompute is None:
        after = apply_owned_tool_delta(state, command, artifact, "sop_applicability",
                                      reader=sources, context_service=env.service)
        assert after.routing_metadata.retrieval_count == 1
        assert artifact.input.state == bind_incident_state(state)
        assert env.service.verify_retained(reference) == retained
    else:
        with pytest.raises(DtContextValidationError):
            apply_owned_tool_delta(state, command, artifact, "sop_applicability",
                                   reader=sources, context_service=env.service)
    assert state.routing_metadata.retrieval_count == 0


def test_owned_dt_command_rejects_different_independently_returned_production(monkeypatch: pytest.MonkeyPatch) -> None:
    from state_fixtures import initial_state
    from test_digital_twin_context import _environment

    state = initial_state()
    env = _environment(state=bind_incident_state(state))
    env.sources.state = state
    original = env.service.retrieve(env.query)
    env.sources.retain(original)
    monkeypatch.setattr(env.service, "_new_context_id", lambda: "different-owned-production")
    alternative = env.service.retrieve(env.query)
    env.sources.retain(alternative)
    assert alternative.context_id != original.context_id
    changes = source_changes(state, original, "dt_context")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    verify = env.service.verify_retained_current
    alternative_ref = env.sources.retain(alternative)

    def substituted(reference):
        # Both contexts were genuinely produced and independently reverified;
        # returning a different production still cannot authorize this command.
        verify(reference)
        return verify(alternative_ref)

    monkeypatch.setattr(env.service, "verify_retained_current", substituted)
    with pytest.raises(ValueError, match="production differs from independently verified context"):
        apply_owned_tool_delta(state, command, original, "dt_context",
                               reader=None, context_service=env.service)
    assert state.routing_metadata.retrieval_count == 0
