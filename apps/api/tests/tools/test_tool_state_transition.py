"""Check how tool replies can change incident state and source counts."""

import pytest
from incident_state_test_data import delta
from sop_evaluation_test_setup import setup

from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.persistence.tool_commands import apply_tool_state_change, source_changes
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import (
    INCREMENT_ROUTING_COUNTER,
    RETRIEVAL_COUNTER,
    IncrementRoutingCounter,
)
from incident_platform.state.loader import parse_incident_state


def test_success_and_genuine_noop_each_increment_one_without_relabeling_source() -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    for ordinal in range(2):
        before = bind_incident_state(state)
        inp = selection.model_dump(mode="json")
        inp["state"] = before.model_dump(mode="json")
        observed = evaluate_sop(f"observed-{ordinal}", EvaluationInput.model_validate(inp),
                                saved_state=state, source_reader=sources)
        changes = source_changes(state, observed, "sop_applicability")
        assert bool(changes) == (ordinal == 0)
        command = delta(state.state_version, [c.model_dump(mode="json") for c in (
            *changes, IncrementRoutingCounter(op=INCREMENT_ROUTING_COUNTER, counter=RETRIEVAL_COUNTER))])
        state = apply_tool_state_change(state, command, observed, "sop_applicability",
                                      reader=sources, context_service=None)
        assert state.routing_metadata.retrieval_count == ordinal + 1
        assert observed.input.state == before
        assert observed.input.state != bind_incident_state(state)


@pytest.mark.parametrize("counters", [0, 2])
def test_source_counts_reject_missing_or_repeated_reads(counters: int) -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, saved_state=state, source_reader=sources)
    changes = source_changes(state, observed, "sop_applicability")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}] * counters)
    with pytest.raises(ValueError, match="exact source changes and one retrieval"):
        apply_tool_state_change(state, command, observed, "sop_applicability",
                               reader=sources, context_service=None)


@pytest.mark.parametrize("operation", ["sop_missing", "sop_applicability"])
def test_unknown_source_findings_remain_unknown_with_true_retrieval_count(operation: str) -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, saved_state=state, source_reader=sources)
    changes = source_changes(state, observed, operation)
    command = delta(0, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    after = apply_tool_state_change(state, command, observed, operation,
                                  reader=sources, context_service=None)
    assert after.routing_metadata.retrieval_count == 1
    if operation == "sop_missing":
        assert after.mandatory_missing_information
    else:
        assert all(s.applicability == SOP_APPLICABILITY_UNKNOWN for s in after.sop_applicability)


def test_source_application_requires_reader_current_basis_and_matching_family() -> None:
    from incident_platform.state.transition import apply_state_delta

    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, saved_state=state, source_reader=sources)
    command = delta(0, [{"op": "increment_routing_counter", "counter": "retrieval"}])
    with pytest.raises(ValueError, match="installed SOP sources"):
        apply_tool_state_change(state, command, observed, "sop_applicability", reader=None, context_service=None)
    with pytest.raises(ValueError, match="different incident state"):
        apply_tool_state_change(apply_state_delta(state, command), command, observed,
                               "sop_applicability", reader=sources, context_service=None)
    with pytest.raises(ValueError, match="SOP operation"):
        source_changes(state, observed, "dt_context")


def test_dt_success_noop_and_permission_revocation_require_actual_service() -> None:
    from incident_state_test_data import initial_state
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
        env.sources.save_context(observed)
        changes = source_changes(state, observed, "dt_context")
        assert bool(changes) == (ordinal == 0)
        command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
            {"op": "increment_routing_counter", "counter": "retrieval"}])
        with pytest.raises(ValueError, match="Digital Twin reader and access check"):
            apply_tool_state_change(state, command, observed, "dt_context", reader=None, context_service=None)
        with pytest.raises(ValueError, match="Use a Digital Twin operation to save a Digital Twin result"):
            source_changes(state, observed, "sop_missing")
        env.policy.current_denied = True
        with pytest.raises(DtContextValidationError):
            apply_tool_state_change(state, command, observed, "dt_context", reader=None, context_service=env.service)
        env.policy.current_denied = False
        state = apply_tool_state_change(state, command, observed, "dt_context", reader=None, context_service=env.service)
        assert state.routing_metadata.retrieval_count == ordinal + 1


def test_source_callback_cannot_mutate_caller_delta_to_add_extra_counter() -> None:
    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, saved_state=state, source_reader=sources)
    changes = source_changes(state, observed, "sop_applicability")
    command = delta(0, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    original = sources.sop_json

    def mutate(reference):
        object.__setattr__(command, "changes", (*command.changes, command.changes[-1]))
        return original(reference)

    sources.sop_json = mutate
    after = apply_tool_state_change(state, command, observed, "sop_applicability",
                                  reader=sources, context_service=None)
    assert after.routing_metadata.retrieval_count == 1


@pytest.mark.parametrize("fault", [None, "wrong-source", "wrong-basis", "wrong-operation", "wrong-count", "wrong-after"])
def test_historical_receipt_consistency_requires_complete_original_transition(fault: str | None) -> None:
    from dataclasses import replace

    from incident_platform.persistence import PersistenceError
    from incident_platform.persistence.associations import artifact_identity
    from incident_platform.persistence.observation_records import SourceObservationReceipt
    from incident_platform.persistence.records import StateCommitReceipt
    from incident_platform.persistence.tool_commands import (
        _check_saved_tool_result,
        tool_change_cause,
    )
    from incident_platform.state.delta import parse_state_delta

    sources, document, selection = setup([])
    state = parse_incident_state(document)
    observed = evaluate_sop("observed", selection, saved_state=state, source_reader=sources)
    _, ref, basis = artifact_identity(observed)
    production = SourceObservationReceipt("source-read", basis, ref, observed, b"unit-observation")
    changes = source_changes(state, observed, "sop_applicability")
    value = delta(0, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}]).model_dump(mode="json")
    value["cause"] = tool_change_cause("source-read", "sop_applicability")
    command = parse_state_delta(value)
    after = apply_tool_state_change(state, command, observed, "sop_applicability",
                                  reader=sources, context_service=None)
    receipt = StateCommitReceipt("commit", basis, bind_incident_state(after), command)
    audit = observed
    if fault == "wrong-source":
        audit = evaluate_sop("other", selection, saved_state=state, source_reader=sources)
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
        result = _check_saved_tool_result(receipt, audit, production, state, after)
        assert result.receipt == receipt and result.production == production
    else:
        with pytest.raises(PersistenceError):
            _check_saved_tool_result(receipt, audit, production, state, after)


@pytest.mark.parametrize("restriction", ["entities", "relations", "complete"])
def test_digital_twin_command_rejects_proof_outside_current_access(restriction: str) -> None:
    from incident_state_test_data import initial_state
    from test_current_context_access import grant
    from test_digital_twin_context import _environment

    from incident_platform.digital_twin.context import DtContextValidationError

    state = initial_state()
    env = _environment(state=bind_incident_state(state))
    env.sources.state = state
    artifact = env.service.retrieve(env.query)
    reference = env.sources.save_context(artifact)
    changes = source_changes(state, artifact, "dt_context")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    changes = {"entities": {"permitted_entity_ids": ("asset-1",)},
               "relations": {"permitted_relation_ids": ()}, "complete": {"scope_complete": False}}
    env.policy.access = grant(env, **changes[restriction])
    assert env.service.check_saved_context(reference) == artifact  # historical inspection unchanged
    with pytest.raises(DtContextValidationError):
        apply_tool_state_change(state, command, artifact, "dt_context", reader=None, context_service=env.service)
    assert state.routing_metadata.retrieval_count == 0


@pytest.mark.parametrize("during_recompute", [None, False, True])
def test_sop_command_rechecks_context_access_after_loading_sources(
    during_recompute: bool | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_digital_twin_context import _access
    from test_sop_use_of_digital_twin import Environment, catalog, evaluate, sop

    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.digital_twin.context_model import (
        AccessScopeHashInput,
        TrustedAccessContext,
    )

    sources, state_doc, inp = setup([], sop=sop())
    state = parse_incident_state(state_doc)
    env = Environment()
    reference = env.context(state_doc)
    inp = catalog(inp, env, (reference,))
    artifact = evaluate(sources, state_doc, inp, env)
    saved = env.service.check_saved_context(reference)
    old = env.policy.by_query[saved.query.query_id]
    assert isinstance(old, TrustedAccessContext)
    value = old.model_dump(mode="json")
    value.pop("identity")
    value["scope_complete"] = False
    narrowed = _access(AccessScopeHashInput.model_validate(value), decision_id="new-incomplete")
    if during_recompute:
        original = sources.sop_json

        def callback(selector: object) -> object:
            result = original(selector)
            env.policy.by_query[saved.query.query_id] = narrowed
            return result

        monkeypatch.setattr(sources, "sop_json", callback)
    elif during_recompute is False:
        env.policy.by_query[saved.query.query_id] = narrowed
    changes = source_changes(state, artifact, "sop_applicability")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    if during_recompute is None:
        after = apply_tool_state_change(state, command, artifact, "sop_applicability",
                                      reader=sources, context_service=env.service)
        assert after.routing_metadata.retrieval_count == 1
        assert artifact.input.state == bind_incident_state(state)
        assert env.service.check_saved_context(reference) == saved
    else:
        with pytest.raises(DtContextValidationError):
            apply_tool_state_change(state, command, artifact, "sop_applicability",
                                   reader=sources, context_service=env.service)
    assert state.routing_metadata.retrieval_count == 0


def test_digital_twin_command_rejects_a_different_verified_result(monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_state_test_data import initial_state
    from test_digital_twin_context import _environment

    state = initial_state()
    env = _environment(state=bind_incident_state(state))
    env.sources.state = state
    original = env.service.retrieve(env.query)
    env.sources.save_context(original)
    monkeypatch.setattr(env.service, "_new_context_id", lambda: "different-map-context")
    alternative = env.service.retrieve(env.query)
    env.sources.save_context(alternative)
    assert alternative.context_id != original.context_id
    changes = source_changes(state, original, "dt_context")
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes] + [
        {"op": "increment_routing_counter", "counter": "retrieval"}])
    verify = env.service.check_current_context
    alternative_ref = env.sources.save_context(alternative)

    def substituted(reference):
        # Both contexts were genuinely produced and independently reverified;
        # returning a different production still cannot authorize this command.
        verify(reference)
        return verify(alternative_ref)

    monkeypatch.setattr(env.service, "check_current_context", substituted)
    with pytest.raises(ValueError, match="result differs from the checked context"):
        apply_tool_state_change(state, command, original, "dt_context",
                               reader=None, context_service=env.service)
    assert state.routing_metadata.retrieval_count == 0
