"""New producer payloads bind metadata, never repair old outputs or infer semantics."""

import json
from dataclasses import replace

import pytest
from model_reply_test_data import make_model_reply
from output_test_data import CurrentEvaluations, make_test_output
from pydantic import ValidationError
from test_shared_output_acceptance import Recorder, raw_setup

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.incident_reply import (
    ADD_INCIDENT_DETAILS_TO_REPLY,
    HUMAN_HANDOFF,
)
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.output.check_output_references import CommonSources
from incident_platform.output.payload_scope import check_payload_scope
from incident_platform.output.reference_acceptance import assess_common_output
from incident_platform.output.reference_output_context import (
    CommonOutputContext,
    parse_common_output,
)
from incident_platform.output.semantic_payload import PayloadAdaptation, bind_semantic_payload
from incident_platform.state.loader import parse_incident_state


@pytest.mark.parametrize("baseline", [B1, B2])
async def test_request_links_runtime_data_and_leaves_claim_checks_independent(baseline: str) -> None:
    _env, output, context, binding, assessor = raw_setup()
    state = None
    if baseline == B2:
        value = make_test_output()
        output = value.output
        output.update(schema_id="output_with_context", raw_source_findings=[])
        context = CommonOutputContext(schema_id="output_context",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}), bundle=context.bundle)
        binding = replace(binding, sources=CommonSources(state_sources=value.sources,
            state_evaluation_reader=CurrentEvaluations(value)))
        state = parse_incident_state(value.state)
    scope = check_payload_scope(context, binding.sources, state)
    payload = make_model_reply(output)
    model_reply = json.dumps(payload)
    completed = bind_semantic_payload(model_reply, scope)
    assert completed == parse_common_output(output)
    record = PayloadAdaptation(
        schema_id="semantic_payload_adaptation",
        reply_rule=ADD_INCIDENT_DETAILS_TO_REPLY, scope=scope, raw_payload=model_reply, output=completed, error=None,
    )
    body = record.model_dump_json()
    assert PayloadAdaptation.model_validate_json(body).model_dump_json() == body
    assert record.output == completed
    assert assessor.calls == 0
    assessor.status = "uncertain"
    result = await assess_common_output(completed, context, binding=binding, recorder=Recorder(), saved_state=state)
    assert result.outcome == HUMAN_HANDOFF and not result.is_accepted
    assert assessor.calls == 1
    assert completed.assessment.summary == payload["assessment"]["summary"]


@pytest.mark.parametrize("field", ["run_id", "incident_id", "basis"])
def test_model_supplied_runtime_metadata_is_rejected_not_overwritten(field: str) -> None:
    _env, output, context, binding, _assessor = raw_setup()
    scope = check_payload_scope(context, binding.sources, None)
    payload = make_model_reply(output)
    payload[field] = output[field]
    with pytest.raises(ValidationError):
        bind_semantic_payload(payload, scope)


@pytest.mark.parametrize("change", ["evidence", "step", "evaluation", "truncated_evaluation", "context", "absent", "fences"])
def test_unknown_selectors_unevaluated_steps_and_invalid_syntax_are_not_repaired(change: str) -> None:
    _env, output, context, binding, _assessor = raw_setup()
    scope = check_payload_scope(context, binding.sources, None)
    payload = make_model_reply(output)
    action = payload["proposed_actions"][0]
    if change == "evidence":
        action["evidence_ids"] = ["other-incident-evidence"]
    elif change == "step":
        action["sop_refs"][0]["step_id"] = "transition-destination-not-evaluated"
    elif change == "evaluation":
        action["sop_refs"][0]["evaluation_id"] = "unknown"
    elif change == "truncated_evaluation":
        action["sop_refs"][0]["evaluation_id"] = action["sop_refs"][0]["evaluation_id"][:-1]
    elif change == "context":
        action["digital_twin_refs"] = [{"context_id": "unknown", "entity_ids": [], "relation_ids": []}]
    elif change == "absent":
        del payload["outcome"]
    candidate = "```json\n" + json.dumps(payload) + "\n```" if change == "fences" else payload
    with pytest.raises((ValueError, ValidationError, InvalidJsonError)):
        bind_semantic_payload(candidate, scope)


@pytest.mark.parametrize("missing", ["raw_evidence", "raw_sop", "raw_context", "hidden_state"])
def test_raw_payload_scope_requires_separate_readers_and_no_state(missing):
    from incident_state_test_data import initial_state
    from raw_evidence_source_setup import Environment

    env = Environment()
    reference = env.context()
    _env, _output, context, binding, _ = raw_setup(env)
    value = context.model_dump(mode="json")
    value["dt_contexts"] = [reference.model_dump(mode="json")]
    context = CommonOutputContext.model_validate(value)
    sources = binding.sources if missing == "hidden_state" else replace(binding.sources, **{missing: None})
    state = initial_state() if missing == "hidden_state" else None
    with pytest.raises(ValueError):
        check_payload_scope(context, sources, state)


@pytest.mark.parametrize("missing", ["state", "state_sources", "state_evaluation_reader", "evaluation_bytes", "evaluation_identity"])
def test_state_payload_scope_requires_original_independent_evaluation(missing):
    value = make_test_output()
    _, _, raw_context, _binding, _ = raw_setup()
    context = CommonOutputContext(schema_id="output_context",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}), bundle=raw_context.bundle)
    source_reader = CurrentEvaluations(value)
    sources = CommonSources(state_sources=value.sources, state_evaluation_reader=source_reader)
    state = parse_incident_state(value.state)
    if missing == "state":
        state = None
    elif missing in ("state_sources", "state_evaluation_reader"):
        sources = replace(sources, **{missing: None})
    else:
        original = source_reader.load

        def changed(reference):
            raw = original(reference)
            if missing == "evaluation_bytes":
                return None
            document = json.loads(raw)
            document["evaluation_id"] = "another-source-evaluation"
            return json.dumps(document).encode()

        source_reader.load = changed
    with pytest.raises(ValueError):
        check_payload_scope(context, sources, state)


@pytest.mark.parametrize("fault", ["duplicate_steps", "unavailable_evaluation", "nonobject"])
def test_semantic_mapping_rejects_ambiguous_or_unavailable_expansion_catalogues(fault):
    _environment, output, context, binding, _ = raw_setup()
    scope = check_payload_scope(context, binding.sources, None)
    payload = make_model_reply(output)
    if fault == "duplicate_steps":
        scope = scope.model_copy(update={"sop_steps": (*scope.sop_steps, scope.sop_steps[0])})
    elif fault == "unavailable_evaluation":
        step = scope.sop_steps[0]
        step = step.model_copy(update={"evaluation": step.evaluation.model_copy(update={"evaluation_id": "not-selected"})})
        scope = scope.model_copy(update={"sop_steps": (step,)})
    else:
        payload = []
    with pytest.raises((ValueError, TypeError)):
        bind_semantic_payload(payload, scope)


@pytest.mark.parametrize("fault", [None, "reader_missing", "old_context"])
def test_state_reply_requires_context_for_current_state(fault):
    from test_sop_use_of_digital_twin import Environment

    value = make_test_output()
    environment = Environment()
    reference = environment.context(value.state)
    _, _, raw_context, _, _ = raw_setup()
    context = CommonOutputContext(schema_id="output_context",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested", "dt_contexts"}),
        dt_contexts=(reference,), bundle=raw_context.bundle)
    sources = CommonSources(state_sources=value.sources, state_evaluation_reader=CurrentEvaluations(value),
        state_context=None if fault == "reader_missing" else environment.service)
    if fault == "old_context":
        original = environment.service.check_saved_context
        def stale(ref):
            result = original(ref)
            return result.model_copy(update={"query": result.query.model_copy(update={"state":
                result.query.state.model_copy(update={"state_version": result.query.state.state_version + 1})})})
        environment.service.check_saved_context = stale
    if fault is None:
        scope = check_payload_scope(context, sources, parse_incident_state(value.state))
        assert scope.context.dt_contexts == (reference,)
    else:
        expected = "context reader is unavailable" if fault == "reader_missing" else "context is out of date"
        with pytest.raises(ValueError, match=expected):
            check_payload_scope(context, sources, parse_incident_state(value.state))


@pytest.mark.parametrize("source", ["context", "evaluation"])
def test_raw_payload_expansion_rejects_a_changed_scope_from_the_reader(source):
    environment, _, context, binding, _ = raw_setup()
    reference = environment.context()
    context = context.model_copy(update={"dt_contexts": (reference,)})
    source_reader = environment.contexts if source == "context" else environment.service
    original = source_reader.check_saved_context
    def changed(ref):
        artifact = original(ref)
        field = "request" if source == "context" else "selection"
        selection = getattr(artifact, field)
        altered_scope = selection.scope.model_copy(update={"selection": selection.scope.selection.model_copy(update={"selection_id": "another-complete-selection"})})
        return artifact.model_copy(update={field: selection.model_copy(update={"scope": altered_scope})})
    source_reader.check_saved_context = changed
    with pytest.raises(ValueError, match="differs from .*pre-call selection"):
        check_payload_scope(context, binding.sources, None)


def test_selected_evidence_scope_rejects_report_outside_request_and_keeps_procedure_sources():
    from types import SimpleNamespace

    from incident_platform.persistence.roles.five_role_producer import _build_fixed_scope
    from incident_platform.persistence.roles.five_role_records import FiveRoleProfile

    value = make_test_output()
    _, _, context, _, _ = raw_setup()
    state = parse_incident_state(value.state)
    evidence = { (ref.run_id, ref.evidence_id): value.sources.evidence_json(ref) for ref in state.evidence_refs }
    # The actual records remain available to source checks; only selectable citations change.
    from incident_platform.evidence.loader import parse_evidence
    evidence = {key: parse_evidence(json.loads(record)) for key, record in evidence.items()}
    session = SimpleNamespace(current_state=state, stored_evidence=evidence,
        source_reader=value.sources, evaluation_reader=CurrentEvaluations(value), context_service=None)
    history = SimpleNamespace(execution=SimpleNamespace(profile=FiveRoleProfile.model_construct(acceptance=context.bundle)),
        provider_calls=0, acceptance=None)
    material = SimpleNamespace(selection=SimpleNamespace(evaluations=value.context.sop_evaluations, contexts=()))
    payload = make_model_reply({**value.output, "schema_id": "output_with_context", "raw_source_findings": []})
    rejected_id = payload["proposed_actions"][0]["evidence_ids"][0]
    scope = _build_fixed_scope(history, session, material,
        can_cite_evidence=lambda record: record.evidence_id != rejected_id)
    assert scope.sop_steps
    assert rejected_id not in {ref.evidence_id for ref in scope.context.evidence_sources}
    assert rejected_id in {ref.evidence_id for ref in state.evidence_refs}
    with pytest.raises(ValueError, match="unavailable source identity"):
        bind_semantic_payload(payload, scope)
