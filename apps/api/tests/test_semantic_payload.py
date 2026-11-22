"""New producer payloads bind metadata, never repair old outputs or infer semantics."""

import json
from dataclasses import replace

import pytest
from full_output_fixtures import CurrentEvaluations, fixture
from pydantic import ValidationError
from semantic_payload_fixtures import payload_from_fixture
from test_common_output3 import Recorder, raw_setup

from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.experiments.payload_scope import freeze_payload_scope
from incident_platform.experiments.semantic_payload import bind_semantic_payload
from incident_platform.output.common_acceptance import assess_common_output
from incident_platform.output.common_context import CommonOutputContext, parse_common_output
from incident_platform.output.common_validator import CommonSources
from incident_platform.state.loader import parse_incident_state


@pytest.mark.parametrize("baseline", ["B1", "B2"])
async def test_only_runtime_metadata_is_bound_and_semantic_support_is_still_independent(baseline: str) -> None:
    _env, output, context, binding, assessor = raw_setup()
    state = None
    if baseline == "B2":
        value = fixture()
        output = value.output
        output.update(schema_version="3.0.0", raw_source_findings=[])
        context = CommonOutputContext(schema_id="output_acceptance_context", schema_version="1.0.0",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}), bundle=context.bundle)
        binding = replace(binding, sources=CommonSources(state_sources=value.sources,
            state_evaluation_owner=CurrentEvaluations(value)))
        state = parse_incident_state(value.state)
    scope = freeze_payload_scope(context, binding.sources, state)
    payload = payload_from_fixture(output)
    completed = bind_semantic_payload(json.dumps(payload), scope)
    assert completed == parse_common_output(output)
    assert assessor.calls == 0
    assessor.status = "uncertain"
    result = await assess_common_output(completed, context, binding=binding, recorder=Recorder(), retained_state=state)
    assert result.outcome == "human_handoff" and not result.is_accepted
    assert assessor.calls == 1
    assert completed.assessment.summary == payload["assessment"]["summary"]


@pytest.mark.parametrize("field", ["run_id", "incident_id", "basis"])
def test_model_supplied_runtime_metadata_is_rejected_not_overwritten(field: str) -> None:
    _env, output, context, binding, _assessor = raw_setup()
    scope = freeze_payload_scope(context, binding.sources, None)
    payload = payload_from_fixture(output)
    payload[field] = output[field]
    with pytest.raises(ValidationError):
        bind_semantic_payload(payload, scope)


@pytest.mark.parametrize("change", ["evidence", "step", "evaluation", "context", "omitted", "fences"])
def test_unknown_selectors_unevaluated_steps_and_invalid_syntax_are_not_repaired(change: str) -> None:
    _env, output, context, binding, _assessor = raw_setup()
    scope = freeze_payload_scope(context, binding.sources, None)
    payload = payload_from_fixture(output)
    action = payload["proposed_actions"][0]
    if change == "evidence":
        action["evidence_ids"] = ["other-incident-evidence"]
    elif change == "step":
        action["sop_refs"][0]["step_id"] = "transition-destination-not-evaluated"
    elif change == "evaluation":
        action["sop_refs"][0]["evaluation_id"] = "unknown"
    elif change == "context":
        action["digital_twin_refs"] = [{"context_id": "unknown", "entity_ids": [], "relation_ids": []}]
    elif change == "omitted":
        del payload["terminal"]
    candidate = "```json\n" + json.dumps(payload) + "\n```" if change == "fences" else payload
    with pytest.raises((ValueError, ValidationError, InvalidJsonError)):
        bind_semantic_payload(candidate, scope)


@pytest.mark.parametrize("missing", ["raw_evidence", "raw_sop", "raw_context", "hidden_state"])
def test_raw_payload_scope_requires_independent_owners_without_state(missing):
    from raw_source_fixtures import Environment
    from state_fixtures import initial_state

    env = Environment()
    reference = env.context()
    _env, _output, context, binding, _ = raw_setup(env)
    value = context.model_dump(mode="json")
    value["dt_contexts"] = [reference.model_dump(mode="json")]
    context = CommonOutputContext.model_validate(value)
    sources = binding.sources if missing == "hidden_state" else replace(binding.sources, **{missing: None})
    state = initial_state() if missing == "hidden_state" else None
    with pytest.raises(ValueError):
        freeze_payload_scope(context, sources, state)


@pytest.mark.parametrize("missing", ["state", "state_sources", "state_evaluation_owner", "evaluation_bytes", "evaluation_identity"])
def test_state_payload_scope_requires_original_independent_evaluation(missing):
    value = fixture()
    _, _, raw_context, _binding, _ = raw_setup()
    context = CommonOutputContext(schema_id="output_acceptance_context", schema_version="1.0.0",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}), bundle=raw_context.bundle)
    owner = CurrentEvaluations(value)
    sources = CommonSources(state_sources=value.sources, state_evaluation_owner=owner)
    state = parse_incident_state(value.state)
    if missing == "state":
        state = None
    elif missing in ("state_sources", "state_evaluation_owner"):
        sources = replace(sources, **{missing: None})
    else:
        original = owner.load

        def changed(reference):
            raw = original(reference)
            if missing == "evaluation_bytes":
                return None
            document = json.loads(raw)
            document["evaluation_id"] = "other-owned-evaluation"
            return json.dumps(document).encode()

        owner.load = changed
    with pytest.raises(ValueError):
        freeze_payload_scope(context, sources, state)


@pytest.mark.parametrize("fault", ["duplicate_steps", "unavailable_evaluation", "nonobject"])
def test_semantic_mapping_rejects_ambiguous_or_unavailable_expansion_catalogues(fault):
    _environment, output, context, binding, _ = raw_setup()
    scope = freeze_payload_scope(context, binding.sources, None)
    payload = payload_from_fixture(output)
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


@pytest.mark.parametrize("fault", [None, "missing_owner", "stale_context"])
def test_state_payload_dt_scope_requires_actual_current_basis_context(fault):
    from test_sop_dt_adapter import Environment

    value = fixture()
    environment = Environment()
    reference = environment.context(value.state)
    _, _, raw_context, _, _ = raw_setup()
    context = CommonOutputContext(schema_id="output_acceptance_context", schema_version="1.0.0",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested", "dt_contexts"}),
        dt_contexts=(reference,), bundle=raw_context.bundle)
    sources = CommonSources(state_sources=value.sources, state_evaluation_owner=CurrentEvaluations(value),
        state_context=None if fault == "missing_owner" else environment.service)
    if fault == "stale_context":
        original = environment.service.verify_retained
        def stale(ref):
            result = original(ref)
            return result.model_copy(update={"query": result.query.model_copy(update={"state":
                result.query.state.model_copy(update={"state_version": result.query.state.state_version + 1})})})
        environment.service.verify_retained = stale
    if fault is None:
        scope = freeze_payload_scope(context, sources, parse_incident_state(value.state))
        assert scope.context.dt_contexts == (reference,)
    else:
        with pytest.raises(ValueError, match="context owner|not fresh"):
            freeze_payload_scope(context, sources, parse_incident_state(value.state))


@pytest.mark.parametrize("source", ["context", "evaluation"])
def test_raw_payload_expansion_rejects_owner_returning_a_different_complete_scope(source):
    environment, _, context, binding, _ = raw_setup()
    reference = environment.context()
    context = context.model_copy(update={"dt_contexts": (reference,)})
    owner = environment.contexts if source == "context" else environment.service
    original = owner.verify_retained
    def changed(ref):
        artifact = original(ref)
        field = "request" if source == "context" else "selection"
        selection = getattr(artifact, field)
        altered_scope = selection.scope.model_copy(update={"selection": selection.scope.selection.model_copy(update={"selection_id": "another-complete-selection"})})
        return artifact.model_copy(update={field: selection.model_copy(update={"scope": altered_scope})})
    owner.verify_retained = changed
    with pytest.raises(ValueError, match="differs from .*pre-call selection"):
        freeze_payload_scope(context, binding.sources, None)
