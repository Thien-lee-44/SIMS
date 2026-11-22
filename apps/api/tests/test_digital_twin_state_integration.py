"""Retained DT verification -> explicit G_k delta -> unchanged replay/hash."""

import pytest
from sop_evaluation_fixtures import fixture_state_document
from state_fixtures import Doc, delta  # Reuse the repository heterogeneous boundary fixture alias.
from test_digital_twin_context import Environment, _environment
from test_digital_twin_snapshot import _document, _entities, _entity, _relation, _relations

from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.state_integration import apply_dt_context_delta
from incident_platform.state import (
    IncidentStateValidationError,
    StateTransitionError,
    StateVersionConflictError,
    hash_incident_state,
    parse_incident_state,
    replay_state_deltas,
)
from incident_platform.state.binding import bind_incident_state


def change(context: DtContext) -> Doc:
    return {"op": "set_digital_twin_context", "digital_twin_context": {
        "dt_snapshot_id": context.query.snapshot.dt_snapshot_id,
        "dt_snapshot_version": context.query.snapshot.dt_snapshot_version,
        "entity_ids": [entity.entity_id for entity in context.entities],
        "relation_ids": [relation.relation_id for relation in context.relations],
        "resolution_status": context.resolution_status,
    }}


def retained(env: Environment) -> DtContext:
    context = env.service.retrieve(env.query)
    env.sources.retain(context)
    return context


@pytest.mark.parametrize("as_of,status", [
    ("2026-10-24T03:00:00Z", "resolved"),
    ("2026-10-24T03:00:01.000001Z", "stale"),
    ("2026-10-24T02:59:59.999999Z", "unresolved"),
])
def test_record_exact_status_and_provenance_with_replay_parity(as_of: str, status: str) -> None:
    env = _environment(as_of=as_of)
    context = retained(env)
    state = parse_incident_state(env.sources.state)
    before = hash_incident_state(state)
    selected = change(context)
    selected["digital_twin_context"]["entity_ids"].reverse()
    selected["digital_twin_context"]["relation_ids"].reverse()
    command = delta(0, [selected], created_at=context.retrieved_at)
    reference = env.sources.retain(context)
    result = apply_dt_context_delta(state, command, reference, context_service=env.service)
    stored = result.state.digital_twin_context_refs[0]
    assert stored.resolution_status == status
    assert stored.dt_snapshot_version == context.query.snapshot.dt_snapshot_version
    assert result.context == context and result.context_ref == reference
    assert result.context.query.as_of == env.query.as_of
    assert result.context.snapshot_data_as_of == env.snapshot.data_as_of
    assert result.context.permission == context.permission
    assert result.context.entities == context.entities
    assert hash_incident_state(state) == before and not state.digital_twin_context_refs
    assert replay_state_deltas(state, [result.delta]).state_hash == hash_incident_state(result.state)


def test_ambiguous_consulted_context_preserves_open_uncertainty() -> None:
    document = _document()
    _entities(document).append(_entity("room-2", "room"))
    _relations(document).append(_relation("second-location", "located_in", "asset-1", "room-2"))
    state_doc = fixture_state_document()
    state_doc["mandatory_missing_information"] = [{
        "missing_information_id": "open-location", "question": "Where is the asset?",
        "required_by": "Synthetic requirement.", "candidate_source_or_tool_ids": [],
    }]
    env = _environment(document, state=bind_incident_state(state_doc))
    env.sources.state = state_doc
    context = retained(env)
    assert context.resolution_status == "ambiguous"
    state = parse_incident_state(state_doc)
    result = apply_dt_context_delta(
        state, delta(0, [change(context)]), env.sources.retain(context), context_service=env.service,
    )
    assert result.state.digital_twin_context_refs[0].resolution_status == "ambiguous"
    assert result.state.mandatory_missing_information == state.mandatory_missing_information
    assert result.state.recommendation_verification is None


@pytest.mark.parametrize("field,value", [
    ("dt_snapshot_id", "different"), ("dt_snapshot_version", "different"),
    ("entity_ids", ["different"]), ("relation_ids", ["different"]),
    ("resolution_status", "unresolved"),
])
def test_unverified_or_relabelled_mapping_rejects_without_state_mutation(field: str, value: object) -> None:
    env = _environment()
    context = retained(env)
    state = parse_incident_state(env.sources.state)
    before = hash_incident_state(state)
    selected = change(context)
    selected["digital_twin_context"][field] = value
    with pytest.raises(DtContextValidationError) as error:
        apply_dt_context_delta(
            state, delta(0, [selected]), env.sources.retain(context), context_service=env.service,
        )
    assert error.value.violations[0].code == "DT_RESULT_MISMATCH"
    assert error.value.violations[0].loc == ("delta", "changes", 0, "digital_twin_context")
    assert hash_incident_state(state) == before


@pytest.mark.parametrize("extra", [False, True])
def test_unrelated_or_additional_changes_reject(extra: bool) -> None:
    env = _environment()
    context = retained(env)
    state = parse_incident_state(env.sources.state)
    changes = [change(context), change(context)] if extra else [{"op": "replace_current_plan", "current_plan": []}]
    with pytest.raises(DtContextValidationError) as error:
        apply_dt_context_delta(
            state, delta(0, changes), env.sources.retain(context), context_service=env.service,
        )
    assert error.value.violations[0].loc == ("delta", "changes")


@pytest.mark.parametrize("field,value", [
    ("run_id", "other-run"), ("incident_id", "other-incident"), ("state_version", 1),
])
def test_retained_context_cannot_be_transplanted_to_another_state(field: str, value: object) -> None:
    env = _environment()
    context = retained(env)
    state_doc = fixture_state_document()
    state_doc[field] = value
    if field == "run_id":
        for evidence in state_doc["evidence_refs"]:
            evidence["run_id"] = value
    state = parse_incident_state(state_doc)
    with pytest.raises(IncidentStateValidationError):
        apply_dt_context_delta(
            state, delta(0, [change(context)]), env.sources.retain(context), context_service=env.service,
        )


@pytest.mark.parametrize("kind", ["stale", "wrong-run"])
def test_ordinary_delta_scope_and_version_errors_remain_authoritative(kind: str) -> None:
    env = _environment()
    context = retained(env)
    state = parse_incident_state(env.sources.state)
    command = delta(1, [change(context)]) if kind == "stale" else delta(
        0, [change(context)], run_id="other-run",
    )
    with pytest.raises((StateVersionConflictError, StateTransitionError)):
        apply_dt_context_delta(
            state, command, env.sources.retain(context), context_service=env.service,
        )


def test_missing_retention_or_permission_is_not_replaced_by_parsed_context() -> None:
    env = _environment()
    context = retained(env)
    state = parse_incident_state(env.sources.state)
    reference = env.sources.retain(context)
    env.sources.contexts.clear()
    with pytest.raises(DtContextValidationError):
        apply_dt_context_delta(state, delta(0, [change(context)]), reference, context_service=env.service)
    env.sources.retain(context)
    env.policy.recorded = None
    with pytest.raises(DtContextValidationError):
        apply_dt_context_delta(state, delta(0, [change(context)]), reference, context_service=env.service)
    env.policy.recorded = env.policy.access
    env.sources.failure = RuntimeError("source failed")
    with pytest.raises(RuntimeError, match="source failed"):
        apply_dt_context_delta(state, delta(0, [change(context)]), reference, context_service=env.service)
