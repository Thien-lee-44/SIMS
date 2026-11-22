"""Actual retained DT verification -> SOP facts -> explicit missing lifecycle/replay.

All graphs, policies and procedures here are non-operational synthetic fixtures.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any  # Deliberately malformed source/artifact fixtures reuse heterogeneous JSON.

import pytest
from sop_engine_fixtures import History, Sources, definition, existing_input, setup
from sop_fixtures import Doc
from state_fixtures import delta
from test_digital_twin_context import SyntheticSources, _access
from test_digital_twin_snapshot import _document, _entities
from test_sop_state_integration import addition

from incident_platform.contracts.artifact_references import DtContextArtifactRef, DtSnapshotRef
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.digital_twin.context import (
    hash_dt_context,
    parse_access_scope_projection,
    parse_context_query,
    parse_dt_context,
)
from incident_platform.digital_twin.context_model import ContextQuery, PermissionIdentity
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.loader import parse_dt_snapshot
from incident_platform.digital_twin.query import snapshot_identity
from incident_platform.digital_twin.state_integration import apply_dt_context_delta
from incident_platform.sop import dump_sop_evaluation
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    hash_sop_evaluation,
    parse_sop_evaluation,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.sop.state_integration import apply_sop_missing_information_delta
from incident_platform.state import (
    IncidentState,
    dump_incident_state,
    hash_incident_state,
    parse_incident_state,
    replay_state_deltas,
)
from incident_platform.state.binding import StateBinding, bind_incident_state

SECRET = "never-include-this-source-secret"


class Retained(SyntheticSources):
    def __init__(self, snapshot: object) -> None:
        super().__init__(snapshot)
        self.states: dict[StateBinding, object] = {}

    def load_state(self, binding: StateBinding) -> object | None:
        self._check("state")
        return self.states.get(binding)

    def retain_state(self, state: object) -> None:
        self.states[bind_incident_state(state)] = state


class Policy:
    def __init__(self) -> None:
        self.by_query: dict[str, object] = {}
        self.recorded: dict[str, object] = {}
        self.denied = False

    def authorize(self, query: ContextQuery) -> object | None:
        return self.by_query.get(query.query_id)

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery
    ) -> object | None:
        return None if self.denied else self.recorded.get(identity.decision_id)


class Environment:
    def __init__(self, document: Doc | None = None) -> None:
        document = document if document is not None else graph()
        self.sources = Retained(document)
        self.policy = Policy()
        self.snapshot = parse_dt_snapshot(document)
        identity = snapshot_identity(self.snapshot)
        self.snapshot_ref = DtSnapshotRef.model_validate(
            {
                "schema_id": "dt_snapshot",
                "schema_version": "1.0.0",
                "dt_snapshot_id": identity.dt_snapshot_id,
                "dt_snapshot_version": identity.dt_snapshot_version,
                "artifact_hash": {
                    name: getattr(identity, name)
                    for name in ("value", "hash_algorithm", "canonicalization_id", "projection_id")
                },
            }
        )
        self.counter = 0
        self.service = ContextService(
            sources=self.sources,
            policy=self.policy,
            clock=lambda: "2026-10-24T03:00:10Z",
            new_context_id=lambda: f"context-{self.counter}",
        )

    def context(
        self,
        state: object,
        *,
        target: str = "asset-1",
        attributes: tuple[str, ...] = ("sample",),
        complete: bool = True,
        **changes: object,
    ) -> DtContextArtifactRef:
        self.counter += 1
        self.sources.retain_state(state)
        query = parse_context_query(
            {
                "query_id": f"query-{self.counter}",
                "state": bind_incident_state(state),
                "snapshot": self.snapshot_ref,
                "kind": "relations",
                "target_entity_id": target,
                "relation_types": ["connected_to"],
                "selected_attribute_ids": attributes,
                "max_depth": 1,
                "max_nodes": 100,
                "as_of": "2026-10-24T03:00:00Z",
                "freshness_policy": {
                    "policy_id": "synthetic-freshness",
                    "policy_version": "r1",
                    "max_age_ms": 1000,
                },
                **changes,
            }
        )
        projection = parse_access_scope_projection(
            {
                "bound_query": {
                    name: getattr(query, name)
                    for name in ("query_id", "state", "snapshot", "kind", "target_entity_id")
                },
                "permitted_entity_ids": (
                    *[e.entity_id for e in self.snapshot.entities],
                    "missing-target",
                ),
                "permitted_relation_ids": tuple(r.relation_id for r in self.snapshot.relations),
                "permitted_relation_types": (
                    "connected_to",
                    "depends_on",
                    "contains",
                    "located_in",
                ),
                "permitted_attribute_ids": ("sample", "another", "absent"),
                "scope_complete": complete,
            }
        )
        access = _access(
            projection, decision_id=f"decision-{self.counter}", scope_id=f"scope-{self.counter}"
        )
        self.policy.by_query[query.query_id] = access
        self.policy.recorded[access.identity.decision_id] = access
        return self.sources.retain(self.service.retrieve(query))


def graph(*, value: object = True) -> Doc:
    document = _document()
    for entity in _entities(document):
        entity["attributes"] = {
            "sample": {"status": "known", "value": value},
            "another": {"status": "known", "value": True},
        }
    return document


def sop(*, entities: tuple[str, ...] = ("asset-1",), enum: bool = False) -> Doc:
    document = definition()
    step = document["steps"][0]
    requirement = step["requirements"][0]
    requirement.update(
        kind="context",
        source_specs=[
            {"kind": "dt_attribute", "entity_id": entity, "attribute_id": "sample"}
            for entity in entities
        ],
    )
    if enum:
        requirement["value_type"] = {"kind": "enum", "allowed_values": ["alpha", "beta"]}
        step["applicability"]["expected"] = "alpha"
    step["transitions"] = []
    return document


def catalog(
    inp: EvaluationInput, env: Environment, refs: tuple[DtContextArtifactRef, ...]
) -> EvaluationInput:
    return EvaluationInput.model_validate(
        {
            **inp.model_dump(mode="json"),
            "dt_snapshots": (env.snapshot_ref,) if refs else (),
            "dt_contexts": refs,
        }
    )


def evaluate(
    sources: Sources,
    state: object,
    inp: EvaluationInput,
    env: Environment,
    evaluation_id: str = "dt-evaluation",
) -> SopEvaluation:
    return evaluate_sop(
        evaluation_id, inp, retained_state=state, source_reader=sources, context_service=env.service
    )


@pytest.mark.parametrize("value,applicability", [(True, "applicable"), (False, "not_applicable")])
def test_verified_boolean_known_value_is_usable_without_mutating_state(
    value: bool, applicability: str
) -> None:
    sources, state, inp = setup([], sop=sop())
    env = Environment(graph(value=value))
    inp = catalog(inp, env, (env.context(state),))
    before = hash_incident_state(parse_incident_state(state))
    result = evaluate(sources, state, inp, env)
    assert result.requirement_results[0].binding.value is value
    assert result.step_results[0].applicability == applicability
    assert result.missing_item_proposals == ()
    assert hash_incident_state(parse_incident_state(state)) == before
    assert (
        recompute_sop_evaluation(
            result, retained_state=state, source_reader=sources, context_service=env.service
        )
        == result
    )
    assert parse_sop_evaluation(dump_sop_evaluation(result)) == result


@pytest.mark.parametrize(
    "case,reason",
    [
        ("empty", "SOURCE_MISSING"),
        ("target", "SOURCE_MISSING"),
        ("attribute", "SOURCE_MISSING"),
        ("unrequested", "SOURCE_MISSING"),
        ("unrelated", "SOURCE_MISSING"),
        ("unknown", "SOURCE_EXPLICIT_UNKNOWN"),
        ("stale", "CONTEXT_UNUSABLE"),
        ("future", "CONTEXT_UNUSABLE"),
        ("incomplete", "CONTEXT_UNUSABLE"),
        ("other-unknown", "CONTEXT_UNUSABLE"),
    ],
)
def test_missing_explicit_unknown_and_unusable_context_are_distinct(case: str, reason: str) -> None:
    document = graph()
    kwargs: dict[str, Any] = {}
    selected_sop = sop(entities=("missing-target",)) if case == "target" else sop()
    if case == "target":
        kwargs["target"] = "missing-target"
    elif case == "attribute":
        _entities(document)[3]["attributes"].pop("sample")
    elif case in ("unknown", "other-unknown"):
        _entities(document)[3]["attributes"]["sample" if case == "unknown" else "another"] = {
            "status": "unknown",
            "reason": SECRET,
        }
        if case == "other-unknown":
            kwargs["attributes"] = ("sample", "another")
    elif case == "unrequested":
        kwargs["attributes"] = ("another",)
    elif case == "unrelated":
        kwargs["target"] = "building-1"
    elif case == "stale":
        kwargs["as_of"] = "2026-10-24T04:00:00Z"
    elif case == "future":
        kwargs["as_of"] = "2026-10-24T02:00:00Z"
    elif case == "incomplete":
        kwargs["complete"] = False
    sources, state, inp = setup([], sop=selected_sop)
    env = Environment(document)
    inp = catalog(inp, env, () if case == "empty" else (env.context(state, **kwargs),))
    result = evaluate(sources, state, inp, env)
    binding = result.requirement_results[0].binding
    assert binding.reason_code == reason
    assert binding.status == ("missing" if reason == "SOURCE_MISSING" else "unknown")
    assert result.step_results[0].applicability == "unknown"
    assert len(result.missing_item_proposals) == 1
    assert SECRET not in str(dump_sop_evaluation(result))


@pytest.mark.parametrize(
    "enum,value", [(False, 1), (False, "true"), (True, True), (True, "outside")]
)
@pytest.mark.parametrize("resolved", [False, True])
def test_declared_types_are_strict_even_before_context_usability(
    enum: bool, value: object, resolved: bool
) -> None:
    sources, state, inp = setup([], sop=sop(enum=enum))
    env = Environment(graph(value=value))
    inp = catalog(inp, env, (env.context(state, complete=resolved),))
    with pytest.raises(SopEvaluationValidationError) as raised:
        evaluate(sources, state, inp, env)
    assert raised.value.violations[0].code == "FACT_TYPE_MISMATCH"


def test_enum_is_known_and_can_make_step_not_applicable() -> None:
    sources, state, inp = setup([], sop=sop(enum=True))
    env = Environment(graph(value="beta"))
    result = evaluate(sources, state, catalog(inp, env, (env.context(state),)), env)
    assert result.requirement_results[0].binding.value == "beta"
    assert result.step_results[0].applicability == "not_applicable"


@pytest.mark.parametrize("other", ["missing", "unknown", "false", "agree", "unusable"])
def test_all_matching_witnesses_and_precedence_without_state_conflict_audit_ids(other: str) -> None:
    document = graph()
    values = {
        "missing": None,
        "unknown": {"status": "unknown", "reason": "Synthetic unknown."},
        "false": {"status": "known", "value": False},
        "agree": {"status": "known", "value": True},
        "unusable": {"status": "known", "value": True},
    }
    if values[other] is None:
        _entities(document)[4]["attributes"].pop("sample")
    else:
        _entities(document)[4]["attributes"]["sample"] = values[other]
    sources, state, inp = setup([], sop=sop(entities=("asset-1", "device-1")))
    env = Environment(document)
    refs = (env.context(state), env.context(state, target="device-1", complete=other != "unusable"))
    result = evaluate(sources, state, catalog(inp, env, refs), env)
    binding = result.requirement_results[0].binding
    assert (
        binding.status
        == {
            "missing": "known",
            "agree": "known",
            "false": "conflicted",
            "unknown": "unknown",
            "unusable": "unknown",
        }[other]
    )
    assert binding.conflict_refs == ()
    if other == "missing":
        assert {r.entity_id for r in binding.source_refs} == {"asset-1"}
    assert env.sources.calls.count("context") == 2


def test_conflict_dominates_additional_unknown_and_unknown_reason_precedence() -> None:
    document = graph()
    _entities(document)[4]["attributes"]["sample"] = {"status": "known", "value": False}
    _entities(document)[2]["attributes"]["sample"] = {"status": "unknown", "reason": "Unknown."}
    sources, state, inp = setup([], sop=sop(entities=("asset-1", "device-1", "room-1")))
    env = Environment(document)
    refs = (
        env.context(state),
        env.context(state, target="device-1"),
        env.context(state, target="room-1"),
    )
    assert (
        evaluate(sources, state, catalog(inp, env, refs), env).requirement_results[0].binding.status
        == "conflicted"
    )
    refs = (env.context(state, complete=False), env.context(state, target="room-1"))
    assert (
        evaluate(sources, state, catalog(inp, env, refs), env)
        .requirement_results[0]
        .binding.reason_code
        == "CONTEXT_UNUSABLE"
    )


@pytest.mark.parametrize(
    "mismatch",
    [
        "state",
        "snapshot",
        "missing-context",
        "unused-corrupt",
        "operator",
        "snapshot-only",
        "context-only",
        "permission",
        "source-body",
        "provider",
    ],
)
def test_catalog_verification_rejects_even_unused_claims_and_never_downgrades_errors(
    mismatch: str,
) -> None:
    sources, state, inp = setup([], sop=sop())
    env = Environment()
    refs = (env.context(state),)
    raw = catalog(inp, env, refs).model_dump(mode="json")
    if mismatch == "state":
        other = deepcopy(state)
        other["incident_id"] = "another-incident"
        refs = (env.context(other),)
        raw = catalog(inp, env, refs).model_dump(mode="json")
    elif mismatch == "snapshot":
        raw["dt_snapshots"][0]["dt_snapshot_version"] = "another-version"
    elif mismatch == "missing-context":
        env.sources.contexts.clear()
    elif mismatch == "unused-corrupt":
        extra = env.context(state, target="building-1", attributes=("another",))
        raw["dt_contexts"].append(extra.model_dump(mode="json"))
        env.sources.contexts[extra.context_id] = b"{bad"
    elif mismatch == "operator":
        raw["operator_sources"] = [
            {
                "operator_decision_id": "unverified",
                "authority_id": "a",
                "policy_id": "p",
                "policy_version": "r1",
            }
        ]
    elif mismatch == "snapshot-only":
        raw["dt_contexts"] = []
    elif mismatch == "context-only":
        raw["dt_snapshots"] = []
    elif mismatch == "permission":
        env.policy.denied = True
    elif mismatch == "source-body":
        env.sources.snapshot = graph(value=False)
    else:
        env.sources.failure = RuntimeError("retained dependency failed")
    with pytest.raises(RuntimeError if mismatch == "provider" else ArtifactRejectedError):
        evaluate(sources, state, EvaluationInput.model_validate(raw), env)


def test_optional_service_none_preserves_legacy_evidence_and_unavailable_context_behavior() -> None:
    sources, state, inp = setup([], sop=sop())
    legacy = evaluate_sop("legacy", inp, retained_state=state, source_reader=sources)
    explicit = evaluate_sop(
        "legacy", inp, retained_state=state, source_reader=sources, context_service=None
    )
    assert dump_sop_evaluation(legacy) == dump_sop_evaluation(explicit)
    assert legacy.requirement_results[0].binding.reason_code == "SOURCE_POLICY_UNAVAILABLE"
    env = Environment()
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "bad",
            catalog(inp, env, (env.context(state),)),
            retained_state=state,
            source_reader=sources,
        )


def test_imported_known_claims_and_source_refs_are_recomputed() -> None:
    sources, state, inp = setup([], sop=sop())
    env = Environment()
    result = evaluate(sources, state, catalog(inp, env, (env.context(state),)), env)
    raw = dump_sop_evaluation(result)
    raw["requirement_results"][0]["binding"]["reason"] = "Forged claim."
    inspected = parse_sop_evaluation(raw)
    with pytest.raises(SopEvaluationValidationError) as raised:
        recompute_sop_evaluation(
            inspected, retained_state=state, source_reader=sources, context_service=env.service
        )
    assert raised.value.violations[0].code == "EVALUATION_RESULT_MISMATCH"
    tampered = inp.model_copy(update={SECRET: SECRET})
    with pytest.raises(SopEvaluationValidationError):
        evaluate(sources, state, tampered, env)


@dataclass
class Lifecycle:
    sources: Sources
    initial: IncidentState
    first: Any
    context_change: Any
    current: IncidentState
    inp: EvaluationInput
    evaluation: SopEvaluation
    env: Environment


def lifecycle(value: bool = True, *, install_gk: bool = True) -> Lifecycle:
    sources, document, inp = setup([], sop=sop())
    initial = parse_incident_state(document)
    env = Environment(graph(value=value))
    unanswered = evaluate(sources, initial, inp, env, "eval-open")
    sources.history = History((unanswered,))
    first = apply_sop_missing_information_delta(
        initial,
        delta(0, [addition(unanswered.missing_item_proposals[0])]),
        unanswered,
        source_reader=sources,
        context_service=env.service,
    )
    current = first.state
    context_change = None
    prior_ref = env.context(current)
    if install_gk:
        context = env.service.verify_retained(prior_ref)
        change = {
            "op": "set_digital_twin_context",
            "digital_twin_context": {
                "dt_snapshot_id": context.query.snapshot.dt_snapshot_id,
                "dt_snapshot_version": context.query.snapshot.dt_snapshot_version,
                "entity_ids": [entity.entity_id for entity in context.entities],
                "relation_ids": [relation.relation_id for relation in context.relations],
                "resolution_status": context.resolution_status,
            },
        }
        context_change = apply_dt_context_delta(
            current, delta(1, [change]), prior_ref, context_service=env.service
        )
        current = context_change.state
        # The set-G_k command changes State: obtain a genuinely new bound query.
        current_ref = env.context(current)
    else:
        current_ref = prior_ref
    linked = existing_input(inp, unanswered, dump_incident_state(current))
    linked = catalog(linked, env, (current_ref,))
    evaluation = evaluate(sources, current, linked, env, "eval-answer")
    sources.history = History((unanswered, evaluation))
    return Lifecycle(sources, initial, first, context_change, current, linked, evaluation, env)


def dt_resolution(item_id: str, **changes: object) -> Doc:
    return {
        "op": "resolve_missing_information",
        "missing_information_id": item_id,
        "resolution_basis": {
            "kind": "digital_twin",
            "dt_snapshot_id": "synthetic-dt",
            "dt_snapshot_version": "r1",
            "entity_id": "asset-1",
            **changes,
        },
    }


@pytest.mark.parametrize("answer", [True, False])
def test_real_verified_context_to_explicit_lifecycle_to_replay(answer: bool) -> None:
    run = lifecycle(answer)
    before = hash_incident_state(run.current)
    item_id = run.current.mandatory_missing_information[0].missing_information_id
    accepted = apply_sop_missing_information_delta(
        run.current,
        delta(2, [dt_resolution(item_id)]),
        run.evaluation,
        source_reader=run.sources,
        context_service=run.env.service,
    )
    assert (
        accepted.state.mandatory_missing_information == ()
        and run.current.mandatory_missing_information
    )
    assert accepted.evaluation.requirement_results[0].binding.value is answer
    assert hash_incident_state(run.current) == before
    replayed = replay_state_deltas(
        run.initial, [run.first.delta, run.context_change.delta, accepted.delta]
    )
    assert replayed.state_hash == hash_incident_state(accepted.state)
    assert replayed.uncertainty_audit[0].resolution_basis.kind == "digital_twin"
    assert accepted.evaluation_ref.artifact_hash == hash_sop_evaluation(accepted.evaluation)


@pytest.mark.parametrize(
    "kind", ["entity", "snapshot", "version", "no-gk", "unknown", "old-binding"]
)
def test_lifecycle_requires_exact_verified_fact_basis_and_resolved_current_gk(kind: str) -> None:
    run = lifecycle(install_gk=kind != "no-gk")
    changes = {
        "entity": {"entity_id": "device-1"},
        "snapshot": {"dt_snapshot_id": "other"},
        "version": {"dt_snapshot_version": "other"},
    }.get(kind, {})
    if kind == "old-binding":
        old = next(
            ref
            for identity, body in run.env.sources.contexts.items()
            if (
                ref := DtContextArtifactRef(
                    schema_id="dt_context",
                    schema_version="1.0.0",
                    context_id=identity,
                    artifact_hash=hash_dt_context(parse_dt_context(json.loads(body))),
                )
            )
            and parse_dt_context(json.loads(body)).query.state.state_version == 1
        )
        run.inp = catalog(run.inp, run.env, (old,))
        with pytest.raises(ArtifactRejectedError):
            evaluate(run.sources, run.current, run.inp, run.env, "cannot-relabel")
        return
    if kind == "unknown":
        unknown_ref = run.env.context(run.current, complete=False)
        run.inp = catalog(run.inp, run.env, (unknown_ref,))
        run.evaluation = evaluate(run.sources, run.current, run.inp, run.env, "eval-unknown")
        run.sources.history = History((run.first.evaluation, run.evaluation))
    item_id = run.current.mandatory_missing_information[0].missing_information_id
    with pytest.raises(ArtifactRejectedError):
        apply_sop_missing_information_delta(
            run.current,
            delta(run.current.state_version, [dt_resolution(item_id, **changes)]),
            run.evaluation,
            source_reader=run.sources,
            context_service=run.env.service,
        )
    assert run.current.mandatory_missing_information


def test_returned_entity_selector_does_not_require_relabelling_query_target() -> None:
    sources, state, inp = setup([], sop=sop(entities=("sensor-1",)))
    env = Environment()
    reference = env.context(state, target="device-1")
    result = evaluate(sources, state, catalog(inp, env, (reference,)), env)
    binding = result.requirement_results[0].binding
    assert binding.status == "known" and binding.value is True
    assert {source.entity_id for source in binding.source_refs} == {"sensor-1"}


@pytest.mark.parametrize("difference", ["same-version-content", "run", "snapshot-hash"])
def test_full_state_and_snapshot_identity_reject_matching_names_with_different_content(
    difference: str,
) -> None:
    sources, state, inp = setup([], sop=sop())
    env = Environment()
    other = deepcopy(state)
    if difference == "same-version-content":
        other["hypotheses"][0]["statement"] = "A different synthetic retained statement."
    elif difference == "run":
        other["run_id"] = "another-run"
    reference = env.context(other)
    raw = catalog(inp, env, (reference,)).model_dump(mode="json")
    if difference == "snapshot-hash":
        raw["dt_snapshots"][0]["artifact_hash"]["value"] = "0" * 64
    with pytest.raises(SopEvaluationValidationError) as raised:
        evaluate(sources, state, EvaluationInput.model_validate(raw), env)
    assert raised.value.violations[0].code == "INPUT_IDENTITY_MISMATCH"


@pytest.mark.parametrize(
    "mutation", ["id", "hash", "extra", "private", "fields-set", "malformed-extra", "subclass"]
)
def test_reverification_result_is_reparsed_without_losing_original_source_attributes(
    mutation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import model_serializer

    from incident_platform.digital_twin.model import KnownAttribute

    sources, state, inp = setup([], sop=sop())
    env = Environment()
    reference = env.context(state)
    inp = catalog(inp, env, (reference,))
    original_verify = env.service.verify_retained

    def corrupted(ref: object) -> object:
        context = original_verify(ref)
        if mutation == "id":
            object.__setattr__(context, "context_id", "different-context")
        elif mutation == "hash":
            object.__setattr__(context, "retrieved_at", "2026-10-24T03:00:11.000000Z")
        elif mutation == "extra":
            context = context.model_copy(update={"unregistered": SECRET})
        elif mutation == "private":
            object.__setattr__(context.query, "__pydantic_private__", {"state": SECRET})
        elif mutation == "fields-set":
            object.__setattr__(context.query, "__pydantic_fields_set__", None)
        elif mutation == "malformed-extra":
            object.__setattr__(context, "__pydantic_extra__", [SECRET])
        else:

            class Concealed(KnownAttribute):
                @model_serializer
                def hide(self) -> dict[str, object]:
                    return {"status": "known", "value": True}

            entity = context.entities[0]
            replacement = entity.model_copy(
                update={
                    "attributes": {
                        "sample": Concealed(status="known", value=False),
                    }
                }
            )
            context = context.model_copy(update={"entities": (replacement, *context.entities[1:])})
        return context

    monkeypatch.setattr(env.service, "verify_retained", corrupted)
    with pytest.raises(ArtifactRejectedError) as raised:
        evaluate(sources, state, inp, env)
    assert SECRET not in str(raised.value)


def test_duplicate_context_identity_cannot_hide_a_second_claim() -> None:
    sources, state, inp = setup([], sop=sop())
    env = Environment()
    reference = env.context(state)
    changed = reference.model_copy(
        update={"artifact_hash": reference.artifact_hash.model_copy(update={"value": "0" * 64})}
    )
    with pytest.raises(SopEvaluationValidationError) as raised:
        evaluate(sources, state, catalog(inp, env, (reference, changed)), env)
    assert raised.value.violations[0].code == "EVALUATION_SCOPE_MISMATCH"


def test_enum_literal_named_unknown_is_not_an_uncertainty_marker() -> None:
    definition_doc = sop(enum=True)
    definition_doc["steps"][0]["requirements"][0]["value_type"]["allowed_values"] = [
        "alpha",
        "unknown",
    ]
    sources, state, inp = setup([], sop=definition_doc)
    env = Environment(graph(value="unknown"))
    result = evaluate(sources, state, catalog(inp, env, (env.context(state),)), env)
    assert result.requirement_results[0].binding.value == "unknown"
    assert result.requirement_results[0].binding.status == "known"
    assert result.step_results[0].applicability == "not_applicable"


def test_malformed_unusable_alternative_cannot_be_hidden_behind_valid_known_witness() -> None:
    document = graph()
    _entities(document)[4]["attributes"]["sample"] = {"status": "known", "value": 1}
    sources, state, inp = setup([], sop=sop(entities=("asset-1", "device-1")))
    env = Environment(document)
    refs = (env.context(state), env.context(state, target="device-1", complete=False))
    with pytest.raises(SopEvaluationValidationError) as raised:
        evaluate(sources, state, catalog(inp, env, refs), env)
    assert raised.value.violations[0].code == "FACT_TYPE_MISMATCH"


def test_known_fact_does_not_close_open_item_when_no_resolution_was_selected() -> None:
    run = lifecycle()
    before = hash_incident_state(run.current)
    known = recompute_sop_evaluation(
        run.evaluation,
        retained_state=run.current,
        source_reader=run.sources,
        context_service=run.env.service,
    )
    assert known.requirement_results[0].binding.status == "known"
    assert known.step_results[0].applicability == "applicable"
    assert run.current.mandatory_missing_information
    assert hash_incident_state(run.current) == before


def test_evidence_only_artifact_is_unchanged_with_an_unused_installed_dt_service() -> None:
    sources, state, inp = setup()
    legacy = evaluate_sop("same-identity", inp, retained_state=state, source_reader=sources)
    env = Environment()
    installed = evaluate(sources, state, inp, env, "same-identity")
    assert dump_sop_evaluation(installed) == dump_sop_evaluation(legacy)
    assert hash_sop_evaluation(installed) == hash_sop_evaluation(legacy)
    assert not env.sources.calls
