"""Genuine raw source consumption never constructs State or trusts retained verdicts."""

import json
from hashlib import sha256

import pytest
from raw_source_fixtures import Environment, EvidenceOwner
from sop_engine_fixtures import definition, evidence
from test_sop_dt_adapter import graph, sop

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.raw_evidence import (
    OwnedEvidenceSelection,
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    bind_raw_evidence,
    load_raw_record,
    verify_raw_evidence,
)
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawDtContext,
    raw_context_reference,
)
from incident_platform.sop.raw_sources import (
    RawSopEvaluation,
    RawSourceSelection,
    raw_evaluation_reference,
)


def test_callable_evidence_evaluation_without_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.sop import evaluator
    from incident_platform.state.model import IncidentState

    def denied(*args: object, **kwargs: object) -> None:
        raise AssertionError("raw source path must not construct/read State")

    monkeypatch.setattr(IncidentState, "model_validate", denied)
    monkeypatch.setattr(evaluator, "evaluate_sop", denied)
    env = Environment()
    original = env.evidence.records
    ref = env.evaluation()
    result = env.service.verify_retained(ref)
    assert result.steps[0].applicability == "applicable"
    assert result.steps[0].requirements[0].status == "known"
    assert env.evidence.records == original
    assert env.scope.evidence[0].retained_record_sha256 == sha256(original[0]).hexdigest()
    assert "state" not in result.model_dump_json()
    assert (
        load_raw_record(env.scope.model_dump_json(), RawEvidenceScope, "raw_evidence_scope")
        == env.scope
    )


@pytest.mark.parametrize(
    "change", ["bytes", "order", "omit", "add", "run", "incident", "policy", "denied"]
)
def test_complete_selection_cannot_be_replaced(change: str) -> None:
    owner = EvidenceOwner(
        [evidence({"samples": [{"flag": True}]}, suffix=str(i)) for i in range(2)]
    )
    scope = bind_raw_evidence(owner.key, owner)
    if change == "bytes":
        owner.records = (owner.records[0] + b"\n", owner.records[1])
    elif change == "order":
        owner.records = tuple(reversed(owner.records))
    elif change == "omit":
        owner.records = owner.records[:1]
    elif change == "add":
        owner.records += (json.dumps(evidence({}, suffix="extra")).encode(),)
    elif change == "denied":
        owner.denied = True
    else:
        field = {"run": "run_id", "incident": "incident_id", "policy": "selection_policy_version"}[
            change
        ]
        owner.key = RawSelectionKey.model_validate({**owner.key.model_dump(), field: "different"})
    with pytest.raises(RawSourceError):
        verify_raw_evidence(scope, owner)


@pytest.mark.parametrize(
    "values,status,applicability",
    [
        ([True], "known", "applicable"),
        ([False], "known", "not_applicable"),
        ([], "missing", "unknown"),
        ([True, False], "conflicted", "unknown"),
    ],
)
def test_raw_evidence_fact_branches(values: list[bool], status: str, applicability: str) -> None:
    env = Environment(
        records=[
            evidence({"samples": [{"flag": value}]}, suffix=str(i))
            for i, value in enumerate(values)
        ]
    )
    result = env.service.verify_retained(env.evaluation())
    finding = result.steps[0].requirements[0]
    assert finding.status == status and result.steps[0].applicability == applicability
    assert not hasattr(finding, "conflict_id") and not hasattr(finding, "missing_information_id")


def test_explicit_unknown_and_untrusted_authority_are_not_known() -> None:
    env = Environment(
        records=[
            evidence({"flag": {"status": "unknown", "reason": "unavailable"}}, source="synthetic-b")
        ]
    )
    assert (
        env.service.verify_retained(env.evaluation()).steps[0].requirements[0].status == "unknown"
    )
    procedure = definition(full=True)
    env = Environment(sop=procedure)
    result = env.service.verify_retained(env.evaluation())
    authority = next(r for r in result.steps[0].requirements if r.requirement_id == "req-authority")
    assert authority.status == "unknown" and authority.reason_code == "SOURCE_POLICY_UNAVAILABLE"
    assert result.steps[0].applicability == "unknown"


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("known", "known"),
        ("false", "known"),
        ("missing", "missing"),
        ("unknown", "unknown"),
        ("stale", "unknown"),
        ("partial", "unknown"),
    ],
)
def test_raw_context_recomputes_query_permissions_and_facts(mode: str, expected: str) -> None:
    snapshot = graph(value=mode != "false")
    for entity in snapshot["entities"]:
        if mode == "missing":
            entity["attributes"].pop("sample")
        if mode == "unknown":
            entity["attributes"]["sample"] = {"status": "unknown", "reason": "not measured"}
    env = Environment(sop=sop(), snapshot=snapshot)
    reference = env.context(complete=mode != "partial", max_age_ms=1 if mode == "stale" else 20000)
    context = env.contexts.verify_retained(reference)
    assert context.request.scope == env.scope
    result = env.service.verify_retained(env.evaluation())
    assert result.steps[0].requirements[0].status == expected
    if mode == "false":
        assert result.steps[0].applicability == "not_applicable"


@pytest.mark.parametrize(
    "change", ["permission", "snapshot", "evidence", "result", "reference", "different-scope"]
)
def test_raw_retention_is_not_source_or_permission_authority(change: str) -> None:
    env = Environment(sop=sop())
    reference = env.context()
    if change == "permission":
        env.policy.historical = None
    elif change == "snapshot":
        env.sources.snapshot = json.dumps(graph(value=False)).encode()
    elif change == "evidence":
        env.evidence.records = ()
    elif change == "reference":
        reference = reference.model_copy(update={"artifact_sha256": "0" * 64})
    elif change == "different-scope":
        scope = bind_raw_evidence(RawSelectionKey.model_validate(env.evidence.key), env.evidence)
        changed = scope.model_copy(
            update={"selection": scope.selection.model_copy(update={"incident_id": "other"})}
        )
        env.selection = RawSourceSelection.model_validate(
            {**env.selection.model_dump(), "scope": changed}
        )
        with pytest.raises(RawSourceError):
            env.evaluation()
        return
    else:
        document = json.loads(env.sources.contexts[reference.context_id])
        document["result"]["scope_complete"] = False
        changed_context = RawDtContext.model_validate(document)
        env.sources.contexts[reference.context_id] = changed_context.model_dump_json().encode()
        reference = raw_context_reference(changed_context)
    with pytest.raises((ValueError, ArtifactRejectedError)):
        env.contexts.verify_retained(reference)


def test_raw_evaluation_recomputed_even_when_reference_matches_changed_result() -> None:
    env = Environment()
    reference = env.evaluation()
    doc = json.loads(env.sources.evaluations[reference.evaluation_id])
    doc["steps"][0]["applicability"] = "not_applicable"
    changed = RawSopEvaluation.model_validate(doc)
    env.sources.evaluations[reference.evaluation_id] = changed.model_dump_json().encode()
    with pytest.raises(RawSourceError, match="recomputation"):
        env.service.verify_retained(raw_evaluation_reference(changed))


def test_denied_owner_and_mutable_callback_inputs_do_not_widen_scope() -> None:
    owner = EvidenceOwner()
    key = owner.key

    class MutatingOwner:
        def resolve_selection(self, selected: RawSelectionKey) -> OwnedEvidenceSelection:
            object.__setattr__(selected, "incident_id", "different")
            return OwnedEvidenceSelection(selected, owner.records)

    with pytest.raises(RawSourceError):
        bind_raw_evidence(key, MutatingOwner())
    assert key.incident_id == "raw-incident"
    env = Environment(sop=sop())
    env.context()
    original = env.policy.current
    assert original is not None

    class MutatingPolicy:
        def authorize(self, request: RawContextQuery) -> RawContextPermission:
            object.__setattr__(request.scope.selection, "incident_id", "different")
            return original.model_copy(update={"request": request})

        def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
            raise PermissionError("source read denied")

    env.contexts.policy = MutatingPolicy()
    with pytest.raises(RawSourceError):
        env.contexts.retrieve(original.request)
    assert original.request.scope.selection.incident_id == "raw-incident"
    with pytest.raises(PermissionError):
        env.contexts.verify_retained(
            raw_context_reference(
                RawDtContext.model_validate_json(env.sources.contexts["raw-context"])
            )
        )


def test_exact_readers_and_unsafe_instances_fail_closed() -> None:
    env = Environment()
    for family, model, raw in (
        ("raw_evidence_scope", RawEvidenceScope, env.scope.model_dump_json()),
    ):
        document = json.loads(raw)
        document["schema_version"] = "1.1.0"
        with pytest.raises(ArtifactRejectedError):
            load_raw_record(json.dumps(document), model, family)
    unsafe = env.scope.model_copy(update={"extra": "not admitted"})
    with pytest.raises(ValueError):
        verify_raw_evidence(unsafe, env.evidence)
    owner = EvidenceOwner()
    owner.records += owner.records
    with pytest.raises(ValueError):
        bind_raw_evidence(owner.key, owner)


@pytest.mark.parametrize(
    "change",
    [
        "sop-bytes",
        "step",
        "missing-evaluation",
        "evaluation-reference",
        "no-context-owner",
        "no-sop-bytes",
    ],
)
def test_source_service_rejects_unavailable_or_changed_dependencies(change: str) -> None:
    env = Environment(sop=sop())
    env.context()
    reference = env.evaluation()
    if change == "sop-bytes":
        env.sources.sop = json.dumps(definition()).encode()
    elif change == "step":
        env.selection = env.selection.model_copy(update={"step_ids": ("absent-step",)})
        with pytest.raises(RawSourceError):
            env.evaluation()
        return
    elif change == "missing-evaluation":
        env.sources.evaluations.clear()
    elif change == "evaluation-reference":
        reference = reference.model_copy(update={"artifact_sha256": "0" * 64})
    elif change == "no-context-owner":
        env.service.contexts = None
    else:

        class Unavailable:
            def sop_json(self, selected: object) -> None:
                return None

            def evaluation_json(self, selected: object) -> bytes:
                return env.sources.evaluations[reference.evaluation_id]

        env.service.sources = Unavailable()
    with pytest.raises(RawSourceError):
        env.service.verify_retained(reference)


def test_source_errors_and_nonbytes_are_not_missing_findings() -> None:
    owner = EvidenceOwner()

    class BrokenOwner:
        def resolve_selection(self, key: RawSelectionKey) -> OwnedEvidenceSelection:
            raise PermissionError("independent owner denied")

    with pytest.raises(PermissionError):
        bind_raw_evidence(owner.key, BrokenOwner())

    class Nonbytes:
        def resolve_selection(self, key: RawSelectionKey) -> OwnedEvidenceSelection:
            return OwnedEvidenceSelection(key, (bytearray(owner.records[0]),))

    with pytest.raises(RawSourceError):
        bind_raw_evidence(owner.key, Nonbytes())


@pytest.mark.parametrize(
    "document",
    [
        [],
        {"schema_id": "raw_evidence_scope", "schema_version": "1.0.0"},
        {"schema_id": "raw_evidence_scope", "schema_version": "2.0.0"},
    ],
)
def test_raw_envelope_and_fields_are_exact(document: object) -> None:
    with pytest.raises((ValueError, ArtifactRejectedError)):
        load_raw_record(json.dumps(document), RawEvidenceScope, "raw_evidence_scope")


def test_raw_readers_are_not_legacy_state_readers() -> None:
    from incident_platform.digital_twin.context import load_dt_context_json
    from incident_platform.sop.evaluation import load_sop_evaluation_json

    env = Environment(sop=sop())
    context = env.context()
    evaluation = env.evaluation()
    with pytest.raises(ArtifactRejectedError):
        load_dt_context_json(env.sources.contexts[context.context_id])
    with pytest.raises(ArtifactRejectedError):
        load_sop_evaluation_json(env.sources.evaluations[evaluation.evaluation_id])


def test_pure_ast_operators_match_existing_semantics() -> None:
    from itertools import product

    from incident_platform.sop.predicates import compound_truth, equality_truth

    assert equality_truth(True, True) == "true"
    assert equality_truth(True, "true") == "false"
    for a, b in product(("true", "false", "unknown"), repeat=2):
        assert compound_truth("all", (a, b)) == (
            "false" if "false" in (a, b) else "unknown" if "unknown" in (a, b) else "true"
        )
        assert compound_truth("any", (a, b)) == (
            "true" if "true" in (a, b) else "unknown" if "unknown" in (a, b) else "false"
        )
    with pytest.raises(ValueError):
        compound_truth("not", ())


def test_context_conflicting_values_stay_source_findings() -> None:
    procedure = sop()
    req = procedure["steps"][0]["requirements"][0]
    req["source_specs"].append(
        {"kind": "dt_attribute", "entity_id": "asset-1", "attribute_id": "another"}
    )
    env = Environment(sop=procedure, snapshot=graph(value=False))
    env.context()
    result = env.service.verify_retained(env.evaluation())
    finding = result.steps[0].requirements[0]
    assert finding.status == "conflicted" and len(finding.source_refs) == 2
    assert result.steps[0].applicability == "unknown"


def test_invalid_fact_types_do_not_become_unknown() -> None:
    env = Environment(records=[evidence({"samples": [{"flag": "true"}]})])
    with pytest.raises(ArtifactRejectedError):
        env.evaluation()
    env = Environment(sop=sop(), snapshot=graph(value="true"))
    env.context()
    with pytest.raises(ArtifactRejectedError):
        env.evaluation()


def test_context_authorization_precedes_source_reads() -> None:
    env = Environment(sop=sop())
    ref = env.context()
    context = env.contexts.verify_retained(ref)
    env.policy.current = None

    class NoRead:
        def snapshot_json(self, identity: object) -> bytes:
            raise AssertionError("denied request must not inspect source existence")

        def context_json(self, reference: object) -> bytes:
            return env.sources.contexts[ref.context_id]

    env.contexts.sources = NoRead()
    with pytest.raises(RawSourceError, match="denied"):
        env.contexts.retrieve(context.request)
    permission = context.permission
    env.policy.current = permission.model_copy(
        update={
            "access": permission.access.model_copy(
                update={
                    "permitted_entity_ids": (),
                }
            )
        }
    )
    with pytest.raises(RawSourceError, match="not authorized"):
        env.contexts.retrieve(context.request)


def test_current_grant_cannot_reuse_retained_complete_stale_proof() -> None:
    env = Environment(sop=sop())
    reference = env.context(max_age_ms=1000)
    context = env.contexts.verify_retained(reference)
    assert context.result.resolution_status == "stale" and context.result.scope_complete
    permission = context.permission
    env.policy.current = permission.model_copy(
        update={"access": permission.access.model_copy(update={"scope_complete": False})}
    )

    assert env.contexts.verify_retained(reference) == context
    with pytest.raises(RawSourceError, match="current read scope excludes retained proof") as denied:
        env.contexts.verify_retained_current(reference)
    assert denied.value.code == "RAW_PERMISSION_DENIED"


def test_raw_fact_shape_and_duplicate_selection_are_rejected() -> None:
    from incident_platform.sop.raw_sources import RawFactFinding, RawFactSource

    with pytest.raises(ValueError):
        RawFactSource(
            kind="evidence_field", evidence=None, context=None, entity_id=None, attribute_id=None
        )
    with pytest.raises(ValueError):
        RawFactFinding(
            requirement_id="requirement",
            status="known",
            value=None,
            source_refs=(),
            reason_code="KNOWN_VALUE",
        )
    with pytest.raises(ValueError):
        RawFactFinding(
            requirement_id="requirement",
            status="known",
            value=True,
            source_refs=(),
            reason_code="KNOWN_VALUE",
        )
    env = Environment()
    env.context()
    with pytest.raises(ValueError):
        RawSourceSelection.model_validate(
            {**env.selection.model_dump(), "contexts": env.selection.contexts * 2}
        )


def test_new_evidence_admission_bound_is_checked_before_parsing() -> None:
    from incident_platform.contracts.raw_evidence import MAX_RAW_EVIDENCE_RECORDS

    owner = EvidenceOwner()
    owner.records = (b"not JSON",) * (MAX_RAW_EVIDENCE_RECORDS + 1)
    with pytest.raises(RawSourceError, match="admission bound"):
        bind_raw_evidence(owner.key, owner)


@pytest.mark.parametrize("failure", ["context", "snapshot", "historical-permission"])
def test_missing_context_snapshot_and_changed_recorded_permission_fail_closed(failure: str) -> None:
    env = Environment(sop=sop())
    reference = env.context()
    if failure == "context":
        env.sources.contexts.clear()
    elif failure == "snapshot":

        class MissingSnapshot:
            def snapshot_json(self, identity: object) -> None:
                return None

            def context_json(self, ref: object) -> bytes:
                return env.sources.contexts[reference.context_id]

        env.contexts.sources = MissingSnapshot()
    else:
        assert env.policy.historical is not None
        env.policy.historical = env.policy.historical.model_copy(
            update={"policy_version": "changed"}
        )
    with pytest.raises(RawSourceError):
        env.contexts.verify_retained(reference)


@pytest.mark.parametrize(
    "original,replacement",
    [
        (1, True),
        (True, 1),
        (0, False),
        (False, 0),
        (1.0, True),
        (True, 1.0),
        (0.0, False),
        (False, 0.0),
    ],
)
def test_retained_context_cannot_substitute_boolean_and_numeric_facts(
    original: bool | float,
    replacement: bool | float,
) -> None:
    """The actual raw context service must reprove typed sources, not Python equality."""
    env = Environment(sop=sop(), snapshot=graph(value=original))
    reference = env.context()
    if type(original) is bool:
        before = env.service.verify_retained(env.evaluation())
        assert before.steps[0].requirements[0].value is original
    else:
        with pytest.raises(ArtifactRejectedError):
            env.evaluation()  # Numeric source facts cannot satisfy a boolean requirement.
    document = json.loads(env.sources.contexts[reference.context_id])
    for entity in document["result"]["entities"]:
        entity["attributes"]["sample"]["value"] = replacement
    changed = RawDtContext.model_validate(document)
    changed_ref = raw_context_reference(changed)
    assert changed_ref.artifact_sha256 != reference.artifact_sha256
    env.sources.contexts[reference.context_id] = changed.model_dump_json().encode()
    env.selection = RawSourceSelection.model_validate(
        {
            **env.selection.model_dump(),
            "contexts": (changed_ref,),
        }
    )
    with pytest.raises(RawSourceError, match="independent recomputation"):
        env.contexts.verify_retained(changed_ref)
    with pytest.raises(RawSourceError, match="independent recomputation"):
        env.evaluation()  # The downstream SOP consumer must not receive a known boolean.


@pytest.mark.parametrize("number", [0, 1])
def test_context_preserves_plan04_numeric_equivalence_and_reference_hash(number: int) -> None:
    env = Environment(sop=sop(), snapshot=graph(value=number))
    reference = env.context()
    document = json.loads(env.sources.contexts[reference.context_id])
    for entity in document["result"]["entities"]:
        entity["attributes"]["sample"]["value"] = float(number)
    equivalent = RawDtContext.model_validate(document)
    assert raw_context_reference(equivalent) == reference
    env.sources.contexts[reference.context_id] = equivalent.model_dump_json().encode()
    assert env.contexts.verify_retained(reference) == equivalent
    with pytest.raises(ArtifactRejectedError):
        env.evaluation()  # Neither numeric encoding becomes a boolean SOP fact.


def test_typed_canonical_comparison_preserves_order_and_declared_sets() -> None:
    import rfc8785

    from incident_platform.contracts.raw_evidence import canonical_raw_document, raw_documents_equal

    owner = EvidenceOwner([evidence({}, suffix="a"), evidence({}, suffix="b")])
    scope = bind_raw_evidence(owner.key, owner)
    reordered = scope.model_copy(update={"evidence": tuple(reversed(scope.evidence))})
    assert not raw_documents_equal(scope, reordered)
    env = Environment(sop=sop())
    reference = env.context()
    context = env.contexts.verify_retained(reference)
    permission = context.permission
    document = permission.model_dump(mode="json")
    document["access"]["permitted_entity_ids"].reverse()
    same_set = RawContextPermission.model_validate(document)
    assert raw_documents_equal(permission, same_set)
    assert not raw_documents_equal(scope, permission)
    assert canonical_raw_document(context) == rfc8785.dumps(context.model_dump(mode="json"))
    # The digest projection did not change when comparisons switched to canonical bytes.
    assert sha256(canonical_raw_document(context)).hexdigest() == reference.artifact_sha256
