"""Genuine raw source consumption never constructs State or trusts saved verdicts."""

import json
from hashlib import sha256

import pytest
from raw_evidence_source_setup import Environment, MemoryEvidenceReader
from sop_evaluation_test_setup import definition, evidence
from test_sop_use_of_digital_twin import graph, sop

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.map_check_codes import RAW_PERMISSION_DENIED
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import KNOWN_VALUE, SOURCE_POLICY_UNAVAILABLE
from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    SelectedEvidence,
    bind_raw_evidence,
    load_raw_record,
    verify_raw_evidence,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawDtContext,
    raw_context_reference,
)
from incident_platform.sop.raw_evaluation import (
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
    result = env.service.check_saved_context(ref)
    assert result.steps[0].applicability == SOP_APPLIES
    assert result.steps[0].requirements[0].status == "known"
    assert env.evidence.records == original
    assert env.scope.evidence[0].record_sha256 == sha256(original[0]).hexdigest()
    assert "state" not in result.model_dump_json()
    assert (
        load_raw_record(env.scope.model_dump_json(), RawEvidenceScope)
        == env.scope
    )


@pytest.mark.parametrize(
    "change", ["bytes", "order", "missing", "add", "run", "incident", "policy", "denied"]
)
def test_complete_selection_cannot_be_replaced(change: str) -> None:
    evidence_reader = MemoryEvidenceReader(
        [evidence({"samples": [{"flag": True}]}, suffix=str(i)) for i in range(2)]
    )
    scope = bind_raw_evidence(evidence_reader.key, evidence_reader)
    if change == "bytes":
        evidence_reader.records = (evidence_reader.records[0] + b"\n", evidence_reader.records[1])
    elif change == "order":
        evidence_reader.records = tuple(reversed(evidence_reader.records))
    elif change == "missing":
        evidence_reader.records = evidence_reader.records[:1]
    elif change == "add":
        evidence_reader.records += (json.dumps(evidence({}, suffix="extra")).encode(),)
    elif change == "denied":
        evidence_reader.denied = True
    else:
        field = {"run": "run_id", "incident": "incident_id", "policy": "selection_policy_id"}[
            change
        ]
        evidence_reader.key = RawSelectionKey.model_validate({**evidence_reader.key.model_dump(), field: "different"})
    with pytest.raises(RawSourceError):
        verify_raw_evidence(scope, evidence_reader)


@pytest.mark.parametrize(
    "values,status,applicability",
    [
        ([True], "known", "applicable"),
        ([False], "known", SOP_DOES_NOT_APPLY),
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
    result = env.service.check_saved_context(env.evaluation())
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
        env.service.check_saved_context(env.evaluation()).steps[0].requirements[0].status == "unknown"
    )
    procedure = definition(full=True)
    env = Environment(sop=procedure)
    result = env.service.check_saved_context(env.evaluation())
    authority = next(r for r in result.steps[0].requirements if r.requirement_id == "req-authority")
    assert authority.status == "unknown" and authority.reason_code == SOURCE_POLICY_UNAVAILABLE
    assert result.steps[0].applicability == SOP_APPLICABILITY_UNKNOWN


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
    building_map = graph(value=mode != "false")
    for entity in building_map["entities"]:
        if mode == "missing":
            entity["attributes"].pop("sample")
        if mode == "unknown":
            entity["attributes"]["sample"] = {"status": "unknown", "reason": "not measured"}
    env = Environment(sop=sop(), building_map=building_map)
    reference = env.context(complete=mode != "partial", max_age_ms=1 if mode == "stale" else 20000)
    context = env.contexts.check_saved_context(reference)
    assert context.request.scope == env.scope
    result = env.service.check_saved_context(env.evaluation())
    assert result.steps[0].requirements[0].status == expected
    if mode == "false":
        assert result.steps[0].applicability == SOP_DOES_NOT_APPLY


@pytest.mark.parametrize(
    "change", ["permission", "building_map", "evidence", "result", "reference", "different-scope"]
)
def test_raw_retention_is_not_source_or_permission_authority(change: str) -> None:
    env = Environment(sop=sop())
    reference = env.context()
    if change == "permission":
        env.policy.historical = None
    elif change == "building_map":
        env.sources.map_bytes = json.dumps(graph(value=False)).encode()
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
        env.contexts.check_saved_context(reference)


def test_raw_evaluation_recomputed_even_when_reference_matches_changed_result() -> None:
    env = Environment()
    reference = env.evaluation()
    doc = json.loads(env.sources.evaluations[reference.evaluation_id])
    doc["steps"][0]["applicability"] = SOP_DOES_NOT_APPLY
    changed = RawSopEvaluation.model_validate(doc)
    env.sources.evaluations[reference.evaluation_id] = changed.model_dump_json().encode()
    with pytest.raises(RawSourceError, match="recomputation"):
        env.service.check_saved_context(raw_evaluation_reference(changed))


def test_denied_reads_or_changed_callback_inputs_keep_original_scope() -> None:
    evidence_reader = MemoryEvidenceReader()
    key = evidence_reader.key

    class ReaderThatChangesSelection:
        def resolve_selection(self, selected: RawSelectionKey) -> SelectedEvidence:
            object.__setattr__(selected, "incident_id", "different")
            return SelectedEvidence(selected, evidence_reader.records)

    with pytest.raises(RawSourceError):
        bind_raw_evidence(key, ReaderThatChangesSelection())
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
        env.contexts.check_saved_context(
            raw_context_reference(
                RawDtContext.model_validate_json(env.sources.contexts["raw-context"])
            )
        )


def test_exact_readers_and_unsafe_instances_fail_closed() -> None:
    env = Environment()
    document = json.loads(env.scope.model_dump_json())
    document["schema_version"] = "unexpected_format"
    with pytest.raises(ValueError):
        load_raw_record(json.dumps(document), RawEvidenceScope)
    context = env.context()
    saved = strict_json_loads(env.sources.contexts[context.context_id])
    assert "schema_version" not in saved
    with pytest.raises(ValueError):
        load_raw_record(json.dumps({**saved, "schema_version": "unexpected_format"}), RawDtContext)
    unsafe = env.scope.model_copy(update={"extra": "not admitted"})
    with pytest.raises(ValueError):
        verify_raw_evidence(unsafe, env.evidence)
    evidence_reader = MemoryEvidenceReader()
    evidence_reader.records += evidence_reader.records
    with pytest.raises(ValueError):
        bind_raw_evidence(evidence_reader.key, evidence_reader)


@pytest.mark.parametrize(
    "change",
    [
        "sop-bytes",
        "step",
        "missing-evaluation",
        "evaluation-reference",
        "missing-context-reader",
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
    elif change == "missing-context-reader":
        env.service.contexts = None
    else:

        class Unavailable:
            def sop_json(self, selected: object) -> None:
                return None

            def evaluation_json(self, selected: object) -> bytes:
                return env.sources.evaluations[reference.evaluation_id]

        env.service.sources = Unavailable()
    with pytest.raises(RawSourceError):
        env.service.check_saved_context(reference)


def test_source_errors_and_nonbytes_are_not_missing_findings() -> None:
    evidence_reader = MemoryEvidenceReader()

    class DeniedEvidenceReader:
        def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence:
            raise PermissionError("source reader denied access")

    with pytest.raises(PermissionError):
        bind_raw_evidence(evidence_reader.key, DeniedEvidenceReader())

    class Nonbytes:
        def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence:
            return SelectedEvidence(key, (bytearray(evidence_reader.records[0]),))

    with pytest.raises(RawSourceError):
        bind_raw_evidence(evidence_reader.key, Nonbytes())


@pytest.mark.parametrize(
    "document",
    [
        [],
        {"schema_id": "raw_evidence_scope"},
        {"schema_id": "raw_dt_context"},
    ],
)
def test_raw_envelope_and_fields_are_exact(document: object) -> None:
    with pytest.raises((ValueError, ArtifactRejectedError)):
        load_raw_record(json.dumps(document), RawEvidenceScope)


def test_state_readers_reject_raw_source_records() -> None:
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
    env = Environment(sop=procedure, building_map=graph(value=False))
    env.context()
    result = env.service.check_saved_context(env.evaluation())
    finding = result.steps[0].requirements[0]
    assert finding.status == "conflicted" and len(finding.source_refs) == 2
    assert result.steps[0].applicability == SOP_APPLICABILITY_UNKNOWN


def test_invalid_fact_types_do_not_become_unknown() -> None:
    env = Environment(records=[evidence({"samples": [{"flag": "true"}]})])
    with pytest.raises(ArtifactRejectedError):
        env.evaluation()
    env = Environment(sop=sop(), building_map=graph(value="true"))
    env.context()
    with pytest.raises(ArtifactRejectedError):
        env.evaluation()


def test_context_authorization_precedes_source_reads() -> None:
    env = Environment(sop=sop())
    ref = env.context()
    context = env.contexts.check_saved_context(ref)
    env.policy.current = None

    class NoRead:
        def map_json(self, identity: object) -> bytes:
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


def test_current_access_cannot_reuse_a_saved_result_from_old_sources() -> None:
    env = Environment(sop=sop())
    reference = env.context(max_age_ms=1000)
    context = env.contexts.check_saved_context(reference)
    assert context.result.resolution_status == "stale" and context.result.scope_complete
    permission = context.permission
    env.policy.current = permission.model_copy(
        update={"access": permission.access.model_copy(update={"scope_complete": False})}
    )

    assert env.contexts.check_saved_context(reference) == context
    with pytest.raises(
        RawSourceError, match="Current permission does not cover the saved map result"
    ) as denied:
        env.contexts.check_current_context(reference)
    assert denied.value.code == RAW_PERMISSION_DENIED


def test_raw_fact_shape_and_duplicate_selection_are_rejected() -> None:
    from incident_platform.sop.raw_evaluation import RawFactFinding, RawFactSource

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
            reason_code=KNOWN_VALUE,
        )
    with pytest.raises(ValueError):
        RawFactFinding(
            requirement_id="requirement",
            status="known",
            value=True,
            source_refs=(),
            reason_code=KNOWN_VALUE,
        )
    env = Environment()
    env.context()
    with pytest.raises(ValueError):
        RawSourceSelection.model_validate(
            {**env.selection.model_dump(), "contexts": env.selection.contexts * 2}
        )


def test_evidence_count_limit_is_checked_before_parsing() -> None:
    from incident_platform.contracts.raw_evidence import MAX_RAW_EVIDENCE_RECORDS

    evidence_reader = MemoryEvidenceReader()
    evidence_reader.records = (b"not JSON",) * (MAX_RAW_EVIDENCE_RECORDS + 1)
    with pytest.raises(RawSourceError) as rejected:
        bind_raw_evidence(evidence_reader.key, evidence_reader)
    assert rejected.value.code == "RAW_SELECTION_LIMIT"


@pytest.mark.parametrize("failure", ["context", "saved-map", "historical-permission"])
def test_raw_source_lookup_rejects_missing_saved_graph_or_changed_permission(failure: str) -> None:
    env = Environment(sop=sop())
    reference = env.context()
    if failure == "context":
        env.sources.contexts.clear()
    elif failure == "saved-map":

        class MissingMapMetadata:
            def map_json(self, identity: object) -> None:
                return None

            def context_json(self, ref: object) -> bytes:
                return env.sources.contexts[reference.context_id]

        env.contexts.sources = MissingMapMetadata()
    else:
        assert env.policy.historical is not None
        env.policy.historical = env.policy.historical.model_copy(
            update={"policy_id": "different_access_policy"}
        )
    with pytest.raises(RawSourceError):
        env.contexts.check_saved_context(reference)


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
def test_saved_context_cannot_substitute_boolean_and_numeric_facts(
    original: bool | float,
    replacement: bool | float,
) -> None:
    """The actual raw context service must reprove typed sources, not Python equality."""
    env = Environment(sop=sop(), building_map=graph(value=original))
    reference = env.context()
    if type(original) is bool:
        before = env.service.check_saved_context(env.evaluation())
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
        env.contexts.check_saved_context(changed_ref)
    with pytest.raises(RawSourceError, match="independent recomputation"):
        env.evaluation()  # The downstream SOP consumer must not receive a known boolean.


@pytest.mark.parametrize("number", [0, 1])
def test_context_hash_matches_for_equal_numbers(number: int) -> None:
    env = Environment(sop=sop(), building_map=graph(value=number))
    reference = env.context()
    document = json.loads(env.sources.contexts[reference.context_id])
    for entity in document["result"]["entities"]:
        entity["attributes"]["sample"]["value"] = float(number)
    equivalent = RawDtContext.model_validate(document)
    assert raw_context_reference(equivalent) == reference
    env.sources.contexts[reference.context_id] = equivalent.model_dump_json().encode()
    assert env.contexts.check_saved_context(reference) == equivalent
    with pytest.raises(ArtifactRejectedError):
        env.evaluation()  # Neither numeric encoding becomes a boolean SOP fact.


def test_source_comparison_keeps_list_order_and_ignores_set_order() -> None:
    import rfc8785

    from incident_platform.contracts.raw_evidence import raw_documents_equal, raw_record_json_bytes

    evidence_reader = MemoryEvidenceReader([evidence({}, suffix="a"), evidence({}, suffix="b")])
    scope = bind_raw_evidence(evidence_reader.key, evidence_reader)
    reordered = scope.model_copy(update={"evidence": tuple(reversed(scope.evidence))})
    assert not raw_documents_equal(scope, reordered)
    env = Environment(sop=sop())
    reference = env.context()
    context = env.contexts.check_saved_context(reference)
    permission = context.permission
    document = permission.model_dump(mode="json")
    document["access"]["permitted_entity_ids"].reverse()
    same_set = RawContextPermission.model_validate(document)
    assert raw_documents_equal(permission, same_set)
    assert not raw_documents_equal(scope, permission)
    assert raw_record_json_bytes(context) == rfc8785.dumps(context.model_dump(mode="json"))
    # The comparison uses RFC 8785 bytes and hashes the same fields.
    assert sha256(raw_record_json_bytes(context)).hexdigest() == reference.artifact_sha256
