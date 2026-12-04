"""Check procedure steps using evidence without incident state."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, StrictBool, model_validator

from incident_platform.contracts.artifact_references import (
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    ArtifactHash,
    JsonFormat,
    Sha256Algorithm,
    SopSourceRef,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.map_check_codes import (
    CONTEXT_UNUSABLE,
    RAW_CONTEXT_MISMATCH,
    RAW_CONTEXT_UNAVAILABLE,
)
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import (
    KNOWN_VALUE,
    SOURCE_CONFLICT,
    SOURCE_EXPLICIT_UNKNOWN,
    SOURCE_MISSING,
    SOURCE_POLICY_UNAVAILABLE,
)
from incident_platform.contracts.raw_evidence import (
    Digest,
    RawEvidenceReader,
    RawEvidenceScope,
    RawRecord,
    RawSourceError,
    load_raw_record,
    raw_documents_equal,
    raw_record_digest,
    verify_raw_evidence,
)
from incident_platform.contracts.reply_check_codes import RAW_EVALUATION_MISMATCH
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.map_model import KnownAttribute
from incident_platform.digital_twin.raw_context import (
    RawContextService,
    RawDtContext,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.digital_twin.result_status import MAP_RESOLVED
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import (
    CompoundPredicate,
    DtAttributeSourceSpec,
    EqualsPredicate,
    EvidenceFieldSourceSpec,
    LiteralPredicate,
    Predicate,
    SopRequirement,
)
from incident_platform.sop.dt_facts import _typed_value
from incident_platform.sop.evaluation_checks import all_truth
from incident_platform.sop.evaluation_sources import (
    SOP_TRUTH_FALSE,
    SOP_TRUTH_TRUE,
    SOP_TRUTH_UNKNOWN,
    SOURCE_FACT_UNKNOWN,
    EvidenceFieldRef,
    Truth,
)
from incident_platform.sop.evidence_facts import _ABSENT, _decode, _Known, _select
from incident_platform.sop.predicates import compound_truth, equality_truth


class SopCheckKind(StrEnum):
    EVIDENCE = "evidence_procedure_check"
    EVIDENCE_LOCATION = "evidence_location_check"
    STATE_LOCATION = "state_location_check"


class SopCheckHashFields(StrEnum):
    DOCUMENT = "procedure_check_document"


class RawSourceSelection(RawRecord):
    scope: RawEvidenceScope
    sop: SopSourceRef
    step_ids: Annotated[tuple[StableId, ...], Field(min_length=1)]
    contexts: tuple[RawDtContextRef, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len(set(self.step_ids)) != len(self.step_ids) or len(
            {ref.context_id for ref in self.contexts}
        ) != len(self.contexts):
            raise ValueError("raw source selection contains duplicates")
        return self


class RawFactSource(RawRecord):
    kind: Literal["evidence_field", "dt_attribute"]
    evidence: EvidenceFieldRef | None
    context: RawDtContextRef | None
    entity_id: StableId | None
    attribute_id: StableId | None

    @model_validator(mode="after")
    def _shape(self) -> Self:
        evidence = self.kind == "evidence_field"
        if evidence != (self.evidence is not None) or any(
            (value is not None) == evidence
            for value in (self.context, self.entity_id, self.attribute_id)
        ):
            raise ValueError("raw fact source fields differ from source kind")
        return self


class RawFactFinding(RawRecord):
    requirement_id: StableId
    status: Literal["known", "unknown", "missing", "conflicted"]
    value: StrictBool | NonBlankText | None
    source_refs: tuple[RawFactSource, ...]
    reason_code: Literal[
        "KNOWN_VALUE",
        "SOURCE_EXPLICIT_UNKNOWN",
        "SOURCE_MISSING",
        "SOURCE_CONFLICT",
        "CONTEXT_UNUSABLE",
        "SOURCE_POLICY_UNAVAILABLE",
    ]

    @model_validator(mode="after")
    def _value(self) -> Self:
        if (self.status == "known") != (self.value is not None):
            raise ValueError("only a known raw finding carries a value")
        if self.status == "known" and not self.source_refs:
            raise ValueError("known raw finding requires independently verified sources")
        return self


class RawStepFinding(RawRecord):
    step_id: StableId
    requirements: tuple[RawFactFinding, ...]
    predicate_result: Truth
    mandatory_unknown: tuple[StableId, ...]
    applicability: Literal["applicable", "not_applicable", "unknown"]
    transition_results: tuple[tuple[StableId, Truth], ...]


class RawSopEvaluation(RawRecord):
    schema_id: Literal[SopCheckKind.EVIDENCE]
    evaluation_id: StableId
    selection: RawSourceSelection
    steps: tuple[RawStepFinding, ...]


class RawSopEvaluationRef(RawRecord):
    schema_id: Literal[SopCheckKind.EVIDENCE]
    evaluation_id: StableId
    artifact_sha256: Digest
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal[SopCheckHashFields.DOCUMENT]


def raw_evaluation_reference(evaluation: RawSopEvaluation) -> RawSopEvaluationRef:
    checked = RawSopEvaluation.model_validate(evaluation)
    return RawSopEvaluationRef(
        schema_id=SopCheckKind.EVIDENCE,
        evaluation_id=checked.evaluation_id,
        artifact_sha256=raw_record_digest(checked),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
        hash_fields=SopCheckHashFields.DOCUMENT,
    )


class RawSopSources(Protocol):
    def sop_json(self, reference: SopSourceRef) -> bytes | None: ...
    def evaluation_json(self, reference: RawSopEvaluationRef) -> bytes | None:
        """Read the saved check for this evidence selection."""
        ...


def _truth(predicate: Predicate, values: Mapping[str, RawFactFinding]) -> Truth:
    # Same authored AST and strong-Kleene core as State evaluation; no State facade.
    if isinstance(predicate, LiteralPredicate):
        return SOP_TRUTH_TRUE if predicate.value else SOP_TRUTH_FALSE
    if isinstance(predicate, EqualsPredicate):
        fact = values[predicate.requirement_id]
        if fact.status != "known":
            return SOP_TRUTH_UNKNOWN
        assert fact.value is not None
        return equality_truth(fact.value, predicate.expected)
    if isinstance(predicate, CompoundPredicate):
        children = [_truth(child, values) for child in predicate.operands]
        return compound_truth(predicate.op, children)
    return compound_truth("not", (_truth(predicate.operand, values),))


@dataclass(frozen=True)
class _Observation:
    reference: RawFactSource
    value: bool | str | None
    status: Literal["known", "unknown", "missing", "unusable"]


def _finding(requirement: SopRequirement, observations: list[_Observation]) -> RawFactFinding:
    selected = {observation.reference: observation for observation in observations}
    known = [o.value for o in selected.values() if o.status == "known"]
    values = {(type(value), value) for value in known}
    statuses = {o.status for o in selected.values()}
    if len(values) > 1:
        status, reason, value = "conflicted", SOURCE_CONFLICT, None
    elif "unusable" in statuses:
        status, reason, value = SOURCE_FACT_UNKNOWN, CONTEXT_UNUSABLE, None
    elif SOURCE_FACT_UNKNOWN in statuses:
        status, reason, value = SOURCE_FACT_UNKNOWN, SOURCE_EXPLICIT_UNKNOWN, None
    elif known:
        status, reason, value = "known", KNOWN_VALUE, known[0]
    else:
        status, reason, value = "missing", SOURCE_MISSING, None
    refs = tuple(
        o.reference for o in selected.values() if status == "missing" or o.status != "missing"
    )
    return RawFactFinding.model_validate(
        {
            "requirement_id": requirement.requirement_id,
            "status": status,
            "value": value,
            "source_refs": refs,
            "reason_code": reason,
        }
    )


class RawSourceService:
    """Evaluate procedure rules against the evidence and context readers set up by the app.

    Each request selects data through those readers and their access rules.
    Recompute saved evaluations from the original sources. State changes and
    output approval use separate checks.
    """

    def __init__(
        self,
        *,
        evidence: RawEvidenceReader,
        sources: RawSopSources,
        contexts: RawContextService | None,
    ) -> None:
        self.evidence, self.sources, self.contexts = evidence, sources, contexts

    def evaluate(self, evaluation_id: str, selection: RawSourceSelection) -> RawSopEvaluation:
        selected = RawSourceSelection.model_validate(selection)
        records = verify_raw_evidence(selected.scope, self.evidence)
        raw = self.sources.sop_json(SopSourceRef.model_validate(selected.sop))
        if type(raw) is not bytes:
            raise RawSourceError("RAW_SOP_UNAVAILABLE", "independent SOP bytes unavailable")
        sop = load_sop_definition_json(raw)
        if (sop.sop_id, sop.step_set) != (
            selected.sop.sop_id,
            selected.sop.step_set,
        ) or (ArtifactHash(**asdict(hash_sop_definition(sop))) != selected.sop.artifact_hash):
            raise RawSourceError("RAW_SOP_MISMATCH", "SOP differs from exact selected source")
        steps = {step.step_id: step for step in sop.steps}
        if not set(selected.step_ids).issubset(steps):
            raise RawSourceError("RAW_STEP_UNAVAILABLE", "selected SOP step does not exist")
        contexts: list[tuple[RawDtContextRef, RawDtContext]] = []
        for reference in selected.contexts:
            if self.contexts is None:
                raise RawSourceError(
                    RAW_CONTEXT_UNAVAILABLE, "installed raw context service required"
                )
            context = RawDtContext.model_validate(
                self.contexts.check_saved_context(
                    RawDtContextRef.model_validate(reference),
                )
            )
            if not raw_documents_equal(
                raw_context_reference(context), reference
            ) or not raw_documents_equal(context.request.scope, selected.scope):
                raise RawSourceError(
                    RAW_CONTEXT_MISMATCH, "The context uses a different set of evidence."
                )
            contexts.append((reference, context))
        if len({context.request.query.map_ref for _, context in contexts}) > 1:
            raise RawSourceError(
                RAW_CONTEXT_MISMATCH, "Use a single Digital Twin map for each procedure check."
            )
        results = []
        for identity in selected.step_ids:
            step = steps[identity]
            findings = tuple(
                self._fact(requirement, selected, records, contexts)
                for requirement in step.requirements
            )
            by_id = {finding.requirement_id: finding for finding in findings}
            guards = tuple(
                r.requirement_id
                for r in step.requirements
                if r.mandatory and by_id[r.requirement_id].status != "known"
            )
            predicate = _truth(step.applicability, by_id)
            authority: list[Truth] = [SOP_TRUTH_UNKNOWN for r in step.requirements if r.kind == "authority"]
            truth: Truth = SOP_TRUTH_UNKNOWN if guards else all_truth([predicate, *authority])
            results.append(
                RawStepFinding(
                    step_id=identity,
                    requirements=findings,
                    predicate_result=predicate,
                    mandatory_unknown=guards,
                    applicability=SOP_APPLIES
                    if truth == SOP_TRUTH_TRUE
                    else SOP_DOES_NOT_APPLY
                    if truth == SOP_TRUTH_FALSE
                    else SOP_APPLICABILITY_UNKNOWN,
                    transition_results=tuple(
                        (
                            t.transition_id,
                            SOP_TRUTH_UNKNOWN
                            if guards
                            else all_truth(
                                [truth, _truth(t.condition, by_id), *authority],
                            ),
                        )
                        for t in step.transitions
                    ),
                )
            )
        return RawSopEvaluation(
            schema_id=SopCheckKind.EVIDENCE,
            evaluation_id=evaluation_id,
            selection=selected,
            steps=tuple(results),
        )

    def check_saved_context(self, reference: RawSopEvaluationRef) -> RawSopEvaluation:
        ref = RawSopEvaluationRef.model_validate(reference)
        raw = self.sources.evaluation_json(RawSopEvaluationRef.model_validate(ref))
        if type(raw) is not bytes:
            raise RawSourceError(
                "RAW_EVALUATION_UNAVAILABLE", "independent raw evaluation unavailable"
            )
        saved_evaluation = load_raw_record(raw, RawSopEvaluation)
        if not raw_documents_equal(raw_evaluation_reference(saved_evaluation), ref):
            raise RawSourceError(
                RAW_EVALUATION_MISMATCH, "saved evaluation differs from reference"
            )
        actual = self.evaluate(saved_evaluation.evaluation_id, saved_evaluation.selection)
        if not raw_documents_equal(actual, saved_evaluation):
            raise RawSourceError(
                RAW_EVALUATION_MISMATCH, "raw evaluation differs from independent recomputation"
            )
        return actual

    @staticmethod
    def _fact(
        requirement: SopRequirement,
        selected: RawSourceSelection,
        records: tuple[AnyEvidenceRecord, ...],
        contexts: list[tuple[RawDtContextRef, RawDtContext]],
    ) -> RawFactFinding:
        if requirement.kind == "authority" or (requirement.kind == "context" and not contexts):
            return RawFactFinding(
                requirement_id=requirement.requirement_id,
                status=SOURCE_FACT_UNKNOWN,
                value=None,
                source_refs=(),
                reason_code=SOURCE_POLICY_UNAVAILABLE,
            )
        observations: list[_Observation] = []
        for spec in requirement.source_specs:
            if isinstance(spec, EvidenceFieldSourceSpec):
                for record in records:
                    if record.source_id != spec.source_id:
                        continue
                    reference = EvidenceFieldRef(
                        kind="evidence_field",
                        run_id=selected.scope.selection.run_id,
                        evidence_id=record.evidence_id,
                        payload_path=spec.payload_path,
                        value_encoding=spec.value_encoding,
                    )
                    value = _select(record.payload, spec.payload_path, record.evidence_id)
                    if value is _ABSENT:
                        continue
                    decoded = _decode(value, reference, requirement)
                    observations.append(
                        _Observation(
                            RawFactSource(
                                kind="evidence_field",
                                evidence=reference,
                                context=None,
                                entity_id=None,
                                attribute_id=None,
                            ),
                            decoded.value if isinstance(decoded, _Known) else None,
                            "known" if isinstance(decoded, _Known) else SOURCE_FACT_UNKNOWN,
                        )
                    )
            elif isinstance(spec, DtAttributeSourceSpec):
                for context_ref, context in contexts:
                    if (
                        spec.entity_id
                        not in {
                            context.request.query.target_entity_id,
                            *(e.entity_id for e in context.result.entities),
                        }
                        or spec.attribute_id not in context.request.query.selected_attribute_ids
                    ):
                        continue
                    entity = next(
                        (e for e in context.result.entities if e.entity_id == spec.entity_id), None
                    )
                    attribute = None if entity is None else entity.attributes.get(spec.attribute_id)
                    value = (
                        _typed_value(requirement, attribute.value)
                        if isinstance(attribute, KnownAttribute)
                        else None
                    )
                    observations.append(
                        _Observation(
                            RawFactSource(
                                kind="dt_attribute",
                                evidence=None,
                                context=context_ref,
                                entity_id=spec.entity_id,
                                attribute_id=spec.attribute_id,
                            ),
                            value,
                            "missing"
                            if attribute is None
                            else SOURCE_FACT_UNKNOWN
                            if not isinstance(attribute, KnownAttribute)
                            else "known"
                            if context.result.resolution_status == MAP_RESOLVED
                            else "unusable",
                        )
                    )
        return _finding(requirement, observations)
