"""Join facts from evidence and Digital Twin context for SOP checks."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from incident_platform.contracts.artifact_references import DtContextArtifactRef
from incident_platform.contracts.map_check_codes import (
    AMBIGUOUS_LOCATION,
    CONTEXT_UNUSABLE,
    MISSING_LOCATION,
    MISSING_TARGET,
)
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import (
    FACT_TYPE_MISMATCH,
    INVALID_SOURCE_SPEC,
    KNOWN_VALUE,
    SOURCE_CONFLICT,
    SOURCE_EXPLICIT_UNKNOWN,
    SOURCE_MISSING,
    SOURCE_POLICY_UNAVAILABLE,
)
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.digital_twin.map_model import KnownAttribute, UnknownAttribute
from incident_platform.digital_twin.query_model import GraphSelection
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.digital_twin.result_status import LOCATION_RESOLVED, MAP_RESOLVED
from incident_platform.evidence.model import AnyEvidenceRecord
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
from incident_platform.sop.evaluation_sources import (
    SOP_TRUTH_FALSE,
    SOP_TRUTH_TRUE,
    SOP_TRUTH_UNKNOWN,
    SOURCE_FACT_UNKNOWN,
    DtAttributeRef,
    EvidenceFieldRef,
    Truth,
)
from incident_platform.sop.evidence_facts import _ABSENT, _decode, _Known, _select
from incident_platform.sop.location_definition import (
    CaseProcedureRequirement,
    CaseSourceProcedure,
    DtLocationSourceSpec,
    LocationRequirement,
)
from incident_platform.sop.location_models import (
    CaseFactFinding,
    CaseStepFinding,
    LocationSourceRef,
)
from incident_platform.sop.predicates import compound_truth, equality_truth
from incident_platform.sop.raw_evaluation import RawFactSource

Source = EvidenceFieldRef | DtAttributeRef | RawFactSource | LocationSourceRef


@dataclass(frozen=True)
class ContextObservation:
    reference: DtContextArtifactRef | RawDtContextRef
    result: GraphSelection


@dataclass(frozen=True)
class Observation:
    reference: Source
    status: Literal["known", "unknown", "missing", "unusable"]
    value: bool | str | None


def unknown(requirement: CaseProcedureRequirement) -> CaseFactFinding:
    return CaseFactFinding(
        requirement_id=requirement.requirement_id,
        status=SOURCE_FACT_UNKNOWN,
        value=None,
        source_refs=(),
        conflict_refs=(),
        reason_code=SOURCE_POLICY_UNAVAILABLE,
    )


def combine_findings(requirement: CaseProcedureRequirement, observations: list[Observation]) -> CaseFactFinding:
    by_source = {item.reference: item for item in observations}
    values = {item.value for item in by_source.values() if item.status == "known"}
    statuses = {item.status for item in by_source.values()}
    if len(values) > 1:
        status, reason, value = "conflicted", SOURCE_CONFLICT, None
    elif "unusable" in statuses:
        status, reason, value = SOURCE_FACT_UNKNOWN, CONTEXT_UNUSABLE, None
    elif SOURCE_FACT_UNKNOWN in statuses:
        status, reason, value = SOURCE_FACT_UNKNOWN, SOURCE_EXPLICIT_UNKNOWN, None
    elif values:
        status, reason, value = "known", KNOWN_VALUE, next(iter(values))
    else:
        status, reason, value = "missing", SOURCE_MISSING, None
    return CaseFactFinding.model_validate(
        {
            "requirement_id": requirement.requirement_id,
            "status": status,
            "reason_code": reason,
            "value": value,
            "conflict_refs": (),
            "source_refs": tuple(
                item.reference
                for item in by_source.values()
                if status == "missing" or item.status != "missing"
            ),
        }
    )


def context_fact(
    requirement: CaseProcedureRequirement, contexts: tuple[ContextObservation, ...]
) -> CaseFactFinding:
    if not contexts:
        return unknown(requirement)
    observations = []
    for spec in requirement.source_specs:
        for context in contexts:
            result, ref = context.result, context.reference
            if isinstance(spec, DtLocationSourceSpec) and isinstance(
                requirement, LocationRequirement
            ):
                if (
                    result.query.kind != "location"
                    or result.query.target_entity_id != spec.entity_id
                ):
                    continue
                candidates = tuple(
                    sorted(
                        {
                            c
                            for d in result.issues
                            if d.code == AMBIGUOUS_LOCATION
                            for c in d.candidate_entity_ids
                        }
                    )
                )
                source = LocationSourceRef(
                    kind="dt_location",
                    context=ref,
                    entity_id=spec.entity_id,
                    result_path="location.entity_id",
                    proof_relation_ids=tuple(r.relation_id for r in result.relations),
                    candidate_entity_ids=candidates,
                )
                value = result.location.entity_id if result.location.status == LOCATION_RESOLVED else None
                if value is not None and value not in requirement.value_type.allowed_values:
                    raise RawSourceError(FACT_TYPE_MISMATCH, "location outside declared enum")
                unusable = (
                    any(
                        d.code not in {MISSING_TARGET, MISSING_LOCATION}
                        for d in result.issues
                    )
                    or result.source_age.status != "within_age_limit"
                )
                observations.append(
                    Observation(
                        source,
                        "unusable"
                        if unusable
                        else "known"
                        if result.resolution_status == MAP_RESOLVED and value is not None
                        else "missing",
                        value,
                    )
                )
            elif isinstance(spec, DtAttributeSourceSpec) and isinstance(
                requirement, SopRequirement
            ):
                if spec.attribute_id not in result.query.selected_attribute_ids:
                    continue
                entities = {e.entity_id: e for e in result.entities}
                if spec.entity_id not in {result.query.target_entity_id, *entities}:
                    continue
                entity = entities.get(spec.entity_id)
                attribute = entity.attributes.get(spec.attribute_id) if entity is not None else None
                source_ref: Source = (
                    DtAttributeRef(
                        kind="dt_attribute",
                        context=ref,
                        entity_id=spec.entity_id,
                        attribute_id=spec.attribute_id,
                    )
                    if isinstance(ref, DtContextArtifactRef)
                    else RawFactSource(
                        kind="dt_attribute",
                        evidence=None,
                        context=ref,
                        entity_id=spec.entity_id,
                        attribute_id=spec.attribute_id,
                    )
                )
                attribute_value = (
                    _typed_value(requirement, attribute.value)
                    if isinstance(attribute, KnownAttribute)
                    else None
                )
                observations.append(
                    Observation(
                        source_ref,
                        "missing"
                        if attribute is None
                        else SOURCE_FACT_UNKNOWN
                        if isinstance(attribute, UnknownAttribute)
                        else "known"
                        if result.resolution_status == MAP_RESOLVED
                        else "unusable",
                        attribute_value,
                    )
                )
    return combine_findings(requirement, observations)


def raw_evidence_fact(
    requirement: SopRequirement, records: tuple[AnyEvidenceRecord, ...], run_id: str
) -> CaseFactFinding:
    observations = []
    for spec in requirement.source_specs:
        if not isinstance(spec, EvidenceFieldSourceSpec):
            raise RawSourceError(INVALID_SOURCE_SPEC, "evidence requires field selectors")
        for record in records:
            if record.source_id != spec.source_id:
                continue
            ref = EvidenceFieldRef(
                kind="evidence_field",
                run_id=run_id,
                evidence_id=record.evidence_id,
                payload_path=spec.payload_path,
                value_encoding=spec.value_encoding,
            )
            value = _select(record.payload, spec.payload_path, record.evidence_id)
            if value is _ABSENT:
                continue
            decoded = _decode(value, ref, requirement)
            observations.append(
                Observation(
                    ref,
                    "known" if isinstance(decoded, _Known) else SOURCE_FACT_UNKNOWN,
                    decoded.value if isinstance(decoded, _Known) else None,
                )
            )
    return combine_findings(requirement, observations)


def truth(predicate: Predicate, facts: Mapping[str, CaseFactFinding]) -> Truth:
    if isinstance(predicate, LiteralPredicate):
        return SOP_TRUTH_TRUE if predicate.value else SOP_TRUTH_FALSE
    if isinstance(predicate, EqualsPredicate):
        fact = facts[predicate.requirement_id]
        return (
            equality_truth(fact.value, predicate.expected)
            if fact.status == "known" and (fact.value is not None)
            else SOP_TRUTH_UNKNOWN
        )
    if isinstance(predicate, CompoundPredicate):
        return compound_truth(predicate.op, (truth(p, facts) for p in predicate.operands))
    return compound_truth("not", (truth(predicate.operand, facts),))


def evaluate_steps(
    sop: CaseSourceProcedure,
    step_ids: tuple[str, ...],
    resolve: Callable[[CaseProcedureRequirement], CaseFactFinding],
) -> tuple[CaseStepFinding, ...]:
    steps = {s.step_id: s for s in sop.steps}
    if not set(step_ids).issubset(steps):
        raise RawSourceError("INVALID_STEP_REFERENCE", "selected SOP step does not exist")
    results = []
    unknown_truth: Truth = SOP_TRUTH_UNKNOWN
    for identity in step_ids:
        step = steps[identity]
        findings = tuple(resolve(r) for r in step.requirements)
        facts = {f.requirement_id: f for f in findings}
        guards = tuple(
            r.requirement_id
            for r in step.requirements
            if r.mandatory and facts[r.requirement_id].status != "known"
        )
        predicate = truth(step.applicability, facts)
        combined: Truth = (
            SOP_TRUTH_UNKNOWN
            if guards
            else compound_truth(
                "all",
                (predicate, *(unknown_truth for r in step.requirements if r.kind == "authority")),
            )
        )
        results.append(
            CaseStepFinding(
                step_id=identity,
                requirements=findings,
                predicate_result=predicate,
                mandatory_unknown=guards,
                applicability=SOP_APPLIES
                if combined == SOP_TRUTH_TRUE
                else SOP_DOES_NOT_APPLY
                if combined == SOP_TRUTH_FALSE
                else SOP_APPLICABILITY_UNKNOWN,
                transition_results=tuple(
                    (
                        t.transition_id,
                        SOP_TRUTH_UNKNOWN
                        if guards
                        else compound_truth("all", (combined, truth(t.condition, facts))),
                    )
                    for t in step.transitions
                ),
            )
        )
    return tuple(results)
