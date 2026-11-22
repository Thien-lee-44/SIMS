"""Immutable component models for ``incident_state@1.0.0``.

The component boundary follows SDP v1.1 §4.3–§4.4 and ADR 0002. It models
facts and explicit uncertainty only; delta application, persistence and hashing
remain separate STATE issues.
"""

from collections import defaultdict
from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt, model_validator

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.contracts.text import NonBlankText

INCIDENT_STATE_SCHEMA_ID = "incident_state"
INCIDENT_STATE_SCHEMA_VERSION = "1.0.0"
SUPPORTED_INCIDENT_STATE_SCHEMA_VERSIONS = frozenset({INCIDENT_STATE_SCHEMA_VERSION})

RoutingCounter = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]
SopIdentity = tuple[str, str, str]
DigitalTwinIdentity = tuple[str, str]


class _FrozenModel(BaseModel):
    """Shared strict, immutable configuration for state contract components."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class EvidenceReference(_FrozenModel):
    """An EvidenceRecord identity scoped to the run that registered it."""

    run_id: StableId
    evidence_id: StableId


EvidenceReferenceSet = Annotated[tuple[EvidenceReference, ...], AfterValidator(reject_duplicates)]


class SopStepReference(_FrozenModel):
    sop_id: StableId
    sop_data_version: StableId
    step_id: StableId


class DigitalTwinReference(_FrozenModel):
    dt_snapshot_id: StableId
    dt_snapshot_version: StableId
    entity_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    relation_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]

    @model_validator(mode="after")
    def _require_context_member(self) -> Self:
        if not (self.entity_ids or self.relation_ids):
            raise_violations(
                [
                    ContractViolation(
                        "EMPTY_DT_REFERENCE",
                        (),
                        "Digital Twin reference requires an entity or relation",
                    )
                ]
            )
        return self


class Hypothesis(_FrozenModel):
    """A stated incident hypothesis and its current explicitly recorded assessment."""

    hypothesis_id: StableId
    statement: NonBlankText
    assessment: Literal["unknown", "supported", "contradicted"]
    evidence_refs: EvidenceReferenceSet

    @model_validator(mode="after")
    def _require_evidence_for_assessment(self) -> Self:
        if self.assessment != "unknown" and not self.evidence_refs:
            raise_violations(
                [
                    ContractViolation(
                        "MISSING_ASSESSMENT_EVIDENCE",
                        ("evidence_refs",),
                        "a supported or contradicted hypothesis requires evidence",
                    )
                ]
            )
        return self


class EvidenceResolutionBasis(_FrozenModel):
    kind: Literal["evidence", "duplicate_or_invalid_record"]
    evidence_ref: EvidenceReference


class SopResolutionBasis(_FrozenModel):
    kind: Literal["sop"]
    sop_id: StableId
    sop_data_version: StableId
    step_id: StableId


class DigitalTwinResolutionBasis(_FrozenModel):
    kind: Literal["digital_twin"]
    dt_snapshot_id: StableId
    dt_snapshot_version: StableId
    entity_id: StableId


class OperatorResolutionBasis(_FrozenModel):
    kind: Literal["operator"]
    decision_id: StableId


ResolutionBasis = Annotated[
    EvidenceResolutionBasis
    | SopResolutionBasis
    | DigitalTwinResolutionBasis
    | OperatorResolutionBasis,
    Field(discriminator="kind"),
]


class Conflict(_FrozenModel):
    """Incompatible propositions, their evidence, and optional recorded resolution basis."""

    conflict_id: StableId
    propositions: Annotated[
        tuple[NonBlankText, ...], Field(min_length=2), AfterValidator(reject_duplicates)
    ]
    evidence_refs: Annotated[EvidenceReferenceSet, Field(min_length=1)]
    status: Literal["unresolved", "resolved"]
    resolution_basis: ResolutionBasis | None

    @model_validator(mode="after")
    def _require_basis_for_resolution(self) -> Self:
        violations: list[ContractViolation] = []
        if self.status == "resolved" and self.resolution_basis is None:
            violations.append(
                ContractViolation(
                    "MISSING_RESOLUTION_BASIS",
                    ("resolution_basis",),
                    "a resolved conflict requires an auditable basis",
                )
            )
        if self.status == "unresolved" and self.resolution_basis is not None:
            violations.append(
                ContractViolation(
                    "UNEXPECTED_RESOLUTION_BASIS",
                    ("resolution_basis",),
                    "an unresolved conflict cannot have a resolution basis",
                )
            )
        raise_violations(violations)
        return self


class MandatoryMissingInformation(_FrozenModel):
    """An unanswered condition that is mandatory for further automated progress."""

    missing_information_id: StableId
    question: NonBlankText
    required_by: NonBlankText
    candidate_source_or_tool_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class SopApplicability(_FrozenModel):
    """The deterministic applicability result for one versioned SOP step."""

    sop_id: StableId
    sop_data_version: StableId
    step_id: StableId
    applicability: Literal["applicable", "not_applicable", "unknown"]
    reason: NonBlankText


class DigitalTwinContextReference(_FrozenModel):
    """One versioned Digital Twin context item linked to the state."""

    dt_snapshot_id: StableId
    dt_snapshot_version: StableId
    entity_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    relation_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    resolution_status: Literal["resolved", "unresolved", "ambiguous", "stale"]

    @model_validator(mode="after")
    def _require_resolved_context_member(self) -> Self:
        if self.resolution_status == "resolved" and not (self.entity_ids or self.relation_ids):
            raise_violations(
                [
                    ContractViolation(
                        "EMPTY_RESOLVED_DT_CONTEXT",
                        (),
                        "resolved Digital Twin context requires an entity or relation",
                    )
                ]
            )
        return self


class PlanStep(_FrozenModel):
    """One ordered, proposed step in the current plan."""

    plan_step_id: StableId
    description: NonBlankText
    evidence_refs: EvidenceReferenceSet
    sop_refs: Annotated[tuple[SopStepReference, ...], AfterValidator(reject_duplicates)]
    digital_twin_refs: Annotated[
        tuple[DigitalTwinReference, ...], AfterValidator(reject_duplicates)
    ]


class RecommendationVerification(_FrozenModel):
    """The latest proposed recommendation and its independent verification result."""

    recommendation_id: StableId
    summary: NonBlankText
    verification_status: Literal["supported", "unsupported", "uncertain"]
    evidence_refs: EvidenceReferenceSet

    @model_validator(mode="after")
    def _require_evidence_for_supported_recommendation(self) -> Self:
        if self.verification_status == "supported" and not self.evidence_refs:
            raise_violations(
                [
                    ContractViolation(
                        "MISSING_VERIFICATION_EVIDENCE",
                        ("evidence_refs",),
                        "a supported recommendation requires evidence",
                    )
                ]
            )
        return self


class RiskSeverity(_FrozenModel):
    """Explicit v1 placeholder until a reviewed business-risk rule is available."""

    assessment: Literal["unknown"]


class RoutingMetadata(_FrozenModel):
    """Version/routing metadata without imposing unapproved B4 routing bounds."""

    rules_version: StableId
    retrieval_count: RoutingCounter
    replan_count: RoutingCounter


class IncidentState(_FrozenModel):
    """The authoritative, immutable knowledge-state shape for one incident version."""

    schema_id: Literal["incident_state"]
    schema_version: Literal["1.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    hypotheses: tuple[Hypothesis, ...]
    evidence_refs: EvidenceReferenceSet
    conflicts: tuple[Conflict, ...]
    mandatory_missing_information: tuple[MandatoryMissingInformation, ...]
    sop_applicability: tuple[SopApplicability, ...]
    digital_twin_context_refs: Annotated[
        tuple[DigitalTwinContextReference, ...], AfterValidator(reject_duplicates)
    ]
    current_plan: tuple[PlanStep, ...]
    recommendation_verification: RecommendationVerification | None
    risk_severity: RiskSeverity
    routing_metadata: RoutingMetadata

    @model_validator(mode="after")
    def _check_component_identities_and_run_scope(self) -> Self:
        violations: list[ContractViolation] = []
        _append_duplicate_id_violations(violations, self.hypotheses, "hypothesis_id", "hypotheses")
        _append_duplicate_id_violations(violations, self.conflicts, "conflict_id", "conflicts")
        _append_duplicate_id_violations(
            violations,
            self.mandatory_missing_information,
            "missing_information_id",
            "mandatory_missing_information",
        )
        _append_duplicate_id_violations(
            violations, self.current_plan, "plan_step_id", "current_plan"
        )
        _append_duplicate_sop_step_violations(violations, self.sop_applicability)
        sop_applicability = {
            _sop_identity(item): item.applicability for item in self.sop_applicability
        }
        digital_twin_context = _index_digital_twin_context(self.digital_twin_context_refs)
        for index, reference in enumerate(self.evidence_refs):
            if reference.run_id != self.run_id:
                violations.append(
                    ContractViolation(
                        "CROSS_RUN_EVIDENCE_REFERENCE",
                        ("evidence_refs", index, "run_id"),
                        "evidence reference run_id must match the IncidentState run_id",
                    )
                )
        declared = set(self.evidence_refs)
        for index, hypothesis in enumerate(self.hypotheses):
            _append_undeclared_evidence_violations(
                violations, hypothesis.evidence_refs, declared, ("hypotheses", index)
            )
        for index, conflict in enumerate(self.conflicts):
            conflict_evidence = set(conflict.evidence_refs)
            _append_undeclared_evidence_violations(
                violations, conflict.evidence_refs, declared, ("conflicts", index)
            )
            if isinstance(conflict.resolution_basis, EvidenceResolutionBasis):
                _append_undeclared_evidence_violations(
                    violations,
                    (conflict.resolution_basis.evidence_ref,),
                    declared,
                    ("conflicts", index, "resolution_basis"),
                    field_name="evidence_ref",
                )
                _append_conflict_evidence_basis_violation(
                    violations,
                    conflict.resolution_basis,
                    conflict_evidence,
                    index,
                )
            if isinstance(conflict.resolution_basis, SopResolutionBasis):
                _append_sop_basis_violation(
                    violations, conflict.resolution_basis, sop_applicability, index
                )
            if isinstance(conflict.resolution_basis, DigitalTwinResolutionBasis):
                _append_dt_basis_violation(
                    violations,
                    conflict.resolution_basis,
                    digital_twin_context,
                    index,
                )
        for index, step in enumerate(self.current_plan):
            _append_undeclared_evidence_violations(
                violations, step.evidence_refs, declared, ("current_plan", index)
            )
            _append_plan_context_violations(
                violations,
                step,
                sop_applicability,
                digital_twin_context,
                index,
            )
        if self.recommendation_verification is not None:
            _append_undeclared_evidence_violations(
                violations,
                self.recommendation_verification.evidence_refs,
                declared,
                ("recommendation_verification",),
            )
        raise_violations(violations)
        return self


def _append_duplicate_id_violations(
    violations: list[ContractViolation],
    components: tuple[object, ...],
    field_name: str,
    location: str,
) -> None:
    seen: set[object] = set()
    for index, component in enumerate(components):
        identifier = getattr(component, field_name)
        if identifier in seen:
            violations.append(
                ContractViolation(
                    "DUPLICATE_COMPONENT_ID",
                    (location, index, field_name),
                    f"duplicate {field_name}",
                )
            )
        seen.add(identifier)


def _append_duplicate_sop_step_violations(
    violations: list[ContractViolation], items: tuple[SopApplicability, ...]
) -> None:
    seen: set[tuple[str, str, str]] = set()
    for index, item in enumerate(items):
        identifier = (item.sop_id, item.sop_data_version, item.step_id)
        if identifier in seen:
            violations.append(
                ContractViolation(
                    "DUPLICATE_SOP_STEP",
                    ("sop_applicability", index),
                    "duplicate SOP version and step",
                )
            )
        seen.add(identifier)


def _sop_identity(item: SopApplicability | SopStepReference) -> SopIdentity:
    return (item.sop_id, item.sop_data_version, item.step_id)


def _index_digital_twin_context(
    contexts: tuple[DigitalTwinContextReference, ...],
) -> dict[
    DigitalTwinIdentity,
    list[tuple[frozenset[str], frozenset[str], str]],
]:
    indexed: defaultdict[
        DigitalTwinIdentity,
        list[tuple[frozenset[str], frozenset[str], str]],
    ] = defaultdict(list)
    for item in contexts:
        indexed[(item.dt_snapshot_id, item.dt_snapshot_version)].append(
            (frozenset(item.entity_ids), frozenset(item.relation_ids), item.resolution_status)
        )
    return dict(indexed)


def _append_undeclared_evidence_violations(
    violations: list[ContractViolation],
    references: tuple[EvidenceReference, ...],
    declared: set[EvidenceReference],
    prefix: tuple[str | int, ...],
    *,
    field_name: str = "evidence_refs",
) -> None:
    for index, reference in enumerate(references):
        if reference not in declared:
            suffix: tuple[str | int, ...]
            if field_name == "evidence_ref":
                suffix = (field_name,)
            else:
                suffix = (field_name, index)
            violations.append(
                ContractViolation(
                    "UNDECLARED_EVIDENCE_REFERENCE",
                    prefix + suffix,
                    "evidence reference must be declared in IncidentState.evidence_refs",
                )
            )


def _append_sop_basis_violation(
    violations: list[ContractViolation],
    basis: SopResolutionBasis,
    applicability: Mapping[SopIdentity, str],
    conflict_index: int,
) -> None:
    identity = (basis.sop_id, basis.sop_data_version, basis.step_id)
    if identity not in applicability:
        violations.append(
            ContractViolation(
                "UNDECLARED_SOP_RESOLUTION_BASIS",
                ("conflicts", conflict_index, "resolution_basis"),
                "SOP resolution basis must resolve to state SOP applicability",
            )
        )


def _append_dt_basis_violation(
    violations: list[ContractViolation],
    basis: DigitalTwinResolutionBasis,
    contexts: Mapping[
        DigitalTwinIdentity,
        list[tuple[frozenset[str], frozenset[str], str]],
    ],
    conflict_index: int,
) -> None:
    declared = any(
        basis.entity_id in entities
        for entities, _relations, _status in contexts.get(
            (basis.dt_snapshot_id, basis.dt_snapshot_version), []
        )
    )
    if not declared:
        violations.append(
            ContractViolation(
                "UNDECLARED_DT_RESOLUTION_BASIS",
                ("conflicts", conflict_index, "resolution_basis"),
                "Digital Twin resolution basis must resolve to state DT context",
            )
        )


def _append_plan_context_violations(
    violations: list[ContractViolation],
    step: PlanStep,
    applicability: Mapping[SopIdentity, str],
    contexts: Mapping[
        DigitalTwinIdentity,
        list[tuple[frozenset[str], frozenset[str], str]],
    ],
    step_index: int,
) -> None:
    for reference_index, reference in enumerate(step.sop_refs):
        identity = _sop_identity(reference)
        if identity not in applicability:
            violations.append(
                ContractViolation(
                    "UNDECLARED_PLAN_SOP_REFERENCE",
                    ("current_plan", step_index, "sop_refs", reference_index),
                    "plan SOP reference must resolve to state SOP applicability",
                )
            )
        elif applicability[identity] != "applicable":
            violations.append(
                ContractViolation(
                    "PLAN_STEP_NOT_PERMITTED",
                    ("current_plan", step_index, "sop_refs", reference_index),
                    f"the plan cites an SOP step evaluated as {applicability[identity]}",
                )
            )
    for reference_index, dt_reference in enumerate(step.digital_twin_refs):
        wanted_entities = set(dt_reference.entity_ids)
        wanted_relations = set(dt_reference.relation_ids)
        candidates = contexts.get(
            (dt_reference.dt_snapshot_id, dt_reference.dt_snapshot_version), []
        )
        matching_statuses = {
            status
            for entities, relations, status in candidates
            if wanted_entities <= entities and wanted_relations <= relations
        }
        location = ("current_plan", step_index, "digital_twin_refs", reference_index)
        if not matching_statuses:
            violations.append(
                ContractViolation(
                    "UNDECLARED_PLAN_DT_REFERENCE",
                    location,
                    "plan DT reference must resolve to state DT context",
                )
            )
        elif "resolved" not in matching_statuses:
            violations.append(
                ContractViolation(
                    "PLAN_CONTEXT_NOT_RESOLVED",
                    location,
                    "the plan cites Digital Twin context that is not resolved",
                )
            )


def _append_conflict_evidence_basis_violation(
    violations: list[ContractViolation],
    basis: EvidenceResolutionBasis,
    conflict_evidence: set[EvidenceReference],
    conflict_index: int,
) -> None:
    location = ("conflicts", conflict_index, "resolution_basis", "evidence_ref")
    if basis.kind == "evidence" and basis.evidence_ref in conflict_evidence:
        violations.append(
            ContractViolation(
                "CIRCULAR_RESOLUTION_BASIS",
                location,
                "evidence that resolves a conflict must not be one of its own records",
            )
        )
    if basis.kind == "duplicate_or_invalid_record" and basis.evidence_ref not in conflict_evidence:
        violations.append(
            ContractViolation(
                "INVALID_RECORD_NOT_IN_CONFLICT",
                location,
                "a duplicate or invalid record must be one of the conflict's records",
            )
        )


def initial_state_violations(state: IncidentState) -> list[ContractViolation]:
    """Return rules specific to a version-zero replay root.

    These rules intentionally remain outside the model: later trusted snapshots may
    contain conclusions that were established by audited transitions.
    """
    violations: list[ContractViolation] = []
    for index, hypothesis in enumerate(state.hypotheses):
        if hypothesis.assessment != "unknown":
            violations.append(
                ContractViolation(
                    "INVALID_INITIAL_HYPOTHESIS_ASSESSMENT",
                    ("hypotheses", index, "assessment"),
                    "version-zero hypotheses must have an unknown assessment",
                )
            )
    for index, conflict in enumerate(state.conflicts):
        if conflict.status != "unresolved":
            violations.append(
                ContractViolation(
                    "INVALID_INITIAL_CONFLICT_STATUS",
                    ("conflicts", index, "status"),
                    "version-zero conflicts must be unresolved",
                )
            )
    for index, applicability in enumerate(state.sop_applicability):
        if applicability.applicability != "unknown":
            violations.append(
                ContractViolation(
                    "INVALID_INITIAL_SOP_APPLICABILITY",
                    ("sop_applicability", index, "applicability"),
                    "version-zero SOP applicability must be unknown",
                )
            )
    if state.current_plan:
        violations.append(
            ContractViolation(
                "UNEXPECTED_INITIAL_PLAN",
                ("current_plan",),
                "a version-zero state cannot contain a proposed plan",
            )
        )
    if state.recommendation_verification is not None:
        violations.append(
            ContractViolation(
                "UNEXPECTED_INITIAL_RECOMMENDATION",
                ("recommendation_verification",),
                "a version-zero state cannot contain a recommendation",
            )
        )
    if state.routing_metadata.retrieval_count or state.routing_metadata.replan_count:
        violations.append(
            ContractViolation(
                "NONZERO_INITIAL_ROUTING_COUNTER",
                ("routing_metadata",),
                "version-zero routing counters must be zero",
            )
        )
    return violations
