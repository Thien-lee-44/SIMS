"""Explicit construction and read-projection boundaries for IncidentState."""

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.state.loader import IncidentStateValidationError
from incident_platform.state.model import (
    Conflict,
    DigitalTwinContextReference,
    EvidenceReference,
    EvidenceReferenceSet,
    Hypothesis,
    IncidentState,
    MandatoryMissingInformation,
    PlanStep,
    RecommendationVerification,
    RiskSeverity,
    RoutingMetadata,
    SopApplicability,
    initial_state_violations,
)


class IncidentStateProjection(BaseModel):
    """Validated in-process projection; it is not a serialized artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    hypotheses: tuple[Hypothesis, ...]
    evidence_refs: EvidenceReferenceSet
    conflicts: tuple[Conflict, ...]
    mandatory_missing_information: tuple[MandatoryMissingInformation, ...]
    sop_applicability: tuple[SopApplicability, ...]
    digital_twin_context_refs: tuple[DigitalTwinContextReference, ...]
    current_plan: tuple[PlanStep, ...]
    recommendation_verification: RecommendationVerification | None
    risk_severity: RiskSeverity
    routing_metadata: RoutingMetadata

    @model_validator(mode="after")
    def _preserve_state_invariants(self) -> "IncidentStateProjection":
        _validate_state_fields(self.model_dump(mode="python"))
        return self


def create_initial_incident_state(
    *,
    run_id: StableId,
    incident_id: StableId,
    hypotheses: tuple[Hypothesis, ...],
    evidence_refs: tuple[EvidenceReference, ...],
    conflicts: tuple[Conflict, ...],
    mandatory_missing_information: tuple[MandatoryMissingInformation, ...],
    sop_applicability: tuple[SopApplicability, ...],
    digital_twin_context_refs: tuple[DigitalTwinContextReference, ...],
    current_plan: tuple[PlanStep, ...],
    recommendation_verification: RecommendationVerification | None,
    risk_severity: RiskSeverity,
    routing_metadata: RoutingMetadata,
) -> IncidentState:
    """Create a constrained version-zero replay root with structured failures."""
    document = {
        "schema_id": "incident_state",
        "schema_version": "1.0.0",
        "run_id": run_id,
        "incident_id": incident_id,
        "state_version": 0,
        "hypotheses": hypotheses,
        "evidence_refs": evidence_refs,
        "conflicts": conflicts,
        "mandatory_missing_information": mandatory_missing_information,
        "sop_applicability": sop_applicability,
        "digital_twin_context_refs": digital_twin_context_refs,
        "current_plan": current_plan,
        "recommendation_verification": recommendation_verification,
        "risk_severity": risk_severity,
        "routing_metadata": routing_metadata,
    }
    try:
        state = IncidentState.model_validate(document)
    except ValidationError as exc:
        raise IncidentStateValidationError(tuple(violations_from_pydantic(exc))) from exc
    violations = initial_state_violations(state)
    if violations:
        raise IncidentStateValidationError(tuple(violations))
    return state


def project_incident_state(state: IncidentState) -> IncidentStateProjection:
    """Return an immutable projection after exactly one authoritative validation."""
    try:
        validated = IncidentState.model_validate(state)
    except ValidationError as exc:
        raise IncidentStateValidationError(tuple(violations_from_pydantic(exc))) from exc
    values = {name: getattr(validated, name) for name in IncidentStateProjection.model_fields}
    # The source was just fully validated. Avoid repeating nested validation for every
    # role projection while preserving strict validation for direct projection callers.
    return IncidentStateProjection.model_construct(**values)


def _validate_state_fields(fields: dict[str, object]) -> None:
    document = {"schema_id": "incident_state", "schema_version": "1.0.0", **fields}
    try:
        IncidentState.model_validate(document)
    except ValidationError as exc:
        raise IncidentStateValidationError(tuple(violations_from_pydantic(exc))) from exc
