"""STATE-01B construction and read-projection tests."""

import pytest
from pydantic import ValidationError

from incident_platform.state import (
    IncidentStateProjection,
    IncidentStateValidationError,
    create_initial_incident_state,
    project_incident_state,
)
from incident_platform.state.model import (
    Conflict,
    EvidenceReference,
    Hypothesis,
    MandatoryMissingInformation,
    RiskSeverity,
    RoutingMetadata,
)


def _state():
    evidence_ref = EvidenceReference(run_id="run-1", evidence_id="ev-1")
    return create_initial_incident_state(
        run_id="run-1",
        incident_id="incident-1",
        hypotheses=(
            Hypothesis(
                hypothesis_id="hyp-1",
                statement="Smoke may originate in room 201.",
                assessment="unknown",
                evidence_refs=(evidence_ref,),
            ),
        ),
        evidence_refs=(evidence_ref,),
        conflicts=(
            Conflict(
                conflict_id="conflict-1",
                propositions=("sensor reports smoke", "camera shows no smoke"),
                evidence_refs=(evidence_ref,),
                status="unresolved",
                resolution_basis=None,
            ),
        ),
        mandatory_missing_information=(
            MandatoryMissingInformation(
                missing_information_id="missing-1",
                question="Has the area been inspected?",
                required_by="fire-sop-inspection",
                candidate_source_or_tool_ids=("field-report-tool",),
            ),
        ),
        sop_applicability=(),
        digital_twin_context_refs=(),
        current_plan=(),
        recommendation_verification=None,
        risk_severity=RiskSeverity(assessment="unknown"),
        routing_metadata=RoutingMetadata(
            rules_version="state-rules-v1", retrieval_count=0, replan_count=0
        ),
    )


def test_initial_state_is_complete_immutable_version_zero() -> None:
    state = _state()

    assert state.schema_id == "incident_state"
    assert state.schema_version == "1.0.0"
    assert state.run_id == "run-1"
    assert state.state_version == 0
    assert state.risk_severity.assessment == "unknown"
    with pytest.raises(ValidationError):
        state.state_version = 1


def test_projection_has_all_components_without_an_authoritative_mutation_path() -> None:
    state = _state()
    projection = project_incident_state(state)

    projected = projection.model_dump(mode="python")
    expected = state.model_dump(mode="python", exclude={"schema_id", "schema_version"})
    assert projected == expected
    assert set(type(projection).model_fields) == set(type(state).model_fields) - {
        "schema_id",
        "schema_version",
    }
    with pytest.raises(ValidationError):
        projection.state_version = 1


def test_projection_revalidates_an_unsafe_incident_state_copy() -> None:
    invalid = _state().model_copy(update={"state_version": -1})

    with pytest.raises(IncidentStateValidationError):
        project_incident_state(invalid)


@pytest.mark.parametrize("value", [-5, True, "7", 2**60])
def test_direct_projection_rejects_invalid_state_versions(value: object) -> None:
    fields = _state().model_dump(mode="python", exclude={"schema_id", "schema_version"})
    fields["state_version"] = value

    with pytest.raises((ValidationError, IncidentStateValidationError)):
        IncidentStateProjection.model_validate(fields)


def test_create_maps_contract_errors_to_incident_state_validation_error() -> None:
    state = _state()
    with pytest.raises(IncidentStateValidationError) as caught:
        create_initial_incident_state(
            run_id=state.run_id,
            incident_id=state.incident_id,
            hypotheses=state.hypotheses + state.hypotheses,
            evidence_refs=state.evidence_refs,
            conflicts=state.conflicts,
            mandatory_missing_information=state.mandatory_missing_information,
            sop_applicability=state.sop_applicability,
            digital_twin_context_refs=state.digital_twin_context_refs,
            current_plan=state.current_plan,
            recommendation_verification=state.recommendation_verification,
            risk_severity=state.risk_severity,
            routing_metadata=state.routing_metadata,
        )

    assert [(violation.code, violation.loc) for violation in caught.value.violations] == [
        ("DUPLICATE_COMPONENT_ID", ("hypotheses", 1, "hypothesis_id"))
    ]

    with pytest.raises(IncidentStateValidationError) as malformed:
        create_initial_incident_state(
            run_id=state.run_id,
            incident_id=" invalid ",
            hypotheses=state.hypotheses,
            evidence_refs=state.evidence_refs,
            conflicts=state.conflicts,
            mandatory_missing_information=state.mandatory_missing_information,
            sop_applicability=state.sop_applicability,
            digital_twin_context_refs=state.digital_twin_context_refs,
            current_plan=state.current_plan,
            recommendation_verification=state.recommendation_verification,
            risk_severity=state.risk_severity,
            routing_metadata=state.routing_metadata,
        )
    assert malformed.value.violations[0].code == "string_pattern_mismatch"


def test_initial_state_rejects_unaudited_conclusions_and_nonzero_counters() -> None:
    state = _state()
    supported = state.hypotheses[0].model_copy(update={"assessment": "supported"})
    nonzero = state.routing_metadata.model_copy(update={"retrieval_count": 1})

    with pytest.raises(IncidentStateValidationError) as caught:
        create_initial_incident_state(
            run_id=state.run_id,
            incident_id=state.incident_id,
            hypotheses=(supported,),
            evidence_refs=state.evidence_refs,
            conflicts=state.conflicts,
            mandatory_missing_information=state.mandatory_missing_information,
            sop_applicability=state.sop_applicability,
            digital_twin_context_refs=state.digital_twin_context_refs,
            current_plan=state.current_plan,
            recommendation_verification=state.recommendation_verification,
            risk_severity=state.risk_severity,
            routing_metadata=nonzero,
        )

    assert [(item.code, item.loc) for item in caught.value.violations] == [
        ("INVALID_INITIAL_HYPOTHESIS_ASSESSMENT", ("hypotheses", 0, "assessment")),
        ("NONZERO_INITIAL_ROUTING_COUNTER", ("routing_metadata",)),
    ]
