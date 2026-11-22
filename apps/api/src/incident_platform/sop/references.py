"""Pure source-qualified requirement lookup, without evaluating mandatory needs."""

from incident_platform.contracts.errors import ContractViolation
from incident_platform.sop.loader import (
    SopValidationError,
    parse_requirement_ref,
    parse_sop_definition,
)
from incident_platform.sop.model import SopDefinition, SopRequirement


def resolve_requirement_ref(
    definition: SopDefinition, reference: object
) -> SopRequirement:
    """Resolve the exact declaration; identity existence does not make it mandatory."""
    validated = parse_sop_definition(definition)
    requirement_ref = parse_requirement_ref(reference)
    if (
        requirement_ref.sop_id == validated.sop_id
        and requirement_ref.sop_data_version == validated.sop_data_version
    ):
        for step in validated.steps:
            if step.step_id == requirement_ref.step_id:
                for requirement in step.requirements:
                    if requirement.requirement_id == requirement_ref.requirement_id:
                        return requirement
    raise SopValidationError(
        (
            ContractViolation(
                "INVALID_REQUIREMENT_REFERENCE",
                (),
                "requirement identity does not resolve in this exact retained SOP source",
            ),
        )
    )
