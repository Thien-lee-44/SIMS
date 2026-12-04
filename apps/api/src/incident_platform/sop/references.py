"""Find a requirement in the named procedure and step."""

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.procedure_check_codes import INVALID_REQUIREMENT_REFERENCE
from incident_platform.sop.definition_io import (
    SopValidationError,
    parse_requirement_ref,
    parse_sop_definition,
)
from incident_platform.sop.definition_model import SopDefinition, SopRequirement


def resolve_requirement_ref(
    definition: SopDefinition, reference: object
) -> SopRequirement:
    """Find the named requirement. The procedure check decides whether it applies."""
    validated = parse_sop_definition(definition)
    requirement_ref = parse_requirement_ref(reference)
    if (
        requirement_ref.sop_id == validated.sop_id
        and requirement_ref.step_set == validated.step_set
    ):
        for step in validated.steps:
            if step.step_id == requirement_ref.step_id:
                for requirement in step.requirements:
                    if requirement.requirement_id == requirement_ref.requirement_id:
                        return requirement
    raise SopValidationError(
        (
            ContractViolation(
                INVALID_REQUIREMENT_REFERENCE,
                (),
                "The referenced requirement was not found in the saved SOP.",
            ),
        )
    )
