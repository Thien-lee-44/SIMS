"""Read facts from each matching Digital Twin result after checking it."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from incident_platform.contracts.errors import INPUT_IDENTITY_MISMATCH
from incident_platform.contracts.map_check_codes import CONTEXT_UNUSABLE
from incident_platform.contracts.procedure_check_codes import (
    EVALUATION_SCOPE_MISMATCH,
    FACT_TYPE_MISMATCH,
    INVALID_SOURCE_SPEC,
    KNOWN_VALUE,
    SOURCE_CONFLICT,
    SOURCE_EXPLICIT_UNKNOWN,
    SOURCE_MISSING,
    UNTRUSTED_SOURCE_CONTEXT,
)
from incident_platform.digital_twin.context import hash_dt_context, parse_dt_context
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.map_model import Attribute, KnownAttribute, UnknownAttribute
from incident_platform.digital_twin.result_status import MAP_RESOLVED
from incident_platform.sop.definition_model import (
    BooleanValueType,
    DtAttributeSourceSpec,
    SopRequirement,
)
from incident_platform.sop.evaluation_sources import (
    SOURCE_FACT_UNKNOWN,
    ConflictedFactBinding,
    DtAttributeRef,
    EvaluationInput,
    FactBinding,
    KnownFactBinding,
    MissingFactBinding,
    UnknownFactBinding,
)
from incident_platform.sop.source_interfaces import reject


@dataclass(frozen=True)
class _Selected:
    ref: DtAttributeRef
    attribute: Attribute | None
    resolved: bool


class DtFactIndex:
    """Verified Digital Twin observations for this call."""

    def __init__(self, inp: EvaluationInput, service: ContextService) -> None:
        self._selected: dict[tuple[str, str], list[_Selected]] = defaultdict(list)
        if bool(inp.map_refs) != bool(inp.dt_contexts):
            reject(
                UNTRUSTED_SOURCE_CONTEXT,
                ("input", "map_refs"),
                "Check the selected map against the saved query results.",
            )
        seen: set[str] = set()
        for index, reference in enumerate(inp.dt_contexts):
            if reference.context_id in seen:
                reject(
                    EVALUATION_SCOPE_MISMATCH,
                    ("input", "dt_contexts", index),
                    "one context identity cannot have multiple catalogue entries",
                )
            seen.add(reference.context_id)
            context = parse_dt_context(service.check_saved_context(reference))
            if (
                context.context_id != reference.context_id
                or hash_dt_context(context) != reference.artifact_hash
            ):
                reject(
                    INPUT_IDENTITY_MISMATCH,
                    ("input", "dt_contexts", index),
                    "verified context differs from its exact saved reference",
                )
            if context.query.state != inp.state or context.query.map_ref != inp.map_refs[0]:
                reject(
                    INPUT_IDENTITY_MISMATCH,
                    ("input", "dt_contexts", index),
                    "Each result must use the selected incident state and map.",
                )
            entities = {entity.entity_id: entity for entity in context.entities}
            identities = dict.fromkeys((*entities, context.query.target_entity_id))
            for identity in identities:
                entity = entities.get(identity)
                for attribute_id in context.query.selected_attribute_ids:
                    self._selected[(identity, attribute_id)].append(
                        _Selected(
                            DtAttributeRef(
                                kind="dt_attribute",
                                context=reference,
                                entity_id=identity,
                                attribute_id=attribute_id,
                            ),
                            entity.attributes.get(attribute_id) if entity is not None else None,
                            context.resolution_status == MAP_RESOLVED,
                        )
                    )

    def resolve(self, requirement: SopRequirement) -> FactBinding:
        observations: dict[DtAttributeRef, _Selected] = {}
        for spec in requirement.source_specs:
            if not isinstance(spec, DtAttributeSourceSpec):
                reject(
                    INVALID_SOURCE_SPEC, (), "Choose the Digital Twin attributes that this requirement checks."
                )
            for selected in self._selected.get((spec.entity_id, spec.attribute_id), ()):
                observations[selected.ref] = selected
        known: dict[DtAttributeRef, bool | str] = {}
        unknown: dict[DtAttributeRef, Literal["SOURCE_EXPLICIT_UNKNOWN", "CONTEXT_UNUSABLE"]] = {}
        for reference, selected in observations.items():
            attribute = selected.attribute
            if isinstance(attribute, UnknownAttribute):
                unknown[reference] = SOURCE_EXPLICIT_UNKNOWN
            elif isinstance(attribute, KnownAttribute):
                value = _typed_value(requirement, attribute.value)
                if selected.resolved:
                    known[reference] = value
                else:
                    unknown[reference] = CONTEXT_UNUSABLE
        obtained = tuple(ref for ref in observations if ref in known or ref in unknown)
        if len(set(known.values())) > 1:
            return ConflictedFactBinding(
                status="conflicted",
                reason_code=SOURCE_CONFLICT,
                source_refs=obtained,
                conflict_refs=(),
                reason="The matching Digital Twin values disagree.",
            )
        if unknown:
            reason: Literal["SOURCE_EXPLICIT_UNKNOWN", "CONTEXT_UNUSABLE"] = (
                CONTEXT_UNUSABLE
                if CONTEXT_UNUSABLE in unknown.values()
                else SOURCE_EXPLICIT_UNKNOWN
            )
            return UnknownFactBinding(
                status=SOURCE_FACT_UNKNOWN,
                reason_code=reason,
                source_refs=obtained,
                conflict_refs=(),
                reason="A matching Digital Twin reading is unknown or cannot be used.",
            )
        if known:
            return KnownFactBinding(
                status="known",
                reason_code=KNOWN_VALUE,
                source_refs=tuple(known),
                conflict_refs=(),
                value=next(iter(known.values())),
                reason="All matching Digital Twin readings agree.",
            )
        return MissingFactBinding(
            status="missing",
            reason_code=SOURCE_MISSING,
            source_refs=tuple(observations),
            conflict_refs=(),
            reason="The Digital Twin search found no matching attribute for the target.",
        )


def _typed_value(requirement: SopRequirement, value: object) -> bool | str:
    if isinstance(requirement.value_type, BooleanValueType):
        if type(value) is not bool:
            reject(
                FACT_TYPE_MISMATCH, ("source_refs",), "The Digital Twin fact needs a true or false value."
            )
        return value
    if type(value) is not str or value not in requirement.value_type.allowed_values:
        reject(FACT_TYPE_MISMATCH, ("source_refs",), "The Digital Twin fact needs one of the allowed values.")
    return value
