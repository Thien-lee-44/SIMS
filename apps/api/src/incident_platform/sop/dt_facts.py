"""Facts from every matching independently reverified DT context (SOP contract §13)."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from incident_platform.digital_twin.context import hash_dt_context, parse_dt_context
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.model import Attribute, KnownAttribute, UnknownAttribute
from incident_platform.sop.evaluation_sources import (
    ConflictedFactBinding,
    DtAttributeRef,
    EvaluationInput,
    FactBinding,
    KnownFactBinding,
    MissingFactBinding,
    UnknownFactBinding,
)
from incident_platform.sop.model import BooleanValueType, DtAttributeSourceSpec, SopRequirement
from incident_platform.sop.source_context import reject


@dataclass(frozen=True)
class _Selected:
    ref: DtAttributeRef
    attribute: Attribute | None
    resolved: bool


class DtFactIndex:
    """Invocation-local verified observations, not an externally accepted trust wrapper."""

    def __init__(self, inp: EvaluationInput, service: ContextService) -> None:
        self._selected: dict[tuple[str, str], list[_Selected]] = defaultdict(list)
        if bool(inp.dt_snapshots) != bool(inp.dt_contexts):
            reject(
                "UNTRUSTED_SOURCE_CONTEXT",
                ("input", "dt_snapshots"),
                "a selected snapshot must be independently verified through retained contexts",
            )
        seen: set[str] = set()
        for index, reference in enumerate(inp.dt_contexts):
            if reference.context_id in seen:
                reject(
                    "EVALUATION_SCOPE_MISMATCH",
                    ("input", "dt_contexts", index),
                    "one context identity cannot have multiple catalogue entries",
                )
            seen.add(reference.context_id)
            context = parse_dt_context(service.verify_retained(reference))
            if (
                context.context_id != reference.context_id
                or hash_dt_context(context) != reference.artifact_hash
            ):
                reject(
                    "INPUT_IDENTITY_MISMATCH",
                    ("input", "dt_contexts", index),
                    "verified context differs from its exact retained reference",
                )
            if context.query.state != inp.state or context.query.snapshot != inp.dt_snapshots[0]:
                reject(
                    "INPUT_IDENTITY_MISMATCH",
                    ("input", "dt_contexts", index),
                    "every context must bind the exact selected State and snapshot",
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
                            context.resolution_status == "resolved",
                        )
                    )

    def resolve(self, requirement: SopRequirement) -> FactBinding:
        observations: dict[DtAttributeRef, _Selected] = {}
        for spec in requirement.source_specs:
            if not isinstance(spec, DtAttributeSourceSpec):
                reject(
                    "INVALID_SOURCE_SPEC", (), "context requirement needs DT attribute selectors"
                )
            for selected in self._selected.get((spec.entity_id, spec.attribute_id), ()):
                observations[selected.ref] = selected
        known: dict[DtAttributeRef, bool | str] = {}
        unknown: dict[DtAttributeRef, Literal["SOURCE_EXPLICIT_UNKNOWN", "CONTEXT_UNUSABLE"]] = {}
        for reference, selected in observations.items():
            attribute = selected.attribute
            if isinstance(attribute, UnknownAttribute):
                unknown[reference] = "SOURCE_EXPLICIT_UNKNOWN"
            elif isinstance(attribute, KnownAttribute):
                value = _typed_value(requirement, attribute.value)
                if selected.resolved:
                    known[reference] = value
                else:
                    unknown[reference] = "CONTEXT_UNUSABLE"
        obtained = tuple(ref for ref in observations if ref in known or ref in unknown)
        if len(set(known.values())) > 1:
            return ConflictedFactBinding(
                status="conflicted",
                reason_code="SOURCE_CONFLICT",
                source_refs=obtained,
                conflict_refs=(),
                reason="Independently verified matching DT values contradict each other.",
            )
        if unknown:
            reason: Literal["SOURCE_EXPLICIT_UNKNOWN", "CONTEXT_UNUSABLE"] = (
                "CONTEXT_UNUSABLE"
                if "CONTEXT_UNUSABLE" in unknown.values()
                else "SOURCE_EXPLICIT_UNKNOWN"
            )
            return UnknownFactBinding(
                status="unknown",
                reason_code=reason,
                source_refs=obtained,
                conflict_refs=(),
                reason="A matching DT observation is explicitly unknown or its context is unusable.",
            )
        if known:
            return KnownFactBinding(
                status="known",
                reason_code="KNOWN_VALUE",
                source_refs=tuple(known),
                conflict_refs=(),
                value=next(iter(known.values())),
                reason="All obtained matching typed DT values agree.",
            )
        return MissingFactBinding(
            status="missing",
            reason_code="SOURCE_MISSING",
            source_refs=tuple(observations),
            conflict_refs=(),
            reason="The selected DT scope did not obtain a matching target attribute.",
        )


def _typed_value(requirement: SopRequirement, value: object) -> bool | str:
    if isinstance(requirement.value_type, BooleanValueType):
        if type(value) is not bool:
            reject(
                "FACT_TYPE_MISMATCH", ("source_refs",), "DT fact is not its declared boolean type"
            )
        return value
    if type(value) is not str or value not in requirement.value_type.allowed_values:
        reject("FACT_TYPE_MISMATCH", ("source_refs",), "DT fact is not a declared enum value")
    return value
