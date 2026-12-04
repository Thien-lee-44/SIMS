"""Check that Digital Twin results cover the requested data for raw evidence and incident state."""

from __future__ import annotations

from typing import TYPE_CHECKING

from incident_platform.digital_twin.query_model import (
    UnclearMapLocation,
    MapAttributeIssue,
    MissingMapEntity,
    GraphScope,
    GraphSelection,
    ResolvedLocation,
)

if TYPE_CHECKING:
    from incident_platform.digital_twin.context_model import DtContext, TrustedAccessContext


def current_scope_covers(
    access: GraphScope | TrustedAccessContext,
    proof: GraphSelection | DtContext,
) -> bool:
    """Check all information in an independently matched proof against its current grant."""
    entities = {proof.query.target_entity_id}
    attributes = set(proof.query.selected_attribute_ids)
    relations: set[str] = set()
    relation_types = set(proof.query.relation_types)
    for entity in proof.entities:
        entities.add(entity.entity_id)
        attributes.update(entity.attributes)
    for relation in proof.relations:
        entities.update((relation.from_entity_id, relation.to_entity_id))
        relations.add(relation.relation_id)
        relation_types.add(relation.kind)
    if isinstance(proof.location, ResolvedLocation):
        entities.add(proof.location.entity_id)
    for issue in proof.issues:
        if isinstance(issue, MissingMapEntity | MapAttributeIssue | UnclearMapLocation):
            entities.add(issue.entity_id)
        if isinstance(issue, MapAttributeIssue):
            attributes.add(issue.attribute_id)
        if isinstance(issue, UnclearMapLocation):
            entities.update(issue.candidate_entity_ids)
    return (
        (not proof.scope_complete or access.scope_complete)
        and entities.issubset(access.permitted_entity_ids)
        and relations.issubset(access.permitted_relation_ids)
        and relation_types.issubset(access.permitted_relation_types)
        and attributes.issubset(access.permitted_attribute_ids)
    )
