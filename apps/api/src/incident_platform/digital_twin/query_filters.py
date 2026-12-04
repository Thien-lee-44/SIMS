"""Choose items from a Digital Twin search result in their saved order."""

from collections.abc import Collection

from incident_platform.digital_twin.map_model import Entity, EntityKind, Relation, RelationKind
from incident_platform.digital_twin.query_model import GraphSelection


def select_entities_by_kind(
    result: GraphSelection, kinds: Collection[EntityKind]
) -> tuple[Entity, ...]:
    """Return matching entities from the checked result."""
    return tuple(entity for entity in result.entities if entity.kind in kinds)


def select_relations_by_kind(
    result: GraphSelection, kinds: Collection[RelationKind]
) -> tuple[Relation, ...]:
    """Return matching links from the checked result."""
    return tuple(relation for relation in result.relations if relation.kind in kinds)
