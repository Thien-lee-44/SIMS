"""Check current read access before using saved Digital Twin context."""

from incident_platform.contracts.map_check_codes import (
    RAW_PERMISSION_DENIED,
    RAW_PERMISSION_MISMATCH,
)
from incident_platform.contracts.raw_evidence import RawSourceError, raw_documents_equal
from incident_platform.digital_twin.context_model import TrustedAccessContext
from incident_platform.digital_twin.query_model import GraphScope, GraphSelection
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawContextService,
)


def check_raw_current_access(service: RawContextService, request: RawContextQuery) -> GraphScope:
    """Ask the app's permission service whether the query is allowed now."""
    selected = RawContextQuery.model_validate(request)
    grant = service.policy.authorize(RawContextQuery.model_validate(selected))
    if grant is None:
        raise RawSourceError(RAW_PERMISSION_DENIED, "current source-read permission denied")
    permission = RawContextPermission.model_validate(grant)
    if not raw_documents_equal(permission.request, selected) or not raw_documents_equal(
        permission.access.allowed_query, selected.query
    ):
        raise RawSourceError(RAW_PERMISSION_MISMATCH, "current permission binds another request")
    return permission.access


def check_visible_proof(access: GraphScope | TrustedAccessContext, result: GraphSelection) -> None:
    """Check that current access covers the map data in the saved result.

    The decision ID can change. Current access must still cover each entity, link,
    link type and attribute used in the result.
    """
    query = result.query
    required_entities = {query.target_entity_id, *(e.entity_id for e in result.entities)}
    if (
        (result.scope_complete and not access.scope_complete)
        or not required_entities.issubset(access.permitted_entity_ids)
        or not {r.relation_id for r in result.relations}.issubset(access.permitted_relation_ids)
        or not set(query.relation_types).issubset(access.permitted_relation_types)
        or not set(query.selected_attribute_ids).issubset(access.permitted_attribute_ids)
    ):
        raise RawSourceError(
            "CURRENT_PERMISSION_DENIED", "Current permission does not cover the saved map result."
        )
