"""Current read authorization, separate from historical context verification."""

from incident_platform.contracts.raw_evidence import RawSourceError, raw_documents_equal
from incident_platform.digital_twin.context_model import TrustedAccessContext
from incident_platform.digital_twin.query_model import GraphScope, GraphSelection
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawContextService,
)


def check_raw_current_access(service: RawContextService, request: RawContextQuery) -> GraphScope:
    """Use the independently installed owner; neither a wire flag nor an old receipt."""
    selected = RawContextQuery.model_validate(request)
    grant = service.policy.authorize(RawContextQuery.model_validate(selected))
    if grant is None:
        raise RawSourceError("RAW_PERMISSION_DENIED", "current source-read permission denied")
    permission = RawContextPermission.model_validate(grant)
    if not raw_documents_equal(permission.request, selected) or not raw_documents_equal(
        permission.access.bound_query, selected.query
    ):
        raise RawSourceError("RAW_PERMISSION_MISMATCH", "current permission binds another request")
    return permission.access


def check_visible_proof(access: GraphScope | TrustedAccessContext, result: GraphSelection) -> None:
    """Historical proof must still be readable under the current independently checked scope.

    A new decision ID or a broader grant is compatible. A narrowed/incomplete
    grant cannot authorize publishing the formerly visible topology or attributes.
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
            "CURRENT_PERMISSION_DENIED", "current read scope excludes retained proof"
        )
