"""Names used to identify run choices."""

SELECTED_B4_PREFIX = "b4-selected-"
SPLIT_CLAIMS = "split_claims"
SPLIT_CLAIMS_SUFFIX = "-" + SPLIT_CLAIMS


def is_routing_check(suite_id: str) -> bool:
    """Read the routing check marker from a saved suite ID."""
    return suite_id.startswith(SELECTED_B4_PREFIX)


def b4_suite_suffix(suite_id: str) -> str:
    """Return the part of the selected B4 suite ID after its prefix."""
    if is_routing_check(suite_id):
        return suite_id.removeprefix(SELECTED_B4_PREFIX)
    return ""
