"""Status values for location lookup and for the graph result."""

from typing import Final

LOCATION_RESOLVED: Final = "resolved"
LOCATION_UNRESOLVED: Final = "unresolved"
LOCATION_AMBIGUOUS: Final = "ambiguous"
LOCATION_NOT_REQUESTED: Final = "not_requested"

MAP_RESOLVED: Final = "resolved"
MAP_UNRESOLVED: Final = "unresolved"
MAP_AMBIGUOUS: Final = "ambiguous"
MAP_STALE: Final = "stale"
