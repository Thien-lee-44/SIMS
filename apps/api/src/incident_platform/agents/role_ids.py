"""The five role IDs saved with workflow settings and replies."""

from typing import Final, Literal

ROLE_SITUATION_ASSESSMENT: Final = "situation_assessment"
ROLE_EVIDENCE_CHECKING: Final = "evidence_checking"
ROLE_SOP_CONTEXT_RETRIEVAL: Final = "sop_context_retrieval"
ROLE_PLANNING: Final = "planning"
ROLE_VERIFICATION: Final = "verification"


ROUTING_ROLE_REQUIRED: Final = "ROUTING_ROLE_REQUIRED"


RoleId = Literal[
    "situation_assessment", "evidence_checking", "sop_context_retrieval", "planning", "verification"
]
