"""A common reply contract; only the representation of working memory differs."""

from .contracts import ACTIONS_PER_TURN, STATE_FIELDS, Arm


def reply_schema(arm: Arm) -> dict[str, object]:
    memory: dict[str, object] = {"type": "string"}
    if arm != Arm.B1:
        memory = {
            "type": "object",
            "properties": {
                field: {"type": "array", "items": {"type": "string"}} for field in STATE_FIELDS
            },
            "required": list(STATE_FIELDS),
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {
            "memory": memory,
            "actions": {
                "type": "array",
                "maxItems": ACTIONS_PER_TURN,
                "items": {
                    "type": "object",
                    "properties": {"tool": {"type": "string"}, "arguments": {"type": "object"}},
                    "required": ["tool", "arguments"],
                    "additionalProperties": False,
                },
            },
            "operator_summary": {"type": "string"},
        },
        "required": ["memory", "actions", "operator_summary"],
        "additionalProperties": False,
    }
