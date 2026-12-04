"""Shared acquired evidence with free notes or model-written structured memory."""

from __future__ import annotations

from copy import deepcopy

from .contracts import (
    FIXED_ROLES,
    MODEL,
    MODEL_TURN_LIMIT,
    OUTPUT_TOKEN_LIMIT,
    REASONING_EFFORT,
    SERVICE_TIER,
    Arm,
    Role,
)
from .schema import reply_schema

COMMON_TASK = (
    "Review the incoming observation through the available tools for a responsible operator. "
    "Use only observations actually returned to you. Distinguish observations, interpretation, "
    "unknown facts and authority. Do not invent permissions or execute equipment changes. "
    "Every action in one reply is chosen before any of that reply's tool results are visible; "
    "it cannot cite a newly read artifact until the next reply. Handoff calls run immediately. "
    "Keep a concise useful operator summary. This response updates your working memory; "
    "model-written memory is not an independent source. There are no tools outside the catalog."
)
ROLE_TASKS = {
    Role.ANALYST: "Assess evidence, obtain relevant information, plan and check the response.",
    Role.ASSESSMENT: "Assess the incoming observation, scope and information needed.",
    Role.EVIDENCE: "Check the available evidence, provenance, conflicts and missing information.",
    Role.RETRIEVAL: "Obtain relevant procedure, map or other available source facts.",
    Role.PLANNING: "Plan a grounded response within the supplied procedure and authority.",
    Role.VERIFICATION: "Check shared analysis and the proposed response against acquired evidence, including results returned after the previous reply. Retain supported observations in handoff and final summary when their explanation is uncertain. Correct material errors and use only supplied public outcome definitions and action obligations.",
}
STRUCTURED_MEMORY_TASK = (
    "Update structured memory against acquired tool history, including results returned since "
    "the previous reply. In observations, retain material source-attributed facts, their subject "
    "and relevant observation time. Separate interpretations and uncertainty from observations; "
    "keep material disagreement in conflicts. In missing_information, carry each decision-relevant "
    "open question, its source or subject, and the last query response. An empty result at one time "
    "does not establish continuing unavailability. Record any supplied retry condition, or that "
    "none was supplied; do not invent when a record will arrive. In proposed_steps, state what "
    "a query would distinguish. Reconsider pending queries using new receipts and remaining "
    "attempts; explain a changed priority. Update a question when a result answers it. Unknown "
    "cause does not erase an observed phenomenon. Keep the final summary's supported findings "
    "separate from unknown explanation. Do not infer trend, threshold, comparability, fault or "
    "permission not established by supplied evidence. Use public outcome definitions."
)

PUBLIC_FIELDS = ("alert", "tools", "second", "horizon", "tool_call_limit", "tool_call_budgets")


def role_for_turn(arm: Arm, turn: int) -> Role:
    if not 0 <= turn < MODEL_TURN_LIMIT:
        raise ValueError("Turn is outside the registered schedule")
    return FIXED_ROLES[turn] if arm == Arm.B3 else Role.ANALYST


def build_request(
    role: Role,
    turn: int,
    start: dict[str, object],
    second: int,
    acquired: list[dict[str, object]],
    memory: str | dict[str, object],
    private_context: list[dict[str, object]],
) -> dict[str, object]:
    if any(name not in start for name in PUBLIC_FIELDS):
        raise ValueError("Public environment contract is incomplete")
    return {
        "settings": {
            "model": MODEL,
            "service_tier": SERVICE_TIER,
            "reasoning_effort": REASONING_EFFORT,
            "max_output_tokens": OUTPUT_TOKEN_LIMIT,
        },
        "instructions": COMMON_TASK + " " + ROLE_TASKS[role] + (" " + STRUCTURED_MEMORY_TASK if isinstance(memory, dict) else ""),
        "role": role.value,
        "turn": turn + 1,
        "total_turns": MODEL_TURN_LIMIT,
        "public_environment": {name: deepcopy(start[name]) for name in PUBLIC_FIELDS},
        "scenario_second": second,
        "acquired_tool_history": deepcopy(acquired),
        "working_memory": deepcopy(memory),
        "role_private_context": deepcopy(private_context),
        "reply_contract": reply_schema(Arm.B1 if isinstance(memory, str) else Arm.B2),
    }
