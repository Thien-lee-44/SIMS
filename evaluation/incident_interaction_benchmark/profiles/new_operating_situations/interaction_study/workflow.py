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
from .action_context import build_action_context

COMMON_TASK = 'Review the incoming observation through the available tools for a responsible operator. Use only returned source observations, distinguish observations, interpretation, unknown facts and authority, and do not invent permissions or execute equipment changes. Every action in one reply is chosen before its results are visible. Handoff calls execute immediately. Model-written memory is not an independent source. There are no tools outside the catalog. Use the newest returned tool results to update your notes. An empty read describes that query time only. If an open question could materially change the decision, compare the available reads and use a later read when useful and there is another reply to use its result. Respect any supplied retry condition without assuming a record will arrive. Plan enough remaining replies and reporting calls for the steps the supplied procedure requires. Do not delay a required protective step to establish its cause. If the facts support a required step, request it through its tool in the required order; a note or summary does not perform it. Report an action as completed only when a matching successful receipt is already visible. Cite returned evidence artifacts, not action receipts. State material facts with their subject and timing, then say what remains unknown and what can be checked safely. Keep a supported finding at the exact scope of the returned records even if the wider alert identity, origin, or cause remains unresolved. Do not infer trend, source independence, comparability or permission beyond the supplied facts. In evidence_ids, use the exact artifact values under result.record in earlier successful tool results. A receipt_id under result.receipt confirms a reporting action and is never an evidence_id. Results from tools you request in this reply are only visible to a later reply. State an action as complete only when its successful receipt is visible.'

ROLE_TASKS = {
    Role.ASSESSMENT: 'Identify the concrete observation and its scope. Use the available action slots to obtain the most useful missing facts and leave specific questions for the next role.',
    Role.EVIDENCE: 'Check scope, time, provenance and conflicts. Link each useful next query to the decision fact it can distinguish.',
    Role.RETRIEVAL: 'Get the relevant procedure or source fact. Use any remaining action slot for a decision-changing direct query when appropriate. Consider a time-limited empty query again after the clock advances when it can still change the response. Compare its value with repeating an unchanged read or asking a general status question.',
    Role.PLANNING: "Compare the exact subject, interval and wording of each returned record before combining facts. Keep a supported finding at its documented scope even if the incoming alert's identity, the cause or the wider location is unknown. If another read could change disposition and a later reply can use it, compare that read with the need to act now. Once the supplied procedure and evidence establish a reporting step, request it while there is room. Carry any reporting step still due with its basis and any earlier receipt.",
    Role.VERIFICATION: 'Use the returned records to correct the finding at its supported scope. Reports should name what the records show, what remains unknown, and the concrete next step the procedure permits. Check which reporting actions succeeded and use any remaining action slots for required actions that are still due. A last-reply lookup cannot justify this reply or replace a reporting step already supported by evidence.',
    Role.ANALYST: 'Assess evidence, obtain relevant information, plan and check the response. Keep specific open questions and required reporting steps across replies. Reassess them using new results and remaining action capacity.',
}

FREE_NOTES_TASK = 'Keep brief free-text notes on material observations and their source, disagreements or uncertainties, and each open decision question. For an open question retain the last query result and time, any supplied retry condition, what another read would decide, and any procedure step that still requires a tool call. Update notes when results arrive.'
STRUCTURED_MEMORY_TASK = 'Keep material observations and their source in observations, uncertain explanations in interpretations, and disagreements in conflicts. In missing_information retain each open decision question with the last query result and time and any supplied retry condition. Use proposed_steps for what another read would decide and any procedure step that still requires a tool call. Update notes when results arrive.'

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
    recent_results: list[dict[str, object]] | None = None,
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
        "instructions": COMMON_TASK + " " + ROLE_TASKS[role] + (" " + STRUCTURED_MEMORY_TASK if isinstance(memory, dict) else " " + FREE_NOTES_TASK),
        "role": role.value,
        "turn": turn + 1,
        "total_turns": MODEL_TURN_LIMIT,
        "public_environment": {name: deepcopy(start[name]) for name in PUBLIC_FIELDS},
        "scenario_second": second,
        "acquired_tool_history": deepcopy(acquired),
        "working_memory": deepcopy(memory),
        "action_context": build_action_context(start, acquired, turn),
        "recent_tool_results": deepcopy(recent_results or []),
        "role_private_context": deepcopy(private_context),
        "reply_contract": reply_schema(Arm.B1 if isinstance(memory, str) else Arm.B2),
    }
