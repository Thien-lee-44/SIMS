"""Execute scripted controls using only the core's public interaction interface."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from copy import deepcopy
from typing import Literal

from .contracts import (
    MODEL_TURN_LIMIT,
    Action,
    Arm,
    EnvironmentPort,
    ModelPort,
    Role,
    check_reply,
    empty_memory,
    object_map,
    read_json,
    text_value,
    write_json,
)
from .workflow import build_request, role_for_turn
from .transport import ModelTerminalError


class DecisionBasisError(ValueError):
    pass


def check_decision_basis(actions: tuple[Action, ...], known: set[str]) -> None:
    for action in actions:
        if action.tool not in {"save_assessment", "handoff", "open_incident"}:
            continue
        refs = action.arguments.get("evidence_ids")
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs):
            raise DecisionBasisError("Decision references must be a nonempty text list")
        if len(set(refs)) != len(refs) or not set(refs) <= known:
            raise DecisionBasisError("Decision cites evidence not delivered before this reply")


def run_episode(
    environment: EnvironmentPort,
    client: ModelPort,
    arm: Arm,
    clock: Callable[[], float] = time.monotonic,
    execution_mode: Literal["scripted_offline", "provider_fake", "provider"] = "scripted_offline",
) -> dict[str, object]:
    wall_start = clock()
    start = object_map(environment.public_start())
    memory = empty_memory(arm)
    contexts: dict[Role, list[dict[str, object]]] = {}
    acquired: list[dict[str, object]] = []
    all_events: list[dict[str, object]] = []
    known: set[str] = set()
    records: list[dict[str, object]] = []
    recent_results: list[dict[str, object]] = []
    second = 0
    status = "completed"
    error_code: str | None = None
    total_request_bytes = 0
    summaries: list[str] = []
    handoff_seen = False
    for turn in range(MODEL_TURN_LIMIT):
        role = role_for_turn(arm, turn)
        context = contexts.setdefault(role, [])
        request = build_request(role, turn, start, second, acquired, memory, context, recent_results)
        raw_request = write_json(request)
        # The provider adapter counts the complete request before generation.
        total_request_bytes += len(raw_request)
        requested = clock()
        entry: dict[str, object] = {
            "turn": turn + 1,
            "role": role.value,
            "decision_second": second,
            "request": request,
            "request_sha256": hashlib.sha256(raw_request).hexdigest(),
            "request_bytes": len(raw_request),
            "known_before_decision": sorted(known),
        }
        try:
            raw_response = client.generate(raw_request)
        except ModelTerminalError as error:
            entry.update(error_type=type(error).__name__, terminal_code=error.code, model_elapsed_seconds=clock() - requested)
            records.append(entry)
            status, error_code = "model_terminal_failure", error.code
            break
        except (OSError, TimeoutError, RuntimeError) as error:
            entry.update(error_type=type(error).__name__, model_elapsed_seconds=clock() - requested)
            records.append(entry)
            status, error_code = "infrastructure_failure", "provider_failed"
            break
        entry.update(
            raw_response=raw_response.decode("utf-8", errors="replace"),
            model_elapsed_seconds=clock() - requested,
        )
        try:
            reply = check_reply(raw_response, arm)
            check_decision_basis(reply.actions, known.copy())
        except (ValueError, TypeError, UnicodeError) as error:
            entry.update(error_type=type(error).__name__)
            records.append(entry)
            status, error_code = "invalid_model_reply", "reply_or_decision_basis_failed"
            break
        memory = deepcopy(reply.memory)
        summaries.append(reply.operator_summary)
        events: list[dict[str, object]] = []
        for action in reply.actions:
            started_second = second
            tool_start = clock()
            try:
                result = object_map(environment.invoke(action.tool, deepcopy(action.arguments)))
                result_second = result.get("second")
                if type(result_second) is not int or result_second < second:
                    raise ValueError("Tool returned an invalid scenario clock")
                second = result_second
                if result.get("status") == "ok" and "record" in result:
                    record = object_map(result["record"])
                    received = record.get("received_second")
                    observed = record.get("observed_second")
                    if (
                        type(received) is not int
                        or type(observed) is not int
                        or not 0 <= observed <= received <= second
                    ):
                        raise ValueError("Tool exposed a future or inconsistent record")
                    known.add(text_value(record["artifact"]))
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
                entry.update(
                    error_type=type(error).__name__,
                    failed_tool_attempt=action.record(),
                    tool_outcome="unverified; no retry",
                )
                status, error_code = "infrastructure_failure", "tool_contract_failed"
                break
            event: dict[str, object] = {
                "action": action.record(),
                "result": result,
                "decision_second": entry["decision_second"],
                "known_before_decision": entry["known_before_decision"],
                "phase": "post_first_handoff" if handoff_seen else "before_or_first_handoff",
                "started_second": started_second,
                "received_second": second,
                "wall_elapsed_seconds": clock() - tool_start,
                "operator_summary": reply.operator_summary,
            }
            acquired.append({"action": action.record(), "result": deepcopy(result)})
            all_events.append(deepcopy(event))
            events.append(event)
            if action.tool == "handoff" and result.get("status") == "ok":
                handoff_seen = True
        context.append({"response": read_json(raw_response)})
        recent_results = [{"action": deepcopy(event["action"]), "result": deepcopy(event["result"])} for event in events]
        entry["tool_events"] = events
        records.append(entry)
        if status != "completed":
            break
    return {
        "mode": execution_mode,
        "llm_result": execution_mode == "provider",
        "arm": arm.value,
        "status": status,
        "error_code": error_code,
        "turns": records,
        "model_calls": len(records),
        "tool_events": all_events,
        "scenario_second": second,
        "wall_elapsed_seconds": clock() - wall_start,
        "request_bytes_total": total_request_bytes,
        "model_usage": None,
        "usage_unavailable_reason": "scripted client has no provider token usage",
        "operator_summaries": summaries,
    }
