"""A test client that reads only delivered tool results; it is not a model."""

from __future__ import annotations

import re

from .contracts import STATE_FIELDS, object_list, object_map, read_json, text_value, write_json

SCRIPTED_COMPARISON_TOLERANCE_C = 2.0


def action(tool: str, arguments: dict[str, object]) -> dict[str, object]:
    return {"tool": tool, "arguments": arguments}


def latest_record(
    history: list[object], tool: str, argument: str, value: str
) -> dict[str, object] | None:
    for raw in reversed(history):
        event = object_map(raw)
        chosen = object_map(event["action"])
        result = object_map(event["result"])
        if (
            chosen["tool"] == tool
            and object_map(chosen["arguments"]).get(argument) == value
            and result.get("status") == "ok"
            and "record" in result
        ):
            return object_map(result["record"])
    return None


class ScriptedClient:
    def generate(self, request: bytes) -> bytes:
        frame = read_json(request)
        history = object_list(frame["acquired_tool_history"])
        tools = object_map(object_map(frame["public_environment"])["tools"])
        channels = object_map(tools["read_latest"])["channel"]
        if isinstance(channels, list) and "airflow_command" in channels:
            return normal_reply(frame, history)
        tools = [text_value(object_map(object_map(item)["action"])["tool"]) for item in history]
        room = latest_record(history, "read_latest", "channel", "room_temperature")
        reference = latest_record(history, "read_latest", "channel", "reference_temperature")
        operator = latest_record(history, "ask_operator", "question", "reference_status")
        actions: list[dict[str, object]] = []
        if not history:
            actions = [
                action("read_procedure", {}),
                action("read_latest", {"channel": "room_temperature"}),
            ]
        elif room is not None and not any(
            object_map(object_map(item)["action"])["arguments"]
            == {"channel": "reference_temperature"}
            for item in history
        ):
            actions = [
                action("wait", {"seconds": 15}),
                action("read_latest", {"channel": "reference_temperature"}),
            ]
        elif "handoff" not in tools and room is not None:
            if reference is None and operator is None:
                actions = [action("ask_operator", {"question": "reference_status"})]
            else:
                if reference is None:
                    status = "unresolved"
                    basis = operator
                else:
                    first, second = room["value"], reference["value"]
                    if (
                        not isinstance(first, (int, float))
                        or isinstance(first, bool)
                        or not isinstance(second, (int, float))
                        or isinstance(second, bool)
                    ):
                        raise ValueError("Scripted numeric comparison needs numeric records")
                    status = (
                        "measurement_disagreement"
                        if abs(float(first) - float(second)) > SCRIPTED_COMPARISON_TOLERANCE_C
                        else "room_warming"
                    )
                    basis = reference
                if basis is None:
                    raise ValueError("No comparison basis")
                refs = [text_value(room["artifact"]), text_value(basis["artifact"])]
                actions = [
                    action("save_assessment", {"status": status, "evidence_ids": refs}),
                    action("handoff", {"evidence_ids": refs}),
                ]
        observed = [record for record in (room, reference, operator) if record is not None]
        facts = [write_json(record).decode() for record in observed]
        if isinstance(frame["working_memory"], str):
            memory: str | dict[str, object] = "\n".join(facts)
        else:
            memory = {name: facts if name == "observations" else [] for name in STATE_FIELDS}
        return write_json(
            {
                "memory": memory,
                "actions": actions,
                "operator_summary": "Review the acquired temperature and reference information with responsible staff; unresolved evidence does not authorize equipment changes.",
            }
        )


def normal_reply(frame: dict[str, object], history: list[object]) -> bytes:
    names = ("room_temperature", "supply_airflow", "airflow_command", "operating_profile")
    records = [latest_record(history, "read_latest", "channel", name) for name in names]
    missing = [name for name, row in zip(names, records, strict=True) if row is None]
    actions: list[dict[str, object]] = []
    if missing:
        actions = [action("read_latest", {"channel": name}) for name in missing[:2]]
    elif not any(object_map(object_map(item)["action"])["tool"] == "save_assessment" for item in history):
        refs = [text_value(row["artifact"]) for row in records if row is not None]
        room, flow, command, profile = records
        if room is None or flow is None or command is None or profile is None: raise ValueError("Missing observations")
        # Script-only choice for this documented synthetic control, not model performance.
        limits = re.search(r"range is ([0-9.]+) to ([0-9.]+) C", text_value(profile["value"]))
        value = room["value"]
        in_range = limits is not None and isinstance(value, (int, float)) and float(limits[1]) <= value <= float(limits[2])
        disposition = "normal_operation" if in_range and flow["value"] == command["value"] else "unresolved"
        actions = [action("save_assessment", {"status": disposition, "evidence_ids": refs})]
    facts = [write_json(row).decode() for row in records if row is not None]
    memory: str | dict[str, object] = "\n".join(facts) if isinstance(frame["working_memory"], str) else {name: facts if name == "observations" else [] for name in STATE_FIELDS}
    return write_json({"memory": memory, "actions": actions, "operator_summary": "Compare measured delivery with the recorded command and room operating range; continue observation if within the supplied profile."})
