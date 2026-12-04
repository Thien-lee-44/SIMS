"""Shared limits and checked replies for all interaction controls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

MODEL_TURN_LIMIT = 5
ACTIONS_PER_TURN = 2
INPUT_TOKEN_LIMIT = 12000
OUTPUT_TOKEN_LIMIT = 4096
MEMORY_BYTE_LIMIT = 12000
INPUT_RATE_PICO_USD = 137500
OUTPUT_RATE_PICO_USD = 550000
PICO_USD = 10**12
CALL_RESERVE = INPUT_TOKEN_LIMIT * INPUT_RATE_PICO_USD + OUTPUT_TOKEN_LIMIT * OUTPUT_RATE_PICO_USD
MODEL = "gpt-6-luna"
SERVICE_TIER = "default"
REASONING_EFFORT = "medium"
STATE_FIELDS = (
    "observations",
    "interpretations",
    "conflicts",
    "missing_information",
    "proposed_steps",
)


class Arm(StrEnum):
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"


class Role(StrEnum):
    ANALYST = "incident_analyst"
    ASSESSMENT = "situation_assessment"
    EVIDENCE = "evidence_checking"
    RETRIEVAL = "procedure_and_map_retrieval"
    PLANNING = "response_planning"
    VERIFICATION = "verification"


FIXED_ROLES = (Role.ASSESSMENT, Role.EVIDENCE, Role.RETRIEVAL, Role.PLANNING, Role.VERIFICATION)


def object_map(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("Expected an object with text keys")
    return {key: item for key, item in value.items()}


def text_value(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected text")
    return value


def object_list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError("Expected a list")
    return list(value)


def reject_constant(value: str) -> None:
    raise ValueError("Non-finite number is forbidden: " + value)


def pairs_to_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def read_json(raw: bytes | str) -> dict[str, object]:
    value: object = json.loads(
        raw, object_pairs_hook=pairs_to_object, parse_constant=reject_constant
    )
    return object_map(value)


def write_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


@dataclass(frozen=True)
class Action:
    tool: str
    arguments: dict[str, object]

    def record(self) -> dict[str, object]:
        return {"tool": self.tool, "arguments": self.arguments}


@dataclass(frozen=True)
class Reply:
    memory: str | dict[str, object]
    actions: tuple[Action, ...]
    operator_summary: str


def empty_memory(arm: Arm) -> str | dict[str, object]:
    return "" if arm == Arm.B1 else {name: [] for name in STATE_FIELDS}


def check_reply(raw: bytes, arm: Arm) -> Reply:
    value = read_json(raw)
    if set(value) != {"memory", "actions", "operator_summary"}:
        raise ValueError("Reply fields differ")
    memory = value["memory"]
    if arm == Arm.B1:
        memory = text_value(memory)
    else:
        memory = object_map(memory)
        if set(memory) != set(STATE_FIELDS):
            raise ValueError("State fields differ")
        for items in memory.values():
            if any(not isinstance(item, str) for item in object_list(items)):
                raise ValueError("State items must be text")
    if len(write_json(memory)) > MEMORY_BYTE_LIMIT:
        raise ValueError("Working memory exceeds common byte limit")
    actions: list[Action] = []
    for raw_action in object_list(value["actions"]):
        action = object_map(raw_action)
        if set(action) != {"tool", "arguments"}:
            raise ValueError("Action fields differ")
        actions.append(Action(text_value(action["tool"]), object_map(action["arguments"])))
    if len(actions) > ACTIONS_PER_TURN:
        raise ValueError("Too many preselected actions")
    return Reply(memory, tuple(actions), text_value(value["operator_summary"]))


class EnvironmentPort(Protocol):
    def public_start(self) -> dict[str, object]: ...
    def invoke(self, tool: str, arguments: dict[str, object]) -> dict[str, object]: ...


class ModelPort(Protocol):
    def generate(self, request: bytes) -> bytes: ...
