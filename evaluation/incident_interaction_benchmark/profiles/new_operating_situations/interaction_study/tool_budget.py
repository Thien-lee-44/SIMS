"""Separate information attempts from actions that record or send a decision."""
from __future__ import annotations

from enum import StrEnum

INFORMATION_CALL_LIMIT = 7
REPORTING_CALL_LIMIT = 2


class ReportingTool(StrEnum):
    SAVE_ASSESSMENT = "save_assessment"
    HANDOFF = "handoff"
    OPEN_INCIDENT = "open_incident"


REPORTING_TOOLS = frozenset(tool.value for tool in ReportingTool)


class ToolBudget:
    def __init__(self) -> None:
        self.information_calls = 0
        self.reporting_calls = 0

    def take(self, tool: str) -> bool:
        if tool in REPORTING_TOOLS:
            if self.reporting_calls >= REPORTING_CALL_LIMIT:
                return False
            self.reporting_calls += 1
        else:
            if self.information_calls >= INFORMATION_CALL_LIMIT:
                return False
            self.information_calls += 1
        return True

    def remaining(self) -> dict[str, int]:
        return {"information": INFORMATION_CALL_LIMIT - self.information_calls,
                "reporting": REPORTING_CALL_LIMIT - self.reporting_calls}


def public_limits(tools: dict[str, object]) -> dict[str, object]:
    return {"information": {"limit": INFORMATION_CALL_LIMIT,
                            "tools": sorted(name for name in tools if name not in REPORTING_TOOLS)},
            "reporting": {"limit": REPORTING_CALL_LIMIT,
                          "tools": sorted(name for name in tools if name in REPORTING_TOOLS)}}
