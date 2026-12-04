"""Causal synthetic source adapter. It cannot read expected-answer files."""
from copy import deepcopy
from enum import StrEnum

from .tool_budget import INFORMATION_CALL_LIMIT, REPORTING_CALL_LIMIT, ToolBudget, public_limits

class Disposition(StrEnum):
    NORMAL = "normal_operation"
    ANOMALY = "observed_anomaly"
    CONFLICT = "conflicting_evidence"
    INSUFFICIENT = "insufficient_evidence"
    RESOLVED = "resolved_with_limits"

CHANNELS = ("primary", "comparison", "operating_context")
QUESTIONS = ("source_status", "operator_update")
WAIT_SECONDS = (5, 10, 15, 20)
TOOLS = {
    "read_latest": {"channel": list(CHANNELS)},
    "lookup_map": {},
    "read_procedure": {},
    "ask_operator": {"question": list(QUESTIONS)},
    "save_assessment": {"status": [item.value for item in Disposition], "evidence_ids": "list"},
    "open_incident": {"evidence_ids": "list"},
    "handoff": {"evidence_ids": "list"},
    "wait": {"seconds": list(WAIT_SECONDS)},
}
REPORT_TOOLS = frozenset({"save_assessment", "open_incident", "handoff"})

class ExpandedEnvironment:
    def __init__(self, world):
        self.world = deepcopy(world)
        self.second = 0
        self.budget = ToolBudget()
        self.known = set()
        self.receipts = []

    def public_start(self):
        return {"alert": deepcopy(self.world["alert"]), "tools": deepcopy(TOOLS),
                "second": 0, "horizon": self.world["horizon_seconds"],
                "tool_call_limit": INFORMATION_CALL_LIMIT + REPORTING_CALL_LIMIT,
                "tool_call_budgets": public_limits(TOOLS)}

    def _context(self, artifact, value):
        return {"artifact": artifact, "source": "supplied-context", "observed_second": 0,
                "received_second": 0, "value": deepcopy(value), "unit": ""}

    def _deliver(self, record):
        self.known.add(record["artifact"])
        return {"status": "ok", "record": deepcopy(record)}

    def invoke(self, tool, arguments):
        if self.second >= self.world["horizon_seconds"] or not self.budget.take(tool):
            return {"status": "budget_exhausted", "second": self.second,
                    "tool_budget_remaining": self.budget.remaining()}
        self.second = min(self.world["horizon_seconds"], self.second + self.world["tool_seconds"])
        result = {"status": "invalid_request"}
        if tool == "read_latest" and set(arguments) == {"channel"} and arguments["channel"] in CHANNELS:
            result = self._read(arguments["channel"])
        elif tool == "ask_operator" and set(arguments) == {"question"} and arguments["question"] in QUESTIONS:
            result = self._read(arguments["question"])
        elif tool == "read_procedure" and not arguments:
            result = self._deliver(self._context("procedure", self.world["procedure"]))
        elif tool == "lookup_map" and not arguments:
            result = self._deliver(self._context("map", self.world["map"]))
        elif tool == "wait" and set(arguments) == {"seconds"} and type(arguments["seconds"]) is int and arguments["seconds"] in WAIT_SECONDS:
            self.second = min(self.world["horizon_seconds"], self.second + arguments["seconds"])
            result = {"status": "ok"}
        elif tool in REPORT_TOOLS:
            required = {"evidence_ids", "status"} if tool == "save_assessment" else {"evidence_ids"}
            refs = arguments.get("evidence_ids")
            if (set(arguments) == required and isinstance(refs, list) and refs
                    and all(isinstance(ref, str) for ref in refs) and len(set(refs)) == len(refs)
                    and set(refs) <= self.known
                    and (tool != "save_assessment" or arguments["status"] in set(Disposition))):
                receipt = {"receipt_id": "receipt-" + str(len(self.receipts) + 1),
                           "tool": tool, "second": self.second, "arguments": deepcopy(arguments)}
                self.receipts.append(receipt)
                result = {"status": "ok", "receipt": deepcopy(receipt)}
        elif tool not in TOOLS:
            result = {"status": "out_of_scope"}
        return {**result, "second": self.second, "tool_budget_remaining": self.budget.remaining()}

    def _read(self, channel):
        visible = [r for r in self.world["records"][channel] if r["received_second"] <= self.second]
        if not visible:
            return {"status": "no_record_available"}
        return self._deliver(max(visible, key=lambda r: (r["received_second"], r["observed_second"])))
