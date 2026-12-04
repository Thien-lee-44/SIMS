"""Expose actual tool identities and limits equally, without interpreting incident evidence."""
from copy import deepcopy
from .contracts import MODEL_TURN_LIMIT, object_map, text_value

def build_action_context(start: dict[str, object], acquired: list[dict[str, object]], turn: int) -> dict[str, object]:
    budgets = object_map(start["tool_call_budgets"])
    remaining = {name: object_map(value)["limit"] for name, value in budgets.items()}
    known: set[str] = set()
    receipts: list[dict[str, object]] = []
    for item in acquired:
        result = object_map(item["result"])
        if "tool_budget_remaining" in result:
            remaining = deepcopy(object_map(result["tool_budget_remaining"]))
        if result.get("status") != "ok":
            continue
        if "record" in result:
            known.add(text_value(object_map(result["record"])["artifact"]))
        if "receipt" in result:
            receipts.append(deepcopy(object_map(result["receipt"])))
    return {"evidence_artifact_ids": sorted(known), "completed_reporting_receipts": receipts,
            "remaining_model_replies_after_this": MODEL_TURN_LIMIT - turn - 1,
            "tool_budget_remaining": remaining}
