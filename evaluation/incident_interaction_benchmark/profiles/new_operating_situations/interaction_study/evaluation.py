"""Post-run replay and private scoring, outside model request construction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from .contracts import EnvironmentPort, object_list, object_map


class EvaluationPort(EnvironmentPort, Protocol):
    def result_for_scorer(self, expected: object) -> dict[str, object]: ...


def score_record(
    factory: Callable[[], EvaluationPort], expected: object, record: dict[str, object]
) -> dict[str, object]:
    environment = factory()
    first_valid_second: int | None = None
    first_handoff_second: int | None = None
    first_handoff: dict[str, object] | None = None
    earlier_valid = False
    regression = False
    for raw in object_list(record["tool_events"]):
        event = object_map(raw)
        chosen = object_map(event["action"])
        actual = environment.invoke(str(chosen["tool"]), object_map(chosen["arguments"]))
        if actual != event["result"]:
            raise ValueError("Saved tool reply differs from post-run replay")
        score = environment.result_for_scorer(expected)
        if (
            chosen["tool"] == "handoff"
            and actual.get("status") == "ok"
            and first_handoff_second is None
        ):
            second = actual["second"]
            if type(second) is not int:
                raise ValueError("Handoff clock is invalid")
            first_handoff_second = second
            first_handoff = {
                "second": second,
                "assessment_at_handoff": dict(score),
                "handoff_action": dict(chosen),
                "delivered_evidence_before_reply": event.get("known_before_decision"),
            }
        valid = score.get("pass") is True
        if valid and first_valid_second is None:
            second = actual["second"]
            if type(second) is not int:
                raise ValueError("Decision clock is invalid")
            first_valid_second = second
        if earlier_valid and not valid:
            regression = True
        earlier_valid = earlier_valid or valid
    score = environment.result_for_scorer(expected)
    handoff_required = score.get("handoff_required", True) is True
    return {
        "core_result": score,
        "first_handoff_snapshot": first_handoff,
        "first_handoff_pass": first_handoff is not None
        and object_map(first_handoff["assessment_at_handoff"]).get("pass") is True,
        "first_valid_handoff_second": first_valid_second,
        "first_handoff_second": first_handoff_second,
        "intermediate_handoff_coverage_lost": regression,
        "final_regression_after_valid_handoff": earlier_valid and score.get("pass") is not True,
        "last_supported_handoff": score.get("pass") is True,
        "scripted_contract_pass": score.get("pass") is True
        and (not handoff_required or (first_handoff is not None
             and object_map(first_handoff["assessment_at_handoff"]).get("pass") is True))
        and record["status"] == "completed",
        "not_a_model_result": True,
        "normal_control_covered": score.get("normal_control_covered", False),
        "physical_detection_validated": False,
    }
