import json
import unittest
from pathlib import Path

from architecture_study.json_io import object_list, object_map, text_value
from architecture_study.runner import stage_result
from architecture_study.workflow import Arm, WorkingState, build_request, initial_memory

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.document = json.loads(
            (ROOT / "test_data/equipment_status.json").read_text()
        )

    def test_all_arms_get_identical_available_facts(self) -> None:
        for stage in (1, 2, 3):
            requests = [
                build_request(self.document, arm, stage, initial_memory(arm))
                for arm in Arm
            ]
            sources = [
                json.loads(
                    text_value(object_map(object_list(request["input"])[1])["content"])
                )["source"]
                for request in requests
            ]
            self.assertEqual(sources[0], sources[1])
            self.assertEqual(sources[1], sources[2])
            for event in sources[0]["events"]:
                self.assertLessEqual(event["received_ms"], sources[0]["cutoff_ms"])
            self.assertEqual(len({r["max_output_tokens"] for r in requests}), 1)
            self.assertEqual(len({r["service_tier"] for r in requests}), 1)
            if stage == 3:
                self.assertEqual(requests[0]["text"], requests[2]["text"])

    def test_working_state_starts_empty_and_retains_the_model_reply(self) -> None:
        state = initial_memory(Arm.B2)
        self.assertTrue(all(value == [] for value in state.values()))
        self.assertEqual(state, initial_memory(Arm.B3))
        self.assertEqual(initial_memory(Arm.B1), {"note": ""})
        changed = WorkingState.model_validate(
            {**state, "observations": ["source event-001 reports concern"]}
        ).model_dump()
        request = build_request(self.document, Arm.B2, 2, changed)
        self.assertEqual(
            json.loads(
                text_value(object_map(object_list(request["input"])[1])["content"])
            )["previous_working_memory"],
            changed,
        )

    def test_incomplete_and_malformed_are_not_infra_or_success(self) -> None:
        receipt = {
            "elapsed_seconds": 1,
            "response": {
                "model": "gpt-6-luna",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
        }
        self.assertEqual(stage_result(receipt, Arm.B1, 1)["status"], "output_limit")
        body = object_map(receipt["response"])
        receipt["response"] = body
        body.update(
            status="completed",
            output=[
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "{wrong}"}],
                }
            ],
        )
        self.assertEqual(stage_result(receipt, Arm.B1, 1)["status"], "malformed_output")


if __name__ == "__main__":
    unittest.main()
