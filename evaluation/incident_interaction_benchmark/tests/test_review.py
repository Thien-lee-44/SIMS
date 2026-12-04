"""Check offline review boundaries using invented records."""

import unittest

from benchmark import blind_packet


def example_trace(status: str) -> dict[str, object]:
    observation = {"alert": "A pump status needs confirmation."}
    receipt = {"status": "ok", "receipt": {"receipt_id": "saved-assessment"}}
    event = {
        "action": {"tool": "save_assessment", "arguments": {"evidence_ids": ["desk-report"]}},
        "result": receipt,
        "decision_second": 2,
        "known_before_decision": ["desk-report"],
        "started_second": 2,
        "received_second": 3,
        "operator_summary": "The condition is unverified.",
    }
    return {
        "episode_id": "private-run-label",
        "status": status,
        "arm": "B2",
        "operator_summaries": ["The condition is unverified."],
        "turns": [
            {
                "turn": 1,
                "decision_second": 2,
                "role": "private-role-label",
                "request": {"public_environment": observation, "working_memory": "private note"},
                "known_before_decision": ["desk-report"],
                "tool_events": [event],
            }
        ],
    }


class BlindPacketTests(unittest.TestCase):
    def test_keeps_received_receipt_and_drops_workflow_metadata(self) -> None:
        packet = blind_packet(example_trace("completed"))
        self.assertEqual(packet["final_summary"], "The condition is unverified.")
        receipt = packet["decisions"][0]["tool_events"][0]["result"]["receipt"]
        self.assertEqual(receipt, {"receipt_id": "saved-assessment"})
        self.assertNotIn("private", str(packet))
        self.assertNotIn("B2", str(packet))

    def test_failed_run_keeps_earlier_text_without_a_final(self) -> None:
        packet = blind_packet(example_trace("model_terminal_failure"))
        self.assertIsNone(packet["final_summary"])
        self.assertEqual(packet["operator_summaries"], ["The condition is unverified."])
