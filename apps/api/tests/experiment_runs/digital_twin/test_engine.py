from __future__ import annotations

import copy
import json
import unittest

from dt_benchmark_test_setup import shared_test_workspace

from incident_platform.experiments.digital_twin.common import load_json
from incident_platform.experiments.digital_twin.engine import run_case, validate_decision
from incident_platform.experiments.digital_twin.provider import Completion

ROOT = shared_test_workspace()


class ScriptClient:
    def __init__(self, commands, model="test-model"):
        self.commands = iter(commands)
        self.model = model
        self.inputs = []

    def complete(self, messages, call_id, deadline=None):
        self.inputs.append(copy.deepcopy(messages))
        command = next(self.commands)
        text = command if isinstance(command, str) else json.dumps(command)
        return Completion(
            text,
            self.model,
            {"available": True, "input_tokens": 10, "output_tokens": 3, "cached_input_tokens": 0},
            "stop",
            1,
        )


class SmallContext:
    def initial_context(self):
        return {
            "status": "available",
            "source_refs": ["map:fixture"],
            "visible_entity_ids": ["P", "Q", "R"],
            "data": {},
        }

    def tool_help(self):
        return {"available": True}

    def lookup(self, arguments, elapsed_seconds=0):
        return self.initial_context()

    def stats(self):
        return {}


def fixture():
    case = {
        "case_id": "event-fixture",
        "building_id": "building-fixture",
        "group": "hidden-group",
        "layout_group": "heldout",
        "split": "evaluation",
        "task": "Assess the report",
        "as_of": "2026-09-01T09:00:00Z",
        "deadline_seconds": 600,
        "initial_evidence": [
            {
                "evidence_id": "report-start",
                "text": "Point P is unusual.",
                "entity_ids": ["P"],
                "observed_at": "2026-09-01T09:00:00Z",
                "received_at": "2026-09-01T09:00:00Z",
            },
            {
                "evidence_id": "report-later",
                "text": "late-field-unique-text",
                "entity_ids": ["R"],
                "observed_at": "2026-09-01T09:00:50Z",
                "received_at": "2026-09-01T09:01:40Z",
            },
        ],
        "automatic_readings": [
            {
                "reading_id": "automatic-later",
                "point_id": "Q",
                "value": 123.4567,
                "unit": "degC",
                "observed_seconds": 50,
                "available_seconds": 70,
            }
        ],
        "extra_readings": [
            {
                "reading_id": "extra-later",
                "point_id": "P",
                "value": 34.5678,
                "unit": "degC",
                "observed_seconds": 40,
                "available_seconds": 80,
            }
        ],
    }
    building = {"data_as_of": "2026-09-01T08:59:00Z", "scope_complete": True}
    sops = [
        {
            "sop_id": "fixture",
            "actions": [{"action_id": "notify_operator", "requires_target": False}],
        }
    ]
    decision = {
        "outcome": "handoff",
        "incident_status": "uncertain",
        "location_ids": [],
        "monitor_room_ids": [],
        "next_measurements": [],
        "actions": [{"action_id": "notify_operator", "target_ids": []}],
        "evidence_refs": ["report-start"],
        "reason": "Need additional evidence.",
    }
    return case, building, sops, decision


class EngineTests(unittest.TestCase):
    def run_commands(self, commands, method="typed_dt", model="test-model"):
        case, building, sops, _ = fixture()
        config = load_json(ROOT / "configs/protocol.json")
        events = []
        client = ScriptClient(commands, model)
        result = run_case(
            case,
            building,
            sops,
            method,
            0,
            config,
            SmallContext(),
            client,
            events.append,
            "test-model",
        )
        return result, client, events

    def test_replay_hides_future_samples_and_receipt_time(self):
        *_, decision = fixture()
        commands = [
            {
                "kind": "tool",
                "tool": "read_sensor",
                "arguments": {"point_id": "P", "at_seconds": 0},
            },
            {"kind": "tool", "tool": "wait", "arguments": {"until_seconds": 70}},
            {"kind": "tool", "tool": "wait", "arguments": {"until_seconds": 100}},
            {"kind": "decision", "decision": decision},
        ]
        result, client, events = self.run_commands(commands)
        initial = json.dumps(client.inputs[0])
        self.assertNotIn("123.4567", initial)
        self.assertNotIn("34.5678", initial)
        self.assertNotIn("late-field-unique-text", initial)
        self.assertNotIn("hidden-group", initial)
        self.assertNotIn('"layout_group"', initial)
        self.assertNotIn("123.4567", json.dumps(client.inputs[1]))
        self.assertIn("123.4567", json.dumps(client.inputs[2]))
        self.assertNotIn("late-field-unique-text", json.dumps(client.inputs[2]))
        self.assertIn("late-field-unique-text", json.dumps(client.inputs[3]))
        self.assertEqual(result["sensor_reads"], 1)
        reading = next(e for e in events if e.get("tool") == "read_sensor")
        self.assertEqual(reading["result"]["status"], "no_reading")
        self.assertEqual(result["status"], "completed")

    def test_unknown_point_cannot_be_enumerated_through_read_tool(self):
        *_, decision = fixture()
        result, _, events = self.run_commands(
            [
                {
                    "kind": "tool",
                    "tool": "read_sensor",
                    "arguments": {"point_id": "INVENTED", "at_seconds": 0},
                },
                {"kind": "decision", "decision": decision},
            ]
        )
        self.assertEqual(result["sensor_reads"], 0)
        self.assertEqual(result["tool_calls"], 1)
        self.assertTrue(any(e["type"] == "interaction_error" for e in events))

    def test_invalid_output_repair_consumes_the_same_budget(self):
        *_, decision = fixture()
        result, client, _ = self.run_commands(
            ["not-json", {"kind": "decision", "decision": decision}]
        )
        self.assertEqual(result["model_calls"], 2)
        self.assertIn("normal", json.dumps(client.inputs[0]))
        self.assertEqual(result["status"], "completed")

    def test_model_identity_change_stops_without_scoring_decision(self):
        *_, decision = fixture()
        result, _, _ = self.run_commands(
            [{"kind": "decision", "decision": decision}], model="different-model"
        )
        self.assertEqual(result["status"], "api_error")
        self.assertTrue(result["model_drift_detected"])
        self.assertIsNone(result["decision"])

    def test_validator_is_source_neutral_and_rejects_unseen_citations(self):
        _, _, sops, decision = fixture()
        for citation in ("map:fixture", "sql-row:fixture", "text:fixture", "rdf:fixture"):
            value = dict(decision, evidence_refs=[citation])
            self.assertTrue(validate_decision(value, sops, {citation}, {"P"}, {"P"}, True)["ok"])
            self.assertFalse(validate_decision(value, sops, set(), {"P"}, {"P"}, True)["ok"])

    def test_stale_context_does_not_override_direct_field_evidence(self):
        _, _, sops, decision = fixture()
        decision.update(outcome="recommend_action", location_ids=["R"])
        self.assertFalse(
            validate_decision(decision, sops, {"report-start"}, {"P", "R"}, {"P"}, False)["ok"]
        )
        self.assertTrue(
            validate_decision(decision, sops, {"report-start"}, {"P", "R"}, {"P", "R"}, False)["ok"]
        )


if __name__ == "__main__":
    unittest.main()
