"""Verifier compaction must preserve every distinct source and sample binding."""
import json

from incident_platform.buildings.analysis.request_context import compact_verification_messages
from incident_platform.inference.model import Message


def messages():
    binding = {"entity_id": "sensor", "point": "temperature", "quantity": "temperature",
               "room_id": "room", "unit": "K", "value": 299.2,
               "collected_at": "2026-12-01T06:00:00Z", "display_time": {"collected": "Hanoi time"},
               "evidence_id": "sample", "simulated_observed_at": "2026-12-01T05:00:00Z", "simulation_second": 40}
    group = {key: binding[key] for key in ("entity_id", "point", "quantity", "room_id", "unit")}
    group["samples"] = [{**{key: binding[key] for key in ("collected_at", "display_time", "evidence_id", "simulated_observed_at", "simulation_second")},
                         "reported_value": binding["value"], "operating_references": [{"value": 298.9}]}]
    docs = [{"reported_measurements_by_room": [group]},
            {"verification_material": {"claims": "exact checked source material"}, "counterevidence": [{"value": 300.0}]},
            {"verification_reply": {"basis": "unchanged"}, "report_measurement_times": [binding],
             "source_assessment": {"source": None, "uncertainty": "retained"}}]
    return tuple(Message(role="user", content=json.dumps(d)) for d in docs)


def test_exact_redundant_index_is_removed_but_sources_and_counterevidence_are_unchanged():
    original = messages()
    compact = compact_verification_messages(original)
    before = [json.loads(m.content) for m in original]
    after = [json.loads(m.content) for m in compact]
    assert after[:2] == before[:2]
    assert after[2] == {k: v for k, v in before[2].items() if k != "report_measurement_times"}
    assert len(compact[-1].content) < len(original[-1].content)


def test_different_time_value_room_or_extra_metadata_keeps_the_binding():
    for key, value in (("collected_at", "2026-12-01T06:00:01Z"), ("value", 300.0),
                       ("room_id", "different_room"), ("provenance", "additional authority")):
        original = list(messages())
        doc = json.loads(original[-1].content)
        doc["report_measurement_times"][0][key] = value
        original[-1] = original[-1].model_copy(update={"content": json.dumps(doc)})
        compact = compact_verification_messages(tuple(original))
        assert json.loads(compact[-1].content) == doc


def test_no_comparison_group_or_non_json_message_is_not_dropped():
    original = (Message(role="system", content="Keep the exact validation rules."), messages()[-1])
    compact = compact_verification_messages(original)
    assert compact[0] == original[0]
    assert json.loads(compact[1].content) == json.loads(original[1].content)


def test_shared_sources_are_removed_only_when_the_complete_records_match():
    evidence = {"evidence_id": "sample", "payload": {"value": 299.2, "unit": "K"}}
    contradiction = {"evidence_id": "sample", "payload": {"value": 301.0, "unit": "K"}}
    context = {"context_id": "map_context", "entities": ["room"]}
    sop = {"sop_id": "procedure", "steps": ["inspect"]}
    material = {"claims": json.dumps([{"evidence": [evidence], "contexts": [context], "sops": [sop]}])}
    document = {"role_input": {"stored_evidence_records": [evidence, contradiction]},
                "source_material": {"contexts": [context], "sops": [sop], "evaluations": ["unchanged"]}}
    original = tuple(Message(role="user", content=json.dumps(d)) for d in
                     (document, {"verification_material": material}))
    result = [json.loads(m.content) for m in compact_verification_messages(original)]
    assert result[1] == {"verification_material": {"claims": json.loads(material["claims"])}}
    assert result[0]["role_input"] == {"stored_evidence_records": [contradiction],
                                      "stored_evidence_records_in_verification_material": ["sample"]}
    assert result[0]["source_material"] == {"contexts": [], "sops": [], "evaluations": ["unchanged"],
                                            "contexts_in_verification_material": ["map_context"],
                                            "sops_in_verification_material": ["procedure"]}
