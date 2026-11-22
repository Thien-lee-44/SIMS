"""Synthetic database fixtures composed from the reviewed State/Evidence helpers."""

from state_fixtures import RUN_ID, delta

from incident_platform.evidence.loader import parse_evidence
from incident_platform.ingestion.service import AcceptedEvidence, EvidenceDelivery
from incident_platform.persistence.records import document_bytes
from incident_platform.state.binding import bind_incident_state, dump_state_binding
from incident_platform.state.delta import StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.snapshot import parse_state_snapshot


def snapshot_bytes(state: IncidentState, snapshot_id: str, delta_id: str | None) -> bytes:
    return document_bytes(
        parse_state_snapshot(
            {
                "schema_id": "state_snapshot",
                "schema_version": "1.0.0",
                "snapshot_id": snapshot_id,
                "captured_at": "2026-10-24T10:00:00.000000Z",
                "state_binding": dump_state_binding(bind_incident_state(state)),
                "delta_contract": {
                    "schema_id": "state_delta",
                    "schema_version": "1.0.0",
                    "transition_rules_version": "state-transition-r1",
                },
                "checkpoint": {"kind": "initial"}
                if delta_id is None
                else {"kind": "delta", "delta_id": delta_id},
                "state": state.model_dump(mode="json"),
            }
        )
    )


def counter_delta(version: int, **overrides: object) -> StateDelta:
    return delta(
        version, [{"op": "increment_routing_counter", "counter": "retrieval"}], **overrides
    )


def evidence(
    evidence_id: str, *, run_id: str = RUN_ID, value: bool = True, version: str = "1.0.0"
) -> AcceptedEvidence:
    document: dict[str, object] = {
        "schema_id": "evidence_record",
        "schema_version": version,
        "evidence_id": evidence_id,
        "source_id": "synthetic-source",
        "modality": "sensor",
        "payload": {"synthetic_fact": value},
        "entity_refs": [],
        "observed_at": "2026-10-24T09:00:00Z",
        "received_at": "2026-10-24T09:01:00Z",
    }
    if version == "2.0.0":
        document.update(
            raw_ref="test:synthetic",
            provenance=[{"operation": "synthetic-normalization", "producer": "synthetic-source"}],
            derived_from_evidence_ids=[],
        )
    return AcceptedEvidence(
        parse_evidence(document),
        EvidenceDelivery(
            run_id=run_id,
            scenario_id="synthetic-scenario",
            scenario_version="r1",
            event_id="synthetic-event",
            sequence=1,
        ),
    )
