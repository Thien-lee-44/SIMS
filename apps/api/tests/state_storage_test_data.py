"""Sample database records built with the incident state and evidence helpers."""

from incident_state_test_data import RUN_ID, delta

from incident_platform.evidence.loader import parse_evidence
from incident_platform.evidence.model import EvidenceKind
from incident_platform.ingestion.service import AcceptedEvidence, EvidenceDelivery
from incident_platform.persistence.records import document_bytes
from incident_platform.state.binding import bind_incident_state, dump_state_binding
from incident_platform.state.delta import StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.saved_state import SAVED_STATE_KIND, parse_saved_state
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE


def saved_state_bytes(state: IncidentState, saved_state_id: str, delta_id: str | None) -> bytes:
    return document_bytes(
        parse_saved_state(
            {
                "schema_id": SAVED_STATE_KIND,
                "saved_state_id": saved_state_id,
                "saved_at": "2026-10-24T10:00:00.000000Z",
                "state_binding": dump_state_binding(bind_incident_state(state)),
                "delta_contract": {
                    "schema_id": "state_delta",
                    "change_rule": OPEN_INCIDENT_CHANGE_RULE,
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
    evidence_id: str, *, run_id: str = RUN_ID, value: bool = True, kind: EvidenceKind = EvidenceKind.RECORD
) -> AcceptedEvidence:
    document: dict[str, object] = {
        "schema_id": kind,
        "evidence_id": evidence_id,
        "source_id": "synthetic-source",
        "modality": "sensor",
        "payload": {"synthetic_fact": value},
        "entity_refs": [],
        "observed_at": "2026-10-24T09:00:00Z",
        "received_at": "2026-10-24T09:01:00Z",
    }
    if kind is EvidenceKind.WITH_SOURCE:
        document.update(
            raw_ref="test:synthetic",
            processing_steps=[{"operation": "synthetic-normalization", "producer": "synthetic-source"}],
            parent_evidence_ids=[],
        )
    return AcceptedEvidence(
        parse_evidence(document),
        EvidenceDelivery(
            run_id=run_id,
            scenario_id="synthetic-scenario",
            scenario_input_id="sample_reports",
            event_id="synthetic-event",
            sequence=1,
        ),
    )
