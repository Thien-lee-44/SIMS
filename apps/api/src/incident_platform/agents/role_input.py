"""Build each role's input from accepted state and its linked evidence."""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.loader import dump_incident_state, parse_incident_state
from incident_platform.state.model import IncidentState

EvidenceKey = tuple[str, str]


@dataclass(frozen=True)
class RoleInput:
    basis: StateBinding
    json_text: str


def build_role_input(
    role: RoleDefinition,
    state: IncidentState,
    stored_evidence: Mapping[EvidenceKey, AnyEvidenceRecord],
) -> RoleInput:
    if role not in ROLE_SET:
        raise ValueError("This role is not in the run settings.")
    checked_state = parse_incident_state(dump_incident_state(state))
    document = dump_incident_state(checked_state)
    records = []
    for reference in checked_state.evidence_refs:
        key = reference.run_id, reference.evidence_id
        record = stored_evidence.get(key)
        if reference.run_id != checked_state.run_id or record is None:
            raise ValueError("State evidence is unavailable in this run")
        checked = parse_evidence(dump_evidence(record))
        if checked.evidence_id != reference.evidence_id:
            raise ValueError("The stored evidence ID does not match the incident state.")
        records.append(dump_evidence(checked))
    binding = bind_incident_state(checked_state)
    value = {
        "role_profile": role.version,
        "role_id": role.role_id,
        "basis": binding.model_dump(mode="json"),
        "state": {name: document[name] for name in role.state_fields},
        "stored_evidence_records": records,
    }
    return RoleInput(
        binding, json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
