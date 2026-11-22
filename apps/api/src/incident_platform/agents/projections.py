"""Pure role inputs over explicit accepted State; no scenario, oracle or hidden history."""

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
class RoleProjection:
    """Immutable in-process prompt value; existing request artifacts retain its text."""

    basis: StateBinding
    json_text: str


def project_role_state(
    role: RoleDefinition,
    state: IncidentState,
    canonical_evidence: Mapping[EvidenceKey, AnyEvidenceRecord],
) -> RoleProjection:
    if role not in ROLE_SET:
        raise ValueError("unregistered role projection")
    retained = parse_incident_state(dump_incident_state(state))
    document = dump_incident_state(retained)
    records = []
    for reference in retained.evidence_refs:
        key = reference.run_id, reference.evidence_id
        record = canonical_evidence.get(key)
        if reference.run_id != retained.run_id or record is None:
            raise ValueError("State evidence is unavailable in this run")
        checked = parse_evidence(dump_evidence(record))
        if checked.evidence_id != reference.evidence_id:
            raise ValueError("canonical evidence identity differs from State")
        records.append(dump_evidence(checked))
    binding = bind_incident_state(retained)
    value = {
        "projection_version": role.version,
        "role_id": role.role_id,
        "basis": binding.model_dump(mode="json"),
        "state": {name: document[name] for name in role.state_fields},
        "canonical_evidence_records": records,
    }
    return RoleProjection(
        binding, json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
