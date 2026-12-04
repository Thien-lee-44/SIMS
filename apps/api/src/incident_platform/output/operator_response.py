"""Presentation guidance for final operator replies, without changing output contracts."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.buildings.simulation.zone_tracer import TracerSample
from incident_platform.evidence.model import EvidenceKind, EvidenceRecord, EvidenceWithSource

OPERATOR_RESPONSE_GUIDANCE = """
Operator response presentation (English; keep the supplied JSON schema and decision rules):
Apply this to the final operator-facing payload, not tool calls, state changes or verification.
Use the actual recommended_decision: recommend_action, request_information or human_handoff.
Do not rename these values, change approval requirements or introduce output fields.
- assessment.summary: begin with one short 'Context: ...' line saying what is being checked
  and where, using only supplied building/room/device identities. Follow with 'Main finding: ...':
  the most important evidence-supported finding, before long measurement comparisons.
  Include the measured change or range and its recorded collection interval when cited endpoints
  establish a trend; do not invent a change threshold or treat a model expectation as a measurement.
  If several supported problems need attention, use a short prioritized list of observed problems,
  not a list of speculative causes. Put per-room endpoint values in the cited evidence rather
  than repeating them in Main finding. Keep distinct supported findings even when one has no
  numeric reference. If a measured flow change matches a current-command model expectation,
  say so alongside the temperature finding; do not imply the change alone is a flow fault.
  Put supporting detail and uncertainty in the evidence and reason.
  Keep every summary assertion supported by assessment.claims. Do not invent a location,
  fault, normal-operation criterion or certainty. Keep limits and cause uncertainty in outcome.reason.
  When an alert has a recorded temporal or multi-location basis, prioritize that supported pattern.
  Use registered historical measurements to describe its direction and duration; do not reduce a
  trend to its final sample. A small difference between sensors is not an anomaly merely because
  the written numbers differ. Interpret it only with supplied uncertainty or an applicable criterion.
- proposed_actions[].description: for each applicable, cited action, use 'Next action: ...'
  with its exact target. Put the first concrete step in one sentence: who, where/equipment,
  which quantity to obtain, and the required operating condition. Use at most one short
  conditional follow-up. Put interpretation branches and detailed conditions in an explicit
  'Details: ...' block in the same description; retain every applicable safety imperative
  in the immediate instruction. Follow with 'Required result: ...' only when the cited procedure
  supports what the operator needs to obtain. Target the unresolved material finding, not an
  incidental numeric difference. A measurement check is not equipment control.
- recommend_action: present the checked proposed actions; do not manufacture equipment actions
  to fill a section. Keep this verdict even when its justified action is a measurement recheck.
- request_information: mandatory_missing_information[].question must say exactly what is needed
  and where/time/unit only when supported. Preserve registered missing_information_id and required_by;
  do not invent mandatory items. These questions are the next action and missing information.
- human_handoff: outcome.operator_decision_requested must state what needs human review and why.
  When competing explanations prevent a decision, request the observation or read-only comparison
  that would distinguish them, its supported location, and how each result changes the next decision.
  Format this field as 'Next action: ...' for the first concrete step and at most one short
  conditional follow-up, then 'Details: ...' for targets, alternate interpretations and limits.
  Do not put a whole decision tree in the immediate instruction. Keep urgent safety actions visible.
  Use registered DT points and applicable SOP checks when available. If the distinguishing signal
  is not registered or has not been measured, explicitly ask the operator to obtain that missing
  measurement through the authorized procedure; do not invent a sensor, value or inspection result.
  Repeating the same ambiguous readings or saying only "review the evidence" is not a distinguishing
  check. Name the actual distinguishing quantity and mapped equipment, not only generic
  "demand/feedback/output" categories. If its point or service location is not established, ask
  the operator to establish that specific location or reading first. A configured design target
  is not a measured current setpoint. For competing thermal-delivery and heat-load explanations,
  a supply-air temperature check is useful only after the serving equipment, current cooling request
  and comparison target have been established from checked context or obtained by the operator.
  If any of these is missing, name it as the first information to establish; never claim it was measured.
  Use the direction and physical meaning of the comparison: while cooling is requested,
  supply air warmer than its applicable target supports insufficient cooling at that observation;
  any disagreement, including cooler air, does not automatically support that conclusion.
  Meeting the supply-temperature target does not rule out insufficient delivered airflow or
  capacity. Check achieved flow/delivery against the supported requirement before preferring
  heat gain; if that evidence is missing, keep both explanations open. Do not declare an
  individual failed component. Describe the authorized procedure in operational language;
  keep internal identifiers and development-oriented titles in citations, not operator prose.
  If a proposed procedure requires evidence not yet established (including co-location or
  an independent measured reference), do not present the conditional follow-up as approved.
  Use a handoff to establish the missing location/reference or arrange an appropriate inspection.
  If no supported check or authorized procedure is available, name that limitation and ask
  the operator to arrange an appropriate inspection, without prescribing an unsupported operation.
  Name a responsible person/role only if supplied and authorized; otherwise say operator.
  Do not turn a handoff into permission to operate equipment.
- Key evidence belongs in the existing cited assessment.claims: retain source IDs, units,
  entities and observation times, distinguishing simultaneous measured and reference values.
- outcome.reason: use one or two plain sentences about uncertainty that changes the operator's
  decision. Keep raw posterior percentages, internal field inventories, Digital Twin/mapping/label
  terminology and detailed sensor provenance in cited evidence or audit, not this paragraph.
  Do not use demo, exercise or simulation status as the reason a source is unconfirmed.
  Explain what the readings and diagnostic model support and which competing explanations
  they cannot distinguish, or the specific missing evidence that changes the next decision.
  Exercise provenance belongs once in the surrounding UI/audit, not incident prose.
  Do not hide an unavailable reading that changes the next step. Explain model-versus-measurement
  provenance in plain words only where needed for that decision. Avoid repeating Main finding.
  Explain uncertainty and limitations plainly. A source search that did not run
  or has no saved result is different from one that ran but could not identify a source,
  and both are different from an execution failure. Do not turn any into a confirmed cause.
  Say "The source could not be identified." when that is the supported result; never expose
  transport wording such as "source class is null" or a null field name in operator prose.
  Use 'Missing information: ...' or 'Control recommendation: ...' lines only when applicable
  and supported by the existing payload and sources. Never invent controls or claim no controls
  are needed merely because the action list is empty.
Writing:
- State the fact or requested step first. Use plain English and short sentences; leave out
  introductory filler, repeated conclusions and commentary about the analysis process.
- Give each section a job: Main finding says what changed; Next action says what to do;
  Required result says what evidence or decision the action should produce, without repeating
  its instructions. Keep every condition, target and required item.
- In outcome.reason, explain why the next step is justified and state each distinct limit once.
  Do not repeat the measurement list or retell the finding. Keep qualifications about scope,
  timing, missing evidence and uncertain causes; brevity must not make a claim more certain.
- Keep names, values, units, times, citations and permissions unchanged. Do not shorten by
  dropping a distinct fact or safety condition. Do not add a closing recap.
Use supplied operator_time_labels or display_time text for dates, labelled by clock type. Never
convert simulation seconds or report receipt time into a claimed physical observation time.
Use operator display units supplied by checked context: absolute temperatures in °C,
temperature changes in °C without subtracting 273.15, and mass airflow in kg/s.
Comparisons or deltas are optional and require evidence; retain original quantities in citations.
Distinguish measured change between two collection times from measured-minus-model difference at
one collection time. A changed flow can still match the current-command model at both endpoints.
If reporting a percentage change, use the first measured value as its basis and never divide by zero.
For smoke/fire, lead with the observed detector status, its registered point, room/floor and
recorded time. Use active/inactive for indicator states, not internal field names or raw boolean values.
Report any attached timestamped CO trend in ppm only through the alert cutoff;
call model-derived values "Estimated CO" or "CO estimate"; reserve "CO reading" for an actual
sensor. The visible exercise banner carries simulation provenance once; retain the full basis
in structured evidence and audit, without repeating it in every section. No future sample or concentration
proves ignition, origin, spread or a physical exposure level. The exercise banner states simulation
provenance once; avoid repeating "illustrated indicator" in every sentence.
Next action is an immediate protective handoff: name the supported responsible site role and
approved procedure/link when present, and communicate detector status, exact area, observation
time and available CO trend. Do not wait for CO or source identification before that handoff.
If no site role/contact/procedure is supplied, address the operator and explicitly ask them to
use the site's established incident-reporting process to reach its authorized safety contact;
do not invent a contact, route, entry instruction or equipment operation. State origin uncertainty
once in Reason and limits. Distinguish a person report from a detector observation.
Omit unsupported/inapplicable sections, tables and empty measurement fields. Keep the finding
and next action ahead of long timelines. Preserve the full evidence and citations in their
existing fields. Do not add facts, thresholds, permissions or actions to satisfy this layout.
"""


def operator_time_labels(material: object) -> list[dict[str, str]]:
    """Format explicit source timestamps only; never derive a clock from elapsed seconds."""
    if isinstance(material, str):
        try:
            material = json.loads(material)
        except json.JSONDecodeError:
            return []
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    def visit(value: object) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            identity = value.get("evidence_id")
            schema = value.get("schema_id")
            source_type = EvidenceWithSource if schema == EvidenceKind.WITH_SOURCE else EvidenceRecord
            checked = None
            if schema in (EvidenceKind.WITH_SOURCE, EvidenceKind.RECORD):
                try:
                    checked = source_type.model_validate(value)
                except ValidationError:
                    pass
            if checked is not None and isinstance(identity, str):
                operations = ({step.operation for step in checked.processing_steps}
                              if isinstance(checked, EvidenceWithSource) else set())
                payload = checked.payload
                is_reference = payload.get("measurement_role") == "independent_operating_reference"
                is_illustration = "read_fire_illustration" in operations and payload.get("illustration") is True
                observation_clock = (
                    "reference_record_time_not_sample_time" if is_reference else
                    "reported" if checked.modality == "field_report" else
                    "illustration_indicator_recorded" if is_illustration else
                    "collected" if "read_simulation_signal" in operations else "observed"
                )
                for name, stamp, kind in (
                    ("observed_at", checked.observed_at, observation_clock),
                    ("received_at", checked.received_at, "received"),
                ):
                    original_stamp = value[name]
                    assert isinstance(original_stamp, str)
                    instant = datetime.fromisoformat(stamp)
                    rows[(identity, name, stamp)] = {
                        "evidence_id": identity, "field": name, "timestamp": original_stamp, "clock": kind,
                        "display": instant.astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%d %b %Y %H:%M:%S Hanoi time"),
                    }
                co_samples = payload.get("co_samples")
                if is_illustration and isinstance(co_samples, (list, tuple)):
                    for raw_sample in co_samples:
                        try:
                            sample = TracerSample.model_validate(raw_sample)
                        except ValidationError:
                            continue
                        if sample.room_id not in checked.entity_refs or datetime.fromisoformat(sample.observed_at) > datetime.fromisoformat(checked.observed_at):
                            continue
                        rows[(identity, sample.point_id, sample.observed_at)] = {
                            "evidence_id": identity, "field": "observed_at", "timestamp": sample.observed_at,
                            "clock": "illustration_indicator_recorded",
                            "display": datetime.fromisoformat(sample.observed_at).astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%d %b %Y %H:%M:%S Hanoi time")}
            for item in value.values():
                visit(item)
    visit(material)
    return list(rows.values())


def operator_response_instructions(
    instructions: str, role_id: str | None = None, material: object = None,
) -> str:
    """Only final-output producers receive guidance; stored roles stay unchanged."""
    if role_id is not None and role_id != ROLE_PLANNING:
        return instructions
    times = operator_time_labels(material)
    return instructions + "\n" + OPERATOR_RESPONSE_GUIDANCE.strip() + (
        "\noperator_time_labels (display only; cite original sources): " + json.dumps(times)
        if times else ""
    )
