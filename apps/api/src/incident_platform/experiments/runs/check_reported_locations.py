"""Check whether the model named the locations in the test report."""

import re
from collections.abc import Mapping

from pydantic import JsonValue, TypeAdapter, ValidationError

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.run_names import (
    SELECTED_B4_PREFIX,
    SPLIT_CLAIMS_SUFFIX,
)
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    READ_DIGITAL_TWIN,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.digital_twin.result_status import MAP_RESOLVED
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.planning_evidence import PLANNING_EVIDENCE_HANDLES_SUFFIX
from incident_platform.sop.location_models import StateCaseSopEvaluation
from incident_platform.tools.source_contracts import CaseSourceToolObservation

REPORTED_LOCATION_COVERAGE_VERSION = "check-reported-locations"
REPORTED_LOCATION_COVERAGE_SUFFIX = "-report-locations"
REPORTED_LOCATION_COVERAGE_FIELD = "b4_reported_location_coverage"
_GUIDANCE = (
    "An explicit reported location is a report, not a confirmed occurrence or a sensor's installed position. "
    "A successful Digital Twin search shows links in the saved map. If any planning tool calls remain, "
    "use source.dt.retrieve for a relevant unqueried resource listed here before finalizing, prioritizing "
    "separate reported locations over repeated or unrelated lookups. Keep any unqueried or unresolved location "
    "explicit in outcome.reason or the operator question. Do not imply the prior SOP evaluation used a new lookup."
)
_LOC = TypeAdapter(StableId)

_REPORT_ASSERTION = re.compile(
    r"\b(?:smoke\s+(?:(?:is|was|has been)\s+)?(?:reported|observed|seen)"
    r"|(?:reports?|observes?|sees?)\s+smoke|(?:report|observation)\s+of\s+smoke"
    r"|smoke\s+report\s+(?:concerns|identifies|locates|names|places|describes|at|in))\b", re.IGNORECASE,
)
_NON_ASSERTION = re.compile(
    r"\b(?:no|not|never|without|none|den(?:y|ies|ied)|hypothetical|historical)\b|\bfalse alarm\b",
    re.IGNORECASE,
)


def _affirmed_smoke_report(record: AnyEvidenceRecord) -> bool:
    if record.modality != "field_report":
        return False
    payload = record.payload
    # Use the existing typed report signal where present. Never override a
    # negative/unknown structured signal with text.
    if "smoke_reported" in payload:
        smoke = payload["smoke_reported"]
        return isinstance(smoke, Mapping) and smoke.get("status") == "known" and smoke.get("value") is True
    # A location-direct field report can assert smoke in restrained report
    # language. Require independent typed identity rather than extracting a
    # location from prose, device mounting or nearby equipment.
    target = payload.get("reported_location_id")
    observation = payload.get("observation")
    if not isinstance(target, str) or target != payload.get("reported_entity_id") or target not in record.entity_refs:
        return False
    if not isinstance(observation, str) or len(observation) > 1_024:
        return False
    return any(_REPORT_ASSERTION.search(clause) and not _NON_ASSERTION.search(clause)
               for clause in re.split(r"[.;!?]", observation))


def reported_location_coverage_enabled(configuration: str, suite: str, role: str | None) -> bool:
    base = suite.removesuffix(SPLIT_CLAIMS_SUFFIX).removesuffix(PLANNING_EVIDENCE_HANDLES_SUFFIX)
    return (configuration == B4 and role == ROLE_PLANNING and base.startswith(SELECTED_B4_PREFIX)
            and base.endswith(REPORTED_LOCATION_COVERAGE_SUFFIX))


def build_reported_location_coverage(
    records: tuple[AnyEvidenceRecord, ...],
    available: tuple[tuple[str, GraphQuery], ...],
    observations: tuple[CaseSourceToolObservation, ...],
    *, dt_mode: str, planning_lookup_slots: int,
) -> dict[str, JsonValue]:
    """Only explicitly asserted structured smoke reports select incident locations."""
    locations: dict[str, None] = {}
    invalid_locations = 0
    for record in records:
        payload = record.payload
        if not _affirmed_smoke_report(record):
            continue
        try:
            normalized = _LOC.validate_python(payload.get("reported_location_id"))
        except ValidationError:
            invalid_locations += 1
            continue
        locations.setdefault(normalized, None)

    pinned: dict[str, list[tuple[str, GraphQuery]]] = {}
    if dt_mode == DIGITAL_TWIN_ON:
        for resource_id, query in available:
            if query.kind == "location":
                pinned.setdefault(query.target_entity_id, []).append((resource_id, query))

    dt_by_resource: dict[str, list[DtContext]] = {}
    used_by_sop: list[tuple[str, GraphQuery]] = []
    for observation in observations:
        artifact = observation.artifact
        if observation.operation == READ_DIGITAL_TWIN and isinstance(artifact, DtContext):
            dt_by_resource.setdefault(observation.resource_id, []).append(artifact)
        if observation.operation in (CHECK_SOP, CHECK_SOP_MISSING) and isinstance(artifact, StateCaseSopEvaluation):
            used_by_sop.extend((item.context.context_id, item.query) for item in artifact.selection.contexts)

    rows: list[JsonValue] = []
    need_lookup = 0
    for location in locations:
        options = pinned.get(location, [])
        exact = [(artifact, query) for resource_id, query in options
                 for artifact in dt_by_resource.get(resource_id, ()) if artifact.query.to_graph_query() == query]
        usable = any(artifact.resolution_status == MAP_RESOLVED for artifact, _query in exact)
        if dt_mode == DIGITAL_TWIN_OFF:
            status = "not_evaluated_dt_off"
        elif not options:
            status = "no_pinned_lookup"
        elif not exact:
            status = "not_queried"
            need_lookup += 1
        else:
            status = "queried_resolved_topology" if usable else "queried_unresolved"
        rows.append({
            "reported_location_id": location,
            "lookup_status": status,
            "unqueried_resource": options[0][0] if status == "not_queried" else None,
            "used_by_saved_sop_evaluation": any(
                (artifact.context_id, query) in used_by_sop for artifact, query in exact),
        })
    slots = min(need_lookup, max(0, planning_lookup_slots)) if dt_mode == DIGITAL_TWIN_ON else 0
    return {
        "version": REPORTED_LOCATION_COVERAGE_VERSION,
        "dt_mode": dt_mode,
        "coverage_selection": "affirmed_typed_or_location_direct_smoke_reports_only",
        "physical_occurrence_confirmed": False,
        "reported_locations": rows,
        "invalid_or_unspecified_reported_location_count": invalid_locations,
        "planning_lookup_slots": slots,
        "unqueried_beyond_current_budget": need_lookup - slots,
        "guidance": _GUIDANCE,
    }


def latest_reported_location_coverage(requests: tuple[InferenceRequest, ...]) -> dict[str, JsonValue] | None:
    for request in reversed(requests):
        if request.context.role != ROLE_PLANNING or len(request.messages) != 2:
            continue
        message = request.messages[1]
        if message.role != "user" or f'"{REPORTED_LOCATION_COVERAGE_FIELD}"' not in message.content:
            continue
        try:
            material = strict_json_loads(message.content)
        except InvalidJsonError:
            continue
        coverage = material.get(REPORTED_LOCATION_COVERAGE_FIELD) if isinstance(material, dict) else None
        if isinstance(coverage, dict) and coverage.get("version") == REPORTED_LOCATION_COVERAGE_VERSION:
            return {key: value for key, value in coverage.items() if key != "guidance"}
    return None
