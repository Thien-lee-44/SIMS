"""Attach the saved report measurements to their own model requests."""

import json
import math
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from pydantic import JsonValue

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.verification_source_choices import (
    CHECKED_CLAIM_SOURCES,
    checked_claim_sources,
)
from incident_platform.buildings.reports.demo_reports import READ_OPERATOR_REPORT
from incident_platform.buildings.reports.incident_context import ReportBuildingContext, TimedReading
from incident_platform.buildings.reports.reading_map import ReadingPath
from incident_platform.buildings.simulation.observations import ReadingKind
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.inference.model import InferenceRequest, Message, RunContext
from incident_platform.output.model import STATUS_FOR_RECOMMENDED_DECISION
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.state.binding import StateBinding

if TYPE_CHECKING:
    from incident_platform.buildings.analysis.building_analysis import BuildingAnalysisInput


def scoped_building_readings(
    building: ReportBuildingContext,
) -> tuple[tuple[TimedReading, ...], tuple[TimedReading, ...], tuple[ReadingPath, ...]]:
    physical_kinds = (ReadingKind.TEMPERATURE, ReadingKind.AIRFLOW)
    paths = {(path.point, path.entity_id) for path in building.paths}
    def available(value: TimedReading) -> bool:
        # TimedReading is checked at the database read boundary.
        return (
            value.reading.kind in physical_kinds
            and (value.reading.point, value.reading.entity_id) in paths
            and building.through_simulation_second is not None
            and value.simulation_second <= building.through_simulation_second
            and datetime.fromisoformat(value.received_at) <= datetime.fromisoformat(building.read_at)
        )
    latest = tuple(value for value in building.latest if available(value))
    readings = tuple(value for value in building.history if available(value))
    measured = {(value.reading.point, value.reading.entity_id) for value in (*latest, *readings)}
    visible_paths = tuple(path for path in building.paths if (path.point, path.entity_id) in measured)
    return latest, readings, visible_paths


def building_evidence_filter(inputs: "BuildingAnalysisInput") -> Callable[[AnyEvidenceRecord], bool]:
    _, _, visible_paths = scoped_building_readings(inputs.building)
    entities = frozenset([*(path.entity_id for path in visible_paths), *(v.room_id for v in inputs.building.indicators)])
    def can_cite(record: AnyEvidenceRecord) -> bool:
        return visible_building_record(
            record.model_dump(mode="json"), entities, inputs.building,
            selected_report_id=inputs.report.record.evidence_id,
        )
    return can_cite


def building_request_context(
    inputs: "BuildingAnalysisInput", *, source_guide: dict[str, JsonValue] | None = None,
) -> Callable[[ToolEpisodeHistory, InferenceRequest], InferenceRequest]:
    building = inputs.building
    latest, readings, visible_paths = scoped_building_readings(building)
    entities = frozenset([*(path.entity_id for path in visible_paths), *(v.room_id for v in building.indicators)])
    selected_report_id = inputs.report.record.evidence_id
    saved_building_context: dict[str, object] = {
        "incident_id": inputs.basis.incident_id,
        "report_id": inputs.report.record.evidence_id,
        "building_run_id": building.run.run_id,
        "building_source": building.run.source.model_dump(mode="json"),
        "report_context_checksum": hash_bytes(write_model_json(building)),
        "report_received_at": building.report_received_at,
        "read_at": building.read_at,
        "through_simulation_second": building.through_simulation_second,
        "source_state": building.source_state,
        "paths": [value.model_dump(mode="json") for value in visible_paths],
        "latest": [value.model_dump(mode="json") for value in latest],
        "history": [value.model_dump(mode="json") for value in readings],
        "indicator_observations": [value.model_dump(mode="json") for value in building.indicators],
    }
    document: dict[str, object] = {
        "analysis_task": "Assess the reported physical measurements in the named rooms and at their recorded times. Compare independently measured references when available, or explicitly labelled physical model expectations based on published operating context. Never present a model expectation as a measured healthy reference. State the uncertainty and what the observations support within their scope. The saved reports are the subject of this review; a separate unstated concern is not a prerequisite. Keep conclusions about unmeasured channels separate.",
        "checked_source_guide": source_guide,
        "analysis_scope": {"room_ids": sorted({path.room_id for path in visible_paths} | {v.room_id for v in building.indicators}),
                           "instruction": "Address the selected operator question for each named room and requested physical quantity; distinguish measured comparisons from cause certainty."},
        "output_contract": {
            "decision_status": dict(STATUS_FOR_RECOMMENDED_DECISION),
            "decision_requirements": {
                "recommend_action": "Requires at least one cited proposed action, no unresolved conflicts and no mandatory missing information. A recommendation may be a justified follow-up check; it need not assert a confirmed cause.",
                "request_information": "Requires at least one actual registered mandatory missing-information item. Do not choose this decision merely because the cause is uncertain when no mandatory item exists.",
                "human_handoff": "Use when an operator decision is needed; state that decision in outcome.operator_decision_requested. Other outcomes require that field to be null.",
            },
            "mandatory_information": "List exactly the mandatory missing-information items registered in the current incident state and returned by its source checks. Do not invent required item IDs in the final payload. Other clarification requests can be cited proposed actions.",
            "assessment_summary": "Lead Main finding with the material pattern, affected locations and collection time, not a list of inputs. Use the checked comparisons and their uncertainty; distinguish the dominant change from small accompanying shifts without inventing alarm thresholds. Order assessment claims with the decisive comparisons first, then secondary observations. Cite the measured record and the actual comparison source for each comparison. Distinguish a physical-model forecast from an independently measured operating reference. Keep assessment.summary to facts supported by its cited claims. Put uncertainty and missing source limits in outcome.reason rather than combining them into a factual measurement claim. State a classification only when the cited evidence supports it; normal operation requires evidence consistent with the published operating context and an appropriate model or measured reference, not merely absence of demonstrated faults. A simulated smoke indicator establishes a protective review need, not a confirmed fire, origin or spread.",
            "action_specificity": "When the checked evidence supports an equipment candidate, name the mapped component and affected location, the actual read-only comparison or inspection, and the result that changes the decision. Use only available measured signals and matched references; name any missing measurement to obtain. Include conditional maintenance or human escalation only when the cited procedure permits it. An estimated source is not physical confirmation and does not authorize control changes. Use a more specific applicable inspection template when comparisons and checked component/location evidence support it; state what available output to compare and what missing direct check to obtain, then the template’s conditional escalation. Do not repeat a request to confirm point/unit/time that the saved evidence already establishes. If no candidate can be mapped, explain that precise missing link instead of claiming no measurements exist.",
            "proposed_action_support": "Every clause of a proposed action must be supported by the cited applicable SOP step. Do not expand a cited procedure with an extra objective or an unsupported question. A reasonable-sounding action is not sufficient evidence of procedure support.",
            "citation_integrity": "Copy each complete citation object from the supplied claim material. In particular, artifact_hash must keep every field from the supplied reference, including hash_fields, hash_algorithm, json_format and value. Do not rebuild a citation from its ID or digest alone.",
            "claim_identity": "Every assessment claim and every proposed action is a separate material claim. Use a globally unique claim_id for each; an action claim_id does not reference an assessment claim_id.",
        },
        "time_semantics": {"presentation": "Use the supplied display_time.collected text for operator-facing observation times, labelled Collected. It is the recorded wall-clock collection time in Hanoi. If an exact sample binding is unavailable, say Collection time unavailable. Simulation offsets and scenario clocks are audit context only, never operator observation times. Do not convert them into current calendar time.","report_observed_at": "Wall-clock collection time for a system sensor report; operator reports use submission time.", "simulated_observed_at": "Simulation origin plus simulation_second. Accelerated simulation does not advance the wall clock at the same rate.", "availability": "received_at and read_at are wall-clock availability times."},
        "saved_building_context": saved_building_context,
        "source_assessment_interpretation": "Report the supplied source estimate and its selected readings as an algorithm result in outcome.reason, separately from physical claims and proposed operations. A non-null source is a model-based estimate, not proof of a unique physical cause. A null source is inconclusive, not normal. Rooms to watch are candidates from the independent model paths, not confirmed origins. Compare the estimate with the measured temporal changes without converting it into an operational instruction.",
        "source_assessment": {
            "status": "available" if inputs.source_assessment is not None else "unavailable",
            "reason": inputs.source_assessment_reason,
            "result": inputs.source_assessment.model_dump(mode="json")
            if inputs.source_assessment is not None else None,
        },
    }

    def prepare(history: ToolEpisodeHistory, request: InferenceRequest) -> InferenceRequest:
        if history.execution.initial_basis != inputs.basis or (
            request.context.run_id, request.context.incident_id, request.context.trace_id,
        ) != (inputs.basis.run_id, inputs.basis.incident_id, inputs.trace_id):
            raise ValueError("The saved building context belongs to another analysis.")
        profile = history.execution.profile
        current = {**document, "response_identity": {
            "run_id": request.context.run_id,
            "incident_id": request.context.incident_id,
            "evidence_reference_run_id": request.context.run_id,
            "instruction": "Copy these complete identifiers into every state delta and nested evidence reference. Never shorten, reconstruct, or substitute an independent measurement recording ID for the incident run ID. Evidence record IDs must be copied from the supplied records.",
        }, "source_tool_budget": {
            "remaining_attempts": max(0, profile.tool_limits.max_attempts - history.tool_attempts),
            "remaining_rounds": max(0, profile.role_execution.max_tool_rounds - history.tool_rounds),
        }}
        scoped = _scope_messages(request.messages, entities, building, selected_report_id=selected_report_id)
        bound_times = report_measurement_times(scoped, (*latest, *readings), visible_paths)
        current["report_measurement_times"] = bound_times
        groups = report_comparison_groups(scoped, bound_times)
        procedure_choices = procedure_citation_choices(scoped)
        role_basis = role_response_basis(scoped, request.context)
        if request.context.role == ROLE_PLANNING:
            current["reply_coverage"] = {
                "channels": reply_channels(visible_paths, bound_times),
                "instruction": (
                    "Read the selected report's question. Cover each requested room and quantity "
                    "in the structured final answer, not just in the role reasoning. Include steady "
                    "or unchanged channels as well as changes. You may combine matching findings "
                    "only if you name all the rooms and quantities the claim covers. If a requested "
                    "comparison has no saved measurement or no reference at the same time, say "
                    "what is unavailable in outcome.reason, not as an assessment claim. "
                    "An operating reference cannot prove that a report is absent; do not cite it "
                    "to support an absence claim or include such a claim in the summary. Use the "
                    "reported_measurements_by_room entries to match each number and time to its "
                    "own evidence ID. A history reading without a report ID is context, not a "
                    "replacement citation. Quote exact sample values only when needed to explain "
                    "a change or answer a request for numbers. For steady or matching series, state "
                    "the result and the times without repeating every value. Write one short claim "
                    "per room or shared finding rather than one claim per sample. Keep the summary "
                    "brief and do not repeat the same comparisons in outcome.reason. Complete the "
                    "required reply fields and close the JSON before ending."
                ),
                "explain_changes": (
                    "Separate a change from the earlier report at that point from a difference "
                    "against the independent reference at that same time. A dip and later return "
                    "do not establish a departure from the reference when all samples match it. "
                    "A second sensor in the same room is a different reported channel, even if "
                    "its name contains reference. Compare each sensor with the supplied "
                    "operating_references for its own channel and time. Two sensors can agree "
                    "with each other and both differ from their independent references."
                ),
                "building_links": (
                    "When physical comparisons or a source estimate suggest an equipment check, or "
                    "the question asks how registered equipment and rooms are connected, "
                    "retrieve the matching relations resources from checked_source_guide before "
                    "preparing the final answer. Use the listed tool and resource ID once for "
                    "each requested relation that has not already been checked. Before proposing "
                    "an inspection, retrieve the named candidate component location resource too. "
                    "A supply-branch relationship does not locate its individual components. The resource "
                    "list identifies what to check, not what the result proves. "
                    "Put each equipment path in its own claim, separate from measurement claims. "
                    "For a map claim, state only the exact two entities and relationship that "
                    "the cited map context shows. A link from an outlet to an air handler does "
                    "not establish a link from any sensor to the outlet. Do not add a sensor "
                    "association to an equipment relationship claim. If needed, put a separately "
                    "supported association in its own claim with its own source. A room's saved "
                    "path or a different handler's context is not sufficient. If a requested path "
                    "is still unconfirmed, say whether no matching source was available, the "
                    "returned context did not show the link, or the link was not checked."
                ),
                "checked_procedure_available": bool(procedure_choices),
                "procedure_use": (
                    "If a checked procedure citation is already listed, use it instead of "
                    "checking the same procedure again for the same question. Use the remaining "
                    "tool rounds for any requested relationships that still need checking."
                ),
            }
        if request.context.role == ROLE_VERIFICATION:
            # The verifier already receives exact registered evidence per claim.
            # Keep source-search readings and report bindings, without another raw history copy.
            current["saved_building_context"] = {
                key: value for key, value in saved_building_context.items()
                if key not in ("latest", "history")
            }
            if history.acceptance is None:
                raise ValueError("Verification needs a saved review with its original claims.")
            current[CHECKED_CLAIM_SOURCES] = checked_claim_sources(history.acceptance.source_material)
            current["verification_reply"] = {
                "basis": role_basis,
                "instruction": (
                    "Use the flat object above as the top-level basis in your verification "
                    "reply. Do not wrap it in kind or state; the separate acceptance_context "
                    "is used for review, not copied into the reply. For each claim check the "
                    "cited point, time, quantity and value against that same evidence record. "
                    "Compare supplied differences with representation_error_bound: discrepancies within "
                    "that bound are numeric representation, not a measurement conflict. This bound "
                    "does not relax source, channel, unit, time, uncertainty or cause checks. "
                    "Return one check per claim. In source_ids select only supporting IDs "
                    "under that claim in checked_claim_sources, each at most once. "
                    "Do not copy full references or select IDs from a different claim."
                ),
            }
        comparison = Message(role="user", content=json.dumps({
            "assigned_response_role": {
                "role_id": request.context.role,
                "role_profile": request.prompt.instruction_set,
                "basis": role_basis,
                "basis_instruction": "Copy this flat StateBinding as response.basis. The acceptance context uses a different kind/state wrapper; do not copy that wrapper into a role response.",
                "claim_checks_allowed": request.context.role == ROLE_VERIFICATION,
                "final_payload_allowed": request.context.role == ROLE_PLANNING,
                "proposal_guidance": "For this read-only review, report comparisons in reason and the planning payload. Do not add state proposals merely to repeat measurements or comparisons already supplied. Use proposals=[] when no separate incident-state update is needed. Never use an unknown timestamp or a partial delta/gate as a placeholder.",
            },
            "reported_measurements_by_room": groups,
            "available_procedure_citations": procedure_choices,
            "procedure_citation_selection": "Copy evaluation_id and step_id exactly from one listed pair. Keep the complete identifiers, including the final character. Do not reconstruct an identifier from a digest or shorten it. These are source selections, not permission to expand the cited procedure.",
            "numeric_comparison": "Differences use the written decimal values. representation_error_bound covers binary-number representation only, not measurement noise or an operational threshold. Never reject a correctly sourced arithmetic comparison solely for a difference within that bound.",
            "reference_scope": "reported_value is the value from the named sensor report. reference_value belongs to a separate independent operating-reference evidence record at the same channel, unit and simulation time. Operating references can vary with time: use reference_value from that same sample, never a rating, default, first sample or value at another time. A difference between these values is a comparison between runs, not two representations of the same report. For a claimed record conflict, identify the same evidence ID and the two actual differing representations. No fault label or conclusion is supplied.",
        }, sort_keys=True, allow_nan=False))
        message = Message(role="user", content=json.dumps(current, sort_keys=True, allow_nan=False))
        position = next((index for index, item in enumerate(scoped) if item.role != "system"), len(scoped))
        messages = (*scoped[:position], comparison, *scoped[position:], message)
        if request.context.role == ROLE_VERIFICATION:
            messages = compact_verification_messages(messages)
        return InferenceRequest.model_validate(request.model_copy(update={"messages": messages}))

    return prepare




def compact_verification_messages(messages: tuple[Message, ...]) -> tuple[Message, ...]:
    """Share exact duplicate sources and sample bindings without dropping unique evidence.

    Exact claim material, uncited context (including counterevidence), source selectors,
    and model uncertainty remain intact. A different source or binding is retained.
    """
    documents: list[object] = []
    for message in messages:
        try:
            documents.append(json.loads(message.content))
        except ValueError:
            documents.append(None)
    shared: dict[str, list[object]] = {"evidence": [], "contexts": [], "sops": []}
    for document in documents:
        if not isinstance(document, dict):
            continue
        material = document.get("verification_material")
        if not isinstance(material, dict) or not isinstance(material.get("claims"), str):
            continue
        try:
            claims = json.loads(material["claims"])
        except ValueError:
            continue
        if isinstance(claims, list):
            for claim in claims:
                if isinstance(claim, dict):
                    for kind, records in shared.items():
                        values = claim.get(kind)
                        if isinstance(values, list):
                            records.extend(values)
    bindings: list[dict[str, object]] = []
    for document in documents:
        if not isinstance(document, dict):
            continue
        groups = document.get("reported_measurements_by_room")
        if not isinstance(groups, list):
            continue
        for group in groups:
            if not isinstance(group, dict) or not isinstance(group.get("samples"), list):
                continue
            for sample in group["samples"]:
                if not isinstance(sample, dict):
                    continue
                bindings.append({**{key: group.get(key) for key in
                    ("entity_id", "point", "quantity", "room_id", "unit")},
                    **{key: sample.get(key) for key in
                    ("collected_at", "display_time", "evidence_id", "simulated_observed_at", "simulation_second")},
                    "value": sample.get("reported_value")})
    result: list[Message] = []
    for message, document in zip(messages, documents, strict=True):
        if not isinstance(document, dict):
            result.append(message)
            continue
        for section, field, kind, identity in (
            ("role_input", "stored_evidence_records", "evidence", "evidence_id"),
            ("source_material", "contexts", "contexts", "context_id"),
            ("source_material", "sops", "sops", "sop_id"),
        ):
            owner = document.get(section)
            if not isinstance(owner, dict) or not isinstance(owner.get(field), list):
                continue
            records = owner[field]
            repeated = [record for record in records if isinstance(record, dict)
                        and isinstance(record.get(identity), str) and record in shared[kind]]
            if repeated:
                owner[field] = [record for record in records if record not in repeated]
                owner[field + "_in_verification_material"] = [record[identity] for record in repeated]
        material = document.get("verification_material")
        if isinstance(material, dict) and isinstance(material.get("claims"), str):
            try:
                claims = json.loads(material["claims"])
            except ValueError:
                claims = None
            if isinstance(claims, list):
                # Provider presentation only: avoid JSON encoded a second time as a string.
                # The persisted acceptance material and its hash remain byte-exact.
                material["claims"] = claims
        times = document.get("report_measurement_times")
        if ("verification_reply" in document and isinstance(times, list) and times
            and all(isinstance(row, dict) and row in bindings for row in times)):
            del document["report_measurement_times"]
        result.append(message.model_copy(update={"content": json.dumps(
            document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        )}))
    return tuple(result)


def reply_channels(
    paths: tuple[ReadingPath, ...], samples: list[dict[str, object]],
) -> list[dict[str, object]]:
    """List saved measurements by room so that steady channels are not overlooked."""
    channels: dict[tuple[str, str, str], set[int]] = {
        (path.room_id, path.entity_id, path.point): set() for path in paths
    }
    for sample in samples:
        second = sample["simulation_second"]
        if isinstance(second, int):
            key = str(sample["room_id"]), str(sample["entity_id"]), str(sample["point"])
            channels[key].add(second)
    return [
        {"room_id": room, "entity_id": entity, "point": point, "report_times": sorted(times)}
        for (room, entity, point), times in sorted(channels.items())
    ]


def procedure_citation_choices(messages: tuple[Message, ...]) -> list[dict[str, str]]:
    """Put the exact permitted procedure selectors before the longer source records."""
    choices: set[tuple[str, str]] = set()
    for message in messages:
        if message.role != "user":
            continue
        try:
            value = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict) or not isinstance(value.get("payload_scope"), dict):
            continue
        for step in value["payload_scope"].get("sop_steps", []):
            choices.add((step["evaluation"]["evaluation_id"], step["step_ref"]["step_id"]))
    return [{"evaluation_id": evaluation, "step_id": step} for evaluation, step in sorted(choices)]


def role_response_basis(messages: tuple[Message, ...], context: RunContext) -> dict[str, JsonValue] | None:
    """Expose the assigned role's checked basis, distinct from the output context."""
    found = None
    for message in messages:
        if message.role != "user":
            continue
        try:
            document = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        role_input = document.get("role_input") if isinstance(document, dict) else None
        if not isinstance(role_input, dict) or "basis" not in role_input:
            continue
        basis = StateBinding.model_validate(role_input["basis"])
        if (basis.run_id, basis.incident_id, basis.state_version) != (
            context.run_id, context.incident_id, context.state_version,
        ) or (found is not None and found != basis):
            raise ValueError("The role response basis differs from its current request.")
        found = basis
    return found.model_dump(mode="json") if found is not None else None


def _operator_time(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%d %b %Y %H:%M:%S Hanoi time")


def report_measurement_times(
    messages: tuple[Message, ...], readings: tuple[TimedReading, ...], paths: tuple[ReadingPath, ...],
) -> list[dict[str, object]]:
    """Bind report IDs to the exact saved frame, never by value or list order."""
    locations = {(path.point, path.entity_id): path.room_id for path in paths}
    index = {
        (item.reading.entity_id, item.reading.kind, item.reading.unit,
         datetime.fromisoformat(item.received_at)): item
        for item in readings
    }
    records: dict[str, dict[str, object]] = {}
    def visit(value: object) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if value.get("schema_id") == "evidence_with_source" and isinstance(value.get("payload"), dict):
                payload = value["payload"]
                if payload.get("measurement_role") == "independent_operating_reference":
                    return
                refs, observed, evidence_id = value.get("entity_refs"), value.get("observed_at"), value.get("evidence_id")
                if isinstance(refs, list) and len(refs) == 1 and isinstance(observed, str) and isinstance(evidence_id, str):
                    item = index.get((refs[0], payload.get("signal"), payload.get("unit"), datetime.fromisoformat(observed)))
                    if item is not None and payload.get("value") == item.reading.value:
                        records[evidence_id] = {
                            "evidence_id": evidence_id, "entity_id": item.reading.entity_id,
                            "point": item.reading.point, "room_id": locations[(item.reading.point, item.reading.entity_id)],
                            "simulation_second": item.simulation_second, "value": item.reading.value,
                            "unit": item.reading.unit, "quantity": item.reading.kind,
                            "collected_at": item.received_at,
                            "simulated_observed_at": item.simulated_observed_at,
                            "display_time": {
                                "collected": _operator_time(item.received_at),
                            },
                        }
                return
            for item in value.values():
                visit(item)
    for message in messages:
        if message.role == "user":
            try:
                visit(json.loads(message.content))
            except json.JSONDecodeError:
                continue
    return sorted(records.values(), key=lambda row: (row["simulation_second"], row["evidence_id"]))



def comparison_arithmetic(measured: float, reference: float) -> dict[str, float]:
    """Compare the written numeric values; bound representation error, not sensor uncertainty."""
    if any(isinstance(value, bool) or not math.isfinite(value) for value in (measured, reference)):
        raise ValueError("A comparison needs finite numeric values.")
    difference = float(Decimal(str(measured)) - Decimal(str(reference)))
    bound = math.ulp(measured) + math.ulp(reference) + math.ulp(difference)
    return {"reported_minus_reference": difference, "representation_error_bound": bound}


def report_comparison_groups(
    messages: tuple[Message, ...], times: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Pair supplied values by physical point, unit and time without drawing conclusions."""
    # Registered evidence payloads have different fields for each physical source.
    references: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message.role != "user":
            continue
        try:
            document = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if not isinstance(document, dict) or not isinstance(document.get("role_input"), dict):
            continue
        for record in document["role_input"].get("stored_evidence_records", []):
            payload = record.get("payload", {})
            if payload.get("measurement_role") == "independent_operating_reference":
                references[record["evidence_id"]] = record
    groups: dict[tuple[str, str], dict[str, object]] = {}
    for row in times:
        room, entity, point = str(row["room_id"]), str(row["entity_id"]), row["point"]
        key = room, entity
        group = groups.setdefault(key, {
            "room_id": room, "entity_id": entity, "point": point,
            "quantity": row["quantity"], "unit": row["unit"], "samples": [],
        })
        measured_value = row["value"]
        if isinstance(measured_value, bool) or not isinstance(measured_value, (int, float)):
            raise TypeError("A physical comparison needs a numeric measured value.")
        paired = [
            {"evidence_id": evidence_id, "reference_value": value["value"],
             **comparison_arithmetic(measured_value, value["value"])}
            for evidence_id, record in references.items()
            if record.get("entity_refs") == [entity]
            and record["payload"].get("point") == point
            and record["payload"].get("unit") == row["unit"]
            and record["payload"].get("signal") == row["quantity"]
            for value in record["payload"]["readings"]
            if value["simulation_second"] == row["simulation_second"]
        ]
        samples = group["samples"]
        assert isinstance(samples, list)
        samples.append({"simulation_second": row["simulation_second"],
                        "evidence_id": row["evidence_id"], "reported_value": row["value"],
                        "operating_references": paired,
                        **{key: row[key] for key in ("collected_at", "simulated_observed_at", "display_time") if key in row}})
    return [groups[key] for key in sorted(groups)]


def building_tools_exhausted(request: InferenceRequest) -> bool:
    if not request.allowed_tools:
        return False
    values = json.loads(request.messages[-1].content)["source_tool_budget"]
    return bool(values["remaining_attempts"] == 0 or values["remaining_rounds"] == 0)


def _procedure_evidence_ids(document: object) -> set[tuple[str, str]]:
    if not isinstance(document, dict) or not isinstance(document.get("source_material"), dict):
        return set()
    evaluations = document["source_material"].get("evaluations")
    if not isinstance(evaluations, list):
        return set()
    identities: set[tuple[str, str]] = set()
    for evaluation in evaluations:
        if not isinstance(evaluation, dict) or evaluation.get("schema_id") != "sop_evaluation":
            continue
        inputs = evaluation.get("input")
        if not isinstance(inputs, dict):
            continue
        references = inputs.get("evidence_sources")
        if not isinstance(references, list):
            continue
        for reference in references:
            if isinstance(reference, dict):
                run_id, evidence_id = reference.get("run_id"), reference.get("evidence_id")
                if isinstance(run_id, str) and isinstance(evidence_id, str):
                    identities.add((run_id, evidence_id))
    return identities


def _scope_messages(
    messages: tuple[Message, ...], entities: frozenset[str], building: ReportBuildingContext,
    *, selected_report_id: str | None = None,
) -> tuple[Message, ...]:
    """Filter measured reports and keep references used by the supplied procedure checks."""
    read_at = datetime.fromisoformat(building.read_at)

    def visit(value: object, procedure_ids: set[tuple[str, str]]) -> object:
        if isinstance(value, list):
            return [
                visit(item, procedure_ids) for item in value
                if not (isinstance(item, dict) and "payload" in item
                        and item.get("schema_id") in ("evidence_record", "evidence_with_source"))
                or visible_building_record(item, entities, building, selected_report_id=selected_report_id)
            ]
        if not isinstance(value, dict):
            return value
        result = {key: visit(item, procedure_ids) for key, item in value.items()}
        if "stored_evidence_records" in result:
            records = result["stored_evidence_records"]
            original_records = value["stored_evidence_records"]
            if not isinstance(records, list) or not isinstance(original_records, list):
                raise ValueError("Stored reports must be a list.")
            visible_records = [
                record for record in records
                if isinstance(record, dict) and visible_building_record(
                    record, entities, building, selected_report_id=selected_report_id,
                )
            ]
            result["stored_evidence_records"] = visible_records
            state = result.get("state")
            if isinstance(state, dict) and isinstance(state.get("evidence_refs"), list):
                visible_ids = {record["evidence_id"] for record in visible_records}
                # Keep the procedure's input references without exposing their report values.
                available_ids = {
                    record["evidence_id"]
                    for record in original_records
                    if isinstance(record, dict) and isinstance(record.get("evidence_id"), str)
                    and isinstance(received_at := record.get("received_at"), str)
                    and datetime.fromisoformat(received_at) <= read_at
                }
                state["evidence_refs"] = [
                    ref for ref in state["evidence_refs"]
                    if isinstance(ref, dict) and isinstance(evidence_id := ref.get("evidence_id"), str)
                    and (evidence_id in visible_ids or (
                        evidence_id in available_ids and isinstance(run_id := ref.get("run_id"), str)
                        and (run_id, evidence_id) in procedure_ids
                    ))
                ]
        return result
    def scope_message(message: Message) -> Message:
        if message.role != "user":
            return message
        try:
            document = json.loads(message.content)
        except json.JSONDecodeError:
            # Plain operator text is separate from the runner's structured source records.
            return message
        return Message(
            role=message.role,
            content=json.dumps(visit(document, _procedure_evidence_ids(document)), sort_keys=True, allow_nan=False),
        )
    return tuple(scope_message(message) for message in messages)


def visible_building_record(
    record: dict[str, object], entities: frozenset[str], building: ReportBuildingContext,
    *, selected_report_id: str | None = None,
) -> bool:
    refs, payload, received = record.get("entity_refs"), record.get("payload"), record.get("received_at")
    if not isinstance(refs, list) or not refs or not isinstance(received, str):
        return False
    if datetime.fromisoformat(received) > datetime.fromisoformat(building.read_at):
        return False
    if not isinstance(payload, dict):
        return False
    if building.observation_basis == "published_controller" and (
        payload.get("measurement_role") == "independent_operating_reference"
        or any(key in payload for key in ("origin_room_id", "seed", "truth", "schedule", "future_commands"))
    ):
        return False
    if set(refs) <= entities and payload.get("signal") in (ReadingKind.TEMPERATURE, ReadingKind.AIRFLOW):
        return True
    steps = record.get("processing_steps")
    operations = {step.get("operation") for step in steps if isinstance(step,dict)} if isinstance(steps,list) else set()
    if (set(refs) <= entities and payload.get("measurement_role") == "physical_model_expectation"
        and "read_published_controller_and_model_expectation" in operations
        and payload.get("published_at") in {value.received_at for value in building.latest}):
        return True
    if (record.get("evidence_id") == selected_report_id and set(refs) <= entities
        and "read_fire_illustration" in operations and payload.get("illustration") is True
        and payload.get("building_hash") == building.run.source.building_hash
        and not any(key in payload for key in ("origin_room_id","seed","truth","schedule","future_commands"))
        and any(v.room_id in refs and v.source_id == record.get("source_id")
                and v.observed_at == record.get("observed_at") for v in building.indicators)):
        return True

    # Keep the selected operator's question separate from physical sensor reports.
    if selected_report_id is None or record.get("evidence_id") != selected_report_id:
        return False
    rooms = {path.room_id for path in building.paths}
    steps = record.get("processing_steps")
    return (
        record.get("source_id") == "operator_report" and record.get("modality") == "field_report"
        and set(refs) <= rooms and isinstance(payload.get("text"), str)
        and isinstance(steps, list)
        and any(isinstance(step, dict) and step.get("operation") == READ_OPERATOR_REPORT for step in steps)
    )
