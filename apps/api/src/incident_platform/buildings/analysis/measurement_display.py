"""Resolve operator display rows from the request that produced an accepted answer."""

from collections.abc import Mapping
from datetime import datetime
from math import isfinite

from pydantic import ValidationError

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.buildings.analysis.request_context import (
    report_comparison_groups,
    report_measurement_times,
)
from incident_platform.buildings.reports.incident_context import TimedReading
from incident_platform.buildings.reports.reading_map import ReadingPath
from incident_platform.buildings.simulation.zone_tracer import TracerSample
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.inference.model import Message, RunContext
from incident_platform.output.operator_response import operator_time_labels
from incident_platform.sop.definition_model import SopDefinition


def cited_measurement_groups(messages: tuple[Message, ...], context: RunContext, answer: dict[str, object]) -> tuple[dict[str, object], ...]:
    """Keep only cited samples; never borrow clocks from a different execution or artifact."""
    if context.role != ROLE_PLANNING:
        return ()
    cited: set[str] = set()

    def visit(value: object) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if value.get("schema_id") == "evidence_with_source" and value.get("run_id") == context.run_id:
                evidence_id = value.get("evidence_id")
                if isinstance(evidence_id, str):
                    cited.add(evidence_id)
            for item in value.values():
                visit(item)

    visit(answer)
    if not cited:
        return ()
    try:
        contexts = []
        for message in messages:
            if message.role != "user":
                continue
            try:
                value = strict_json_loads(message.content)
            except ValueError:
                continue
            if isinstance(value, dict) and isinstance(value.get("saved_building_context"), dict):
                contexts.append(value["saved_building_context"])
        if len(contexts) != 1 or contexts[0].get("incident_id") != context.incident_id:
            return ()
        saved_context = contexts[0]
        raw_history, raw_latest, raw_paths = saved_context.get("history"), saved_context.get("latest"), saved_context.get("paths")
        if not isinstance(raw_history, list) or not isinstance(raw_latest, list) or not isinstance(raw_paths, list):
            return ()
        readings = tuple(TimedReading.model_validate(item) for item in [*raw_history, *raw_latest])
        paths = tuple(ReadingPath.model_validate(item) for item in raw_paths)
        times = report_measurement_times(messages, readings, paths)
        groups = report_comparison_groups(messages, [row for row in times if row["evidence_id"] in cited])
        for group in groups:
            samples = group["samples"]
            if not isinstance(samples, list):
                return ()
            for sample in samples:
                if not isinstance(sample, dict) or not isinstance(sample.get("operating_references"), list):
                    return ()
                sample["operating_references"] = [item for item in sample["operating_references"]
                    if isinstance(item, dict) and item.get("evidence_id") in cited]
                # Calendar/elapsed simulation values remain in the audit request, not operator rows.
                sample.pop("display_time", None)
                sample.pop("simulated_observed_at", None)
        attach_model_expectations(messages, groups, cited)
        groups.extend(cited_tracer_groups(messages, cited, saved_context.get("read_at")))
        return tuple(groups)
    except (ValueError, TypeError, KeyError):
        return ()


def cited_tracer_groups(messages: tuple[Message, ...], cited: set[str], cutoff: object) -> list[dict[str, object]]:
    """Only validated, cited CO samples available to this exact planning request."""
    if not isinstance(cutoff, str):
        return []
    records: dict[str, EvidenceWithSource] = {}
    conflicting: set[str] = set()
    for message in messages:
        if message.role != "user":
            continue
        try:
            document = strict_json_loads(message.content)
        except ValueError:
            continue
        role = document.get("role_input") if isinstance(document, dict) else None
        values = role.get("stored_evidence_records") if isinstance(role, dict) else None
        if not isinstance(values, list):
            continue
        for value in values:
            try:
                record = EvidenceWithSource.model_validate(value)
            except ValidationError:
                continue
            if record.evidence_id not in cited or record.payload.get("illustration") is not True:
                continue
            if record.evidence_id in records and records[record.evidence_id] != record:
                conflicting.add(record.evidence_id)
            records[record.evidence_id] = record
    groups: dict[str, dict[str, object]] = {}
    for identity, record in records.items():
        values = record.payload.get("co_samples")
        if identity in conflicting or not isinstance(values, (tuple, list)):
            continue
        if datetime.fromisoformat(record.received_at) > datetime.fromisoformat(cutoff):
            continue
        for value in values:
            try:
                sample = TracerSample.model_validate(value)
            except ValidationError:
                continue
            if sample.room_id not in record.entity_refs or datetime.fromisoformat(sample.observed_at) > datetime.fromisoformat(record.observed_at):
                continue
            group = groups.setdefault(sample.point_id, {"room_id": sample.room_id, "entity_id": sample.point_id,
                "point": sample.point_id, "quantity": sample.quantity, "unit": sample.unit,
                "basis": sample.basis, "samples": []})
            rows = group["samples"]
            assert isinstance(rows, list)
            rows.append({"evidence_id": identity, "simulation_second": None, "collected_at": sample.observed_at,
                         "reported_value": sample.value, "operating_references": []})
    return list(groups.values())


def attach_model_expectations(
    messages: tuple[Message, ...], groups: list[dict[str, object]], cited: set[str],
) -> None:
    """Join a cited forecast only to its exact typed, timestamped measured input."""
    records: dict[str, EvidenceWithSource] = {}
    conflicting: set[str] = set()
    for message in messages:
        if message.role != "user":
            continue
        try:
            document = strict_json_loads(message.content)
        except ValueError:
            continue
        role = document.get("role_input") if isinstance(document, dict) else None
        values = role.get("stored_evidence_records") if isinstance(role, dict) else None
        if not isinstance(values, list):
            continue
        for value in values:
            try:
                record = EvidenceWithSource.model_validate(value)
            except ValidationError:
                continue
            if record.evidence_id not in cited or record.payload.get("measurement_role") != "physical_model_expectation":
                continue
            if record.evidence_id in records and records[record.evidence_id] != record:
                conflicting.add(record.evidence_id)
            records[record.evidence_id] = record
    for group in groups:
        samples = group.get("samples")
        if not isinstance(samples, list):
            continue
        parameters = []
        for identity, record in records.items():
            parameter = record.payload.get("model_supply_temperature")
            if identity in conflicting or group.get("entity_id") not in record.entity_refs or not isinstance(parameter, Mapping):
                continue
            value = parameter.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or parameter.get("unit") != "K":
                continue
            parameters.append({"evidence_id": identity, "quantity": "temperature", "unit": "K", "value": value,
                               "basis": parameter.get("basis")})
        group["model_parameters"] = parameters
        for sample in samples:
            if not isinstance(sample, dict) or not isinstance(sample.get("collected_at"), str):
                continue
            matches: list[dict[str, object]] = []
            for identity, record in records.items():
                readings = record.payload.get("readings")
                if identity in conflicting or group.get("entity_id") not in record.entity_refs or not isinstance(readings, (list, tuple)):
                    continue
                candidates = []
                for row in readings:
                    if not isinstance(row, Mapping):
                        continue
                    collected_at = row.get("collected_at")
                    if not isinstance(collected_at, str):
                        continue
                    if any(row.get(key) != group.get(key) for key in ("point", "entity_id", "quantity", "unit")):
                        continue
                    expected = row.get("model_expected_value")
                    if isinstance(expected, bool) or not isinstance(expected, (int, float)) or not isfinite(expected):
                        continue
                    try:
                        same_time = datetime.fromisoformat(collected_at) == datetime.fromisoformat(sample["collected_at"])
                    except ValueError:
                        continue
                    if same_time and row.get("value") == sample.get("reported_value"):
                        candidates.append(expected)
                if len(candidates) == 1:
                    matches.append({"evidence_id": identity, "expected_value": candidates[0]})
            sample["model_expectations"] = matches


def operator_display_metadata(
    messages: tuple[Message, ...], context: RunContext,
) -> tuple[tuple[dict[str, str], ...], dict[str, str]]:
    """Read labels and observation clocks from this saved planning request only."""
    documents = []
    for message in messages:
        if message.role == "user":
            try:
                value = strict_json_loads(message.content)
            except ValueError:
                continue
            if isinstance(value, dict):
                documents.append(value)
    saved = [d["saved_building_context"] for d in documents if isinstance(d.get("saved_building_context"), dict)]
    if context.role != ROLE_PLANNING or len(saved) != 1 or saved[0].get("incident_id") != context.incident_id:
        return (), {}
    times = operator_time_labels(documents)
    clocks = tuple(row for row in times if row["field"] == "observed_at"
                   and row["clock"] in ("collected", "reported", "illustration_indicator_recorded"))
    choices: dict[str, set[str]] = {}
    for document in documents:
        source = document.get("source_material")
        definitions = source.get("sops") if isinstance(source, dict) else None
        if not isinstance(definitions, list):
            continue
        for value in definitions:
            try:
                procedure = SopDefinition.model_validate(value)
            except ValidationError:
                continue
            choices.setdefault(procedure.sop_id, set()).add(procedure.title)
            for index, step in enumerate(procedure.steps):
                choices.setdefault(step.step_id, set()).add(f"{procedure.title}, step {index + 1}")
    def indicator_labels(value: object) -> None:
        if isinstance(value, list):
            for item in value:
                indicator_labels(item)
        elif isinstance(value, dict):
            if value.get("schema_id") == "evidence_with_source":
                try:
                    record = EvidenceWithSource.model_validate(value)
                except ValidationError:
                    record = None
                if record is not None and record.payload.get("illustration") is True:
                    point = record.payload.get("detector_point")
                    if isinstance(point, Mapping) and point.get("id") == record.source_id:
                        choices.setdefault(record.source_id, set()).add("Smoke indicator")
                        choices.setdefault("smoke_reported", set()).add("smoke indication")
                    samples = record.payload.get("co_samples")
                    if isinstance(samples, (list, tuple)):
                        for item in samples:
                            try:
                                sample = TracerSample.model_validate(item)
                            except ValidationError:
                                continue
                            if sample.room_id in record.entity_refs:
                                choices.setdefault(sample.point_id, set()).add("CO observation point")
            for item in value.values():
                indicator_labels(item)
    indicator_labels(documents)
    return clocks, {key: next(iter(names)) for key, names in choices.items() if len(names) == 1}
