"""Small operational events kept separately from the incident trace."""

import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
from json import dumps
from typing import Annotated, Final, Literal, NamedTuple, Protocol, TypedDict, Unpack
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from incident_platform.agents.route_choices import (
    ROUTE_ASSESS,
    ROUTE_CHECK_EVIDENCE,
    ROUTE_CONSIDER_FINISH,
    ROUTE_HANDOFF,
    ROUTE_PLAN,
    ROUTE_READ_SOURCES,
    ROUTE_VERIFY,
)
from incident_platform.common.validation import build_rule_pipeline

LOG_EVENT_RUN_STARTED: Final = "run_started"
LOG_EVENT_RUN_FINISHED: Final = "run_finished"
LOG_EVENT_RUN_FAILED: Final = "run_failed"
LOG_EVENT_ROUTE_CHOSEN: Final = "route_chosen"
LOG_EVENT_REPLY_REJECTED: Final = "reply_rejected"
LOG_EVENT_MODEL_DONE: Final = "model_done"
LOG_EVENT_MODEL_TIMEOUT: Final = "model_timeout"
LOG_EVENT_MODEL_FAILED: Final = "model_failed"
LOG_EVENT_MODEL_REJECTED: Final = "model_rejected"
LOG_EVENT_TOOL_DONE: Final = "tool_done"
LOG_EVENT_TOOL_FAILED: Final = "tool_failed"
LOG_EVENT_SOURCE_MISSING: Final = "source_missing"
LOG_EVENT_CHECK_TIMEOUT: Final = "check_timeout"
LOG_EVENT_FALLBACK_USED: Final = "fallback_used"
LOG_EVENT_ARCHIVE_SAVED: Final = "archive_saved"
LOG_EVENT_ARCHIVE_FAILED: Final = "archive_failed"
LOG_EVENT_STORAGE_FAILED: Final = "storage_failed"
LOG_EVENT_REQUEST_DONE: Final = "request_done"
LOG_EVENT_REQUEST_FAILED: Final = "request_failed"
LOG_EVENT_OUTPUT_REJECTED: Final = "output_rejected"
LOG_EVENT_GUIDANCE_READY: Final = "guidance_ready"
LOG_EVENT_GUIDANCE_SKIPPED: Final = "guidance_skipped"
LOG_EVENT_GUIDANCE_FAILED: Final = "guidance_failed"
LOG_EVENT_GUIDANCE_FULL: Final = "guidance_full"
LOG_EVENT_BUILDING_STARTING: Final = "building_starting"
LOG_EVENT_BUILDING_RUNNING: Final = "building_running"
LOG_EVENT_BUILDING_STOPPING: Final = "building_stopping"
LOG_EVENT_BUILDING_STOPPED: Final = "building_stopped"
LOG_EVENT_BUILDING_COMPLETED: Final = "building_completed"
LOG_EVENT_BUILDING_FAILED: Final = "building_failed"
LOG_EVENT_BUILDING_REPORT_SAVED: Final = "building_report_saved"
LOG_EVENT_BUILDING_READINGS_SAVED: Final = "building_readings_saved"
LOG_EVENT_BUILDING_WAITING_FOR_STORAGE: Final = "building_waiting_for_storage"
LOG_EVENT_BUILDING_WAITING_FOR_REPORT: Final = "building_waiting_for_report"
LOG_EVENT_BUILDING_COLLECTION_RESUMED: Final = "building_collection_resumed"
LOG_EVENT_BUILDING_REPORT_FAILED: Final = "building_report_failed"
LOG_EVENT_BUILDING_CONNECTION_LOST: Final = "building_connection_lost"
LOG_EVENT_BUILDING_SIMULATION_FAILED: Final = "building_simulation_failed"
LOG_EVENT_BUILDING_ANALYSIS_STARTED: Final = "building_analysis_started"
LOG_EVENT_BUILDING_ANALYSIS_FINISHED: Final = "building_analysis_finished"
LOG_EVENT_BUILDING_ANALYSIS_STOPPED: Final = "building_analysis_stopped"
LOG_EVENT_BUILDING_ANALYSIS_FAILED: Final = "building_analysis_failed"


EventName = Literal[
    "run_started", "run_finished", "run_failed", "route_chosen", "reply_rejected",
    "model_done", "model_timeout", "model_failed", "model_rejected", "tool_done", "tool_failed", "source_missing",
    "check_timeout", "fallback_used", "archive_saved", "archive_failed", "storage_failed",
    "request_done", "request_failed", "output_rejected",
    "guidance_ready", "guidance_skipped", "guidance_failed", "guidance_full",
    "building_starting", "building_running", "building_stopping", "building_stopped",
    "building_completed", "building_failed", "building_report_saved", "building_readings_saved",
    "building_waiting_for_storage", "building_waiting_for_report", "building_collection_resumed",
    "building_report_failed", "building_connection_lost", "building_simulation_failed",
    "building_analysis_started", "building_analysis_finished", "building_analysis_stopped",
    "building_analysis_failed",
]
LOG_PROBLEM_BAD_EVENT: Final = "bad_event"
LOG_PROBLEM_BAD_SETTINGS: Final = "bad_settings"
LOG_PROBLEM_QUEUE_FULL: Final = "queue_full"
LOG_PROBLEM_WRITER_UNAVAILABLE: Final = "writer_unavailable"
LOG_PROBLEM_WRITE_FAILED: Final = "write_failed"
LOG_PROBLEM_STOP_INCOMPLETE: Final = "stop_incomplete"
LOG_PROBLEM_BACKUP_READ_FAILED: Final = "backup_read_failed"
LOG_PROBLEM_BACKUP_WRITE_FAILED: Final = "backup_write_failed"
LOG_PROBLEM_BACKUP_FULL: Final = "backup_full"
LOG_PROBLEM_ROUTE_OBSERVER_FAILED: Final = "route_observer_failed"
LOG_PROBLEM_TRANSPORT_OBSERVER_FAILED: Final = "transport_observer_failed"


LogProblem = Literal[
    "bad_event", "bad_settings", "queue_full", "writer_unavailable", "write_failed", "stop_incomplete",
    "backup_read_failed", "backup_write_failed", "backup_full", "route_observer_failed",
    "transport_observer_failed",
]
LOG_CODE_REPLY_INVALID: Final = "reply_invalid"
LOG_CODE_TIMEOUT: Final = "timeout"
LOG_CODE_PROVIDER_FAILED: Final = "provider_failed"
LOG_CODE_RUN_FAILED: Final = "run_failed"
LOG_CODE_RUN_CANCELLED: Final = "run_cancelled"
LOG_CODE_SOURCE_MISSING: Final = "source_missing"
LOG_CODE_TOOL_FAILED: Final = "tool_failed"
LOG_CODE_CHECK_FAILED: Final = "check_failed"
LOG_CODE_ARCHIVE_FAILED: Final = "archive_failed"
LOG_CODE_STORAGE_FAILED: Final = "storage_failed"
LOG_CODE_REQUEST_FAILED: Final = "request_failed"
LOG_CODE_REQUIRED_SOURCE_MISSING: Final = "required_source_missing"
LOG_CODE_REVIEW_REQUIRED: Final = "review_required"


Code = Literal[
    "reply_invalid", "timeout", "provider_failed", "run_failed", "run_cancelled", "source_missing",
    "tool_failed", "check_failed", "archive_failed", "storage_failed", "request_failed",
    "required_source_missing", "review_required",
]
LOG_COMPLETED: Final = "completed"
LOG_FAILED: Final = "failed"
LOG_CANCELLED: Final = "cancelled"
LOG_UNRESOLVED: Final = "unresolved"


LOG_ACCEPTED: Final = "accepted"
LOG_HANDOFF: Final = "handoff"


Result = Literal[
    "accepted", "handoff", "information_required", "completed", "failed", "unresolved",
    "cancelled", "planned", "policy", "retry",
]
SourceKind = Literal["digital_twin", "sop", "evidence"]
RouteName = Literal["health", "evidence_submission", "other"]
# These are the known routing reasons. Never copy a free-text policy reason.
Reason = Literal[
    "human_authority", "sources_exhausted", "retrieval_limit", "replan_limit", "agent_call_limit",
    "step_limit", "unknown", "new_evidence", "unchecked_conflict", "retrieval_needed",
    "plan_needed", "replan_needed", "verification_needed", "completion_candidate", "blocked",
]
RouteChoice = Literal[
    "a1", "a2", "a3", "a4", "a5", "a6", "a7",
]
# Report the action in words; the original trace and saved role history keep the issued wire IDs.
_ROUTE_NAMES: dict[RouteChoice, str] = {
    ROUTE_ASSESS: "add_evidence",
    ROUTE_CHECK_EVIDENCE: "check_conflict",
    ROUTE_READ_SOURCES: "find_sources",
    ROUTE_PLAN: "plan",
    ROUTE_VERIFY: "check_plan",
    ROUTE_CONSIDER_FINISH: "consider_completion",
    ROUTE_HANDOFF: "send_to_operator",
}
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")]
Count = Annotated[int, Field(ge=0, le=2**63 - 1)]
HttpStatus = Annotated[int, Field(ge=100, le=599)]


class EventPlace(NamedTuple):
    level: int
    module: str
    stage: str
    component: str
    operation: str


_MODEL_STAGE: Final = "model"
_REQUEST_STAGE: Final = "request"
_ROUTING_STAGE: Final = "routing"


_RUN_PROGRESS_PLACE: Final = EventPlace(
    logging.INFO, "experiments.runs.run_case", "run", "runner", "run_case",
)
_MODEL_WARNING_PLACE: Final = EventPlace(
    logging.WARNING, "inference.port", _MODEL_STAGE, "inference", "call_model",
)
_GUIDANCE_WARNING_PLACE: Final = EventPlace(
    logging.WARNING, "guidance.service", "guidance", "guidance", "find_guidance",
)
# Saved logs and operator filters use these labels.
_SAVE_RUN_PLACE: Final = EventPlace(
    logging.DEBUG, "experiments.runs.batches", "archive", "archive", "save_run",
)
_BUILDING_RUN_PLACE: Final = EventPlace(
    logging.INFO, "buildings.simulation.demo_run", "simulation", "building", "run_building",
)
_BUILDING_COLLECT_PLACE: Final = EventPlace(
    logging.DEBUG, "buildings.simulation.collect_readings", "simulation", "building", "collect_readings",
)
_BUILDING_ANALYSIS_PLACE: Final = EventPlace(
    logging.INFO, "buildings.analysis.building_analysis", "analysis", "building", "analyze_incident",
)


EVENTS: dict[EventName, EventPlace] = {
    LOG_EVENT_RUN_STARTED: _RUN_PROGRESS_PLACE,
    LOG_EVENT_RUN_FINISHED: _RUN_PROGRESS_PLACE,
    LOG_EVENT_RUN_FAILED: EventPlace(logging.ERROR, "experiments.runs.run_case", "run", "runner", "run_case"),
    LOG_EVENT_ROUTE_CHOSEN: EventPlace(
        logging.INFO, "persistence.source_role_history_store", _ROUTING_STAGE, "router", "choose_step",
    ),
    LOG_EVENT_REPLY_REJECTED: EventPlace(logging.WARNING, "experiments.runs.run_case", "verification", "runner", "read_reply"),
    LOG_EVENT_OUTPUT_REJECTED: EventPlace(logging.WARNING, "output.source_output_checks", "validation", "validator", "check_output"),
    LOG_EVENT_MODEL_DONE: EventPlace(
        logging.DEBUG, "inference.port", _MODEL_STAGE, "inference", "call_model",
    ),
    LOG_EVENT_MODEL_TIMEOUT: _MODEL_WARNING_PLACE,
    LOG_EVENT_MODEL_FAILED: _MODEL_WARNING_PLACE,
    LOG_EVENT_MODEL_REJECTED: _MODEL_WARNING_PLACE,
    LOG_EVENT_TOOL_DONE: EventPlace(logging.DEBUG, "tools.executor", "tool", "tools", "run_tool"),
    LOG_EVENT_TOOL_FAILED: EventPlace(logging.WARNING, "tools.executor", "tool", "tools", "run_tool"),
    LOG_EVENT_SOURCE_MISSING: EventPlace(logging.WARNING, "experiments.runs.run_case", "verification", "runner", "check_sources"),
    LOG_EVENT_CHECK_TIMEOUT: EventPlace(logging.WARNING, "output.verifier_timing", "verification", "verifier", "check_claims"),
    LOG_EVENT_FALLBACK_USED: EventPlace(logging.WARNING, "experiments.runs.run_case", "finishing", "runner", "finish_case"),
    LOG_EVENT_ARCHIVE_SAVED: _SAVE_RUN_PLACE,
    LOG_EVENT_ARCHIVE_FAILED: _SAVE_RUN_PLACE._replace(level=logging.ERROR),
    LOG_EVENT_STORAGE_FAILED: EventPlace(logging.ERROR, "persistence.transaction", "storage", "storage", "save_data"),
    LOG_EVENT_REQUEST_DONE: EventPlace(
        logging.INFO, "main", _REQUEST_STAGE, "api", "handle_request",
    ),
    LOG_EVENT_REQUEST_FAILED: EventPlace(
        logging.ERROR, "main", _REQUEST_STAGE, "api", "handle_request",
    ),
    LOG_EVENT_GUIDANCE_READY: EventPlace(logging.INFO, "guidance.service", "guidance", "guidance", "find_guidance"),
    LOG_EVENT_GUIDANCE_SKIPPED: EventPlace(logging.DEBUG, "guidance.service", "guidance", "guidance", "find_guidance"),
    LOG_EVENT_GUIDANCE_FAILED: _GUIDANCE_WARNING_PLACE,
    LOG_EVENT_GUIDANCE_FULL: _GUIDANCE_WARNING_PLACE,
    LOG_EVENT_BUILDING_STARTING: _BUILDING_RUN_PLACE,
    LOG_EVENT_BUILDING_RUNNING: _BUILDING_RUN_PLACE,
    LOG_EVENT_BUILDING_STOPPING: _BUILDING_RUN_PLACE,
    LOG_EVENT_BUILDING_STOPPED: _BUILDING_RUN_PLACE,
    LOG_EVENT_BUILDING_COMPLETED: _BUILDING_RUN_PLACE,
    LOG_EVENT_BUILDING_FAILED: _BUILDING_RUN_PLACE._replace(level=logging.ERROR),
    LOG_EVENT_BUILDING_REPORT_SAVED: _BUILDING_RUN_PLACE._replace(operation="save_report"),
    LOG_EVENT_BUILDING_READINGS_SAVED: _BUILDING_COLLECT_PLACE,
    LOG_EVENT_BUILDING_WAITING_FOR_STORAGE: _BUILDING_COLLECT_PLACE._replace(level=logging.WARNING),
    LOG_EVENT_BUILDING_WAITING_FOR_REPORT: _BUILDING_COLLECT_PLACE._replace(level=logging.WARNING),
    LOG_EVENT_BUILDING_COLLECTION_RESUMED: _BUILDING_COLLECT_PLACE._replace(level=logging.INFO),
    LOG_EVENT_BUILDING_REPORT_FAILED: _BUILDING_COLLECT_PLACE._replace(level=logging.ERROR),
    LOG_EVENT_BUILDING_CONNECTION_LOST: _BUILDING_COLLECT_PLACE._replace(level=logging.WARNING),
    LOG_EVENT_BUILDING_SIMULATION_FAILED: _BUILDING_COLLECT_PLACE._replace(level=logging.ERROR),
    LOG_EVENT_BUILDING_ANALYSIS_STARTED: _BUILDING_ANALYSIS_PLACE,
    LOG_EVENT_BUILDING_ANALYSIS_FINISHED: _BUILDING_ANALYSIS_PLACE,
    LOG_EVENT_BUILDING_ANALYSIS_STOPPED: _BUILDING_ANALYSIS_PLACE._replace(level=logging.WARNING),
    LOG_EVENT_BUILDING_ANALYSIS_FAILED: _BUILDING_ANALYSIS_PLACE._replace(level=logging.ERROR),
}
# OpenTelemetry uses a different number scale from Python logging.
_SEVERITY_NUMBER = {logging.DEBUG: 5, logging.INFO: 9, logging.WARNING: 13, logging.ERROR: 17}
_ROUTE_IDS = {name: choice for choice, name in _ROUTE_NAMES.items()}
_LOG = logging.getLogger("incident_platform.log_writer")


class LogFields(TypedDict, total=False):
    duration_ms: int | None
    code: Code | None
    result: Result | None
    reason: Reason | None
    source_kind: SourceKind | None
    route_choice: RouteChoice | None
    route_name: RouteName | None
    state_version: int | None
    http_status: int | None
    provider_status: int | None
    headers_seen: bool | None
    call_count: int | None
    item_count: int | None
    span_id: str | None


class RunIds(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    run_id: Identifier
    incident_id: Identifier
    trace_id: Identifier


class RunEvent(BaseModel):
    """Fields allowed in the database and in its file backup."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    event_id: UUID = Field(default_factory=uuid4)
    logged_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    name: EventName
    run: RunIds | None = None
    duration_ms: Count | None = None
    code: Code | None = None
    result: Result | None = None
    reason: Reason | None = None
    source_kind: SourceKind | None = None
    route_choice: RouteChoice | None = None
    route_name: RouteName | None = None
    state_version: Count | None = None
    http_status: HttpStatus | None = None
    provider_status: HttpStatus | None = None
    headers_seen: bool | None = None
    call_count: Count | None = None
    item_count: Count | None = None
    span_id: Identifier | None = None

    @property
    def place(self) -> EventPlace:
        return EVENTS[self.name]

    @model_validator(mode="after")
    def check_fields(self) -> "RunEvent":
        issues = _check_log_event(self, self.place)
        if issues:
            raise ValueError(issues[0])
        return self

    def database_row(self, scope_id: str) -> dict[str, object]:
        row = self.model_dump(exclude={"name", "run", "code", "reason", "route_choice"})
        row.update({
            "scope_id": scope_id,
            "event_name": self.name,
            "level": self.place.level,
            "module_name": self.place.module,
            "stage": self.place.stage,
            "error_code": self.code,
            "reason_code": self.reason,
            "route_choice": _ROUTE_NAMES[self.route_choice] if self.route_choice is not None else None,
        })
        row.update(self.run.model_dump() if self.run is not None else {
            "run_id": None, "incident_id": None, "trace_id": None,
        })
        return row

    @classmethod
    def from_database_row(cls, row: Mapping[str, object]) -> "RunEvent":
        if row["route_choice"] is None:
            route_choice = None
        elif isinstance(choice := row["route_choice"], str) and choice in _ROUTE_IDS:
            route_choice = _ROUTE_IDS[choice]
        else:
            raise ValueError("stored log has an unknown route choice")
        run = {name: row[name] for name in ("run_id", "incident_id", "trace_id")}
        return cls.model_validate({
            **{name: row[name] for name in (
                "event_id", "logged_at", "duration_ms", "result", "source_kind", "route_name",
                "state_version", "http_status", "provider_status", "headers_seen", "call_count",
                "item_count", "span_id",
            )},
            "name": row["event_name"], "code": row["error_code"], "reason": row["reason_code"],
            "route_choice": route_choice,
            "run": run if any(value is not None for value in run.values()) else None,
        })

    def to_log_json(self, *, level: int | None = None) -> str:
        """Write the checked log fields as one JSON line for a log reader."""
        level = self.place.level if level is None else level
        fields = self.model_dump(mode="json", exclude={
            "name", "run", "code", "reason", "result", "route_choice", "span_id",
        }, exclude_none=True)
        fields.update({
            "service.name": "sims", "component": self.place.component,
            "operation": self.place.operation, "module": self.place.module,
            "severity_number": _SEVERITY_NUMBER[level],
            "severity_text": logging.getLevelName(level),
            "event_name": self.name, "stage": self.place.stage,
        })
        if self.result is not None:
            fields["outcome"] = self.result
        if self.code is not None:
            fields["error_code"] = self.code
        if self.reason is not None:
            fields["reason_code"] = self.reason
        if self.route_choice is not None:
            fields["route_choice"] = _ROUTE_NAMES[self.route_choice]
        if self.run is not None:
            # Activity IDs belong to SIMS research records.
            fields.update(run_id=self.run.run_id, incident_id=self.run.incident_id,
                          sims_trace_id=self.run.trace_id)
        if self.span_id is not None:
            fields["sims_span_id"] = self.span_id
        return dumps(fields, separators=(",", ":"))


def _check_log_time(event: RunEvent, _place: EventPlace) -> tuple[str, ...]:
    if event.logged_at.utcoffset() is None:
        return ("log time must include a time zone",)
    return ()


def _check_log_run_ids(event: RunEvent, _place: EventPlace) -> tuple[str, ...]:
    if event.span_id is not None and event.run is None:
        return (_WRONG_LOG_DETAIL,)
    return ()


def _check_provider_status(event: RunEvent, place: EventPlace) -> tuple[str, ...]:
    if (
        (event.provider_status is not None) != (event.headers_seen is True)
        or (event.headers_seen is not None and place.stage != _MODEL_STAGE)
    ):
        return (_WRONG_LOG_DETAIL,)
    return ()


def _check_request_details(event: RunEvent, place: EventPlace) -> tuple[str, ...]:
    if (
        (event.http_status is not None or event.route_name is not None)
        and place.stage != _REQUEST_STAGE
    ):
        return (_WRONG_LOG_DETAIL,)
    return ()


def _check_routing_details(event: RunEvent, place: EventPlace) -> tuple[str, ...]:
    if (
        (event.route_choice is not None or event.reason is not None)
        and place.stage != _ROUTING_STAGE
    ):
        return (_WRONG_LOG_DETAIL,)
    return ()


_WRONG_LOG_DETAIL = "log detail does not match its event"
_check_log_event = build_rule_pipeline(
    _check_log_time,
    _check_log_run_ids,
    _check_provider_status,
    _check_request_details,
    _check_routing_details,
    stop_on_error=True,
)


class RunLogReceiver(Protocol):
    @property
    def min_level(self) -> int: ...

    def put(self, event: RunEvent) -> None: ...


_receiver: ContextVar[RunLogReceiver | None] = ContextVar("run_log_receiver", default=None)
_run: ContextVar[RunIds | None] = ContextVar("run_log_ids", default=None)


@contextmanager
def use_run_logs(receiver: RunLogReceiver) -> Iterator[None]:
    token = _receiver.set(receiver)
    try:
        yield
    finally:
        _receiver.reset(token)


def run_logs_active() -> bool:
    return _receiver.get() is not None


@contextmanager
def log_run(*, run_id: str, incident_id: str, trace_id: str) -> Iterator[None]:
    if not run_logs_active():
        yield
        return
    try:
        run = RunIds(run_id=run_id, incident_id=incident_id, trace_id=trace_id)
    except ValidationError:
        report_log_problem(LOG_PROBLEM_BAD_EVENT)
        run = None
    token = _run.set(run)
    try:
        yield
    finally:
        _run.reset(token)


def write_run_log(name: EventName, **fields: Unpack[LogFields]) -> None:
    receiver = _receiver.get()
    if receiver is None:
        return
    try:
        if EVENTS[name].level >= receiver.min_level:
            run = _run.get()
            if run is None:
                fields.pop("span_id", None)
            receiver.put(RunEvent(name=name, run=run, **fields))
    except Exception:  # noqa: BLE001
        # Report the failed log write and let the run continue.
        report_log_problem(LOG_PROBLEM_BAD_EVENT)


def report_log_problem(
    code: LogProblem, *, held: int = 0, dropped: int = 0, level: int | None = None,
) -> None:
    # Keep this channel separate from the queue whose failure it reports.
    message = f"log_write_failed code={code} held={held} dropped={dropped} event_level={level}"
    try:
        _LOG.error(message)
    except Exception:  # noqa: BLE001
        # Write the safe note to standard error if the logging handler fails.
        with suppress(OSError):
            os.write(2, (message + "\n").encode())
