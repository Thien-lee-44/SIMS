"""Deterministic timeline replay into an evidence sink (SCEN-02B, part of #37).

The scheduler hands each event to an `EvidenceSink` port and never touches incident
state. Delivery order is the loaded stream's order; replay speed only scales the
waits between events. Timestamps come from the run origin plus the scenario offsets,
never from the wall clock, so every speed yields the same submissions
(docs/architecture/scenario-contract.md §10).
"""

import asyncio
import json
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol, get_args

from pydantic import BaseModel, StrictStr, ValidationError
from pydantic_core import PydanticSerializationError

from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import find_json_value_problem
from incident_platform.scenario.catalog import FAMILY_DIRECTORIES
from incident_platform.scenario.model import (
    EvidenceInjectionEvent,
    EvidenceInput,
    EvidenceVariant,
    FrozenContract,
    StableId,
    find_timeline_violations,
)
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.variants import instance_id

# isoformat() writes UTC as this offset; PLAN-04 §4.2 writes it as "Z".
_UTC_SUFFIX = "+00:00"

SubmissionStatus = Literal["accepted", "duplicate", "rejected"]
_SUBMISSION_STATUSES = frozenset(get_args(SubmissionStatus))
Sleep = Callable[[float], Awaitable[None]]


class ReplayPreflightError(ArtifactRejectedError):
    """Configuration or event stream rejected before any event is delivered."""

    def __init__(self, code: str, detail: dict[str, object]) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class EvidenceSubmission:
    """One event as handed to ingestion; the DATA-02 adapter maps it to its API.

    `received_at` is the scenario's declared reception time, so ingestion must take
    it from the scenario channel rather than stamp its own clock. The submission does
    not carry the evidence-condition label, the scenario instance ID (which embeds the
    condition) or the variant oracle. Downstream consumers may still infer a
    condition from the evidence itself (§4).
    """

    run_id: str  # lets ingestion trace each record to the run that delivered it
    scenario_id: str
    scenario_version: str
    event_id: str
    sequence: int
    observed_at: str
    received_at: str
    evidence_input: EvidenceInput


@dataclass(frozen=True)
class SubmissionResult:
    """What a sink returns per event; checked and copied by replay (§10).

    `detail` must be a JSON object of codes and structured fields only: no exception
    messages, credentials or internal paths, since it is exported with the run.
    """

    status: SubmissionStatus
    detail: dict[str, object]  # structured ingestion errors when rejected


class InvalidSubmissionResult(Exception):
    """A sink returned something other than a valid SubmissionResult."""


def _snapshot_result(result: object) -> SubmissionResult:
    """Check a sink's result and copy its detail.

    Type hints are not enforced at runtime, and the sink may keep and later change
    the dict it returned; the recorded outcome must not change with it.
    """
    if not isinstance(result, SubmissionResult):
        raise InvalidSubmissionResult(f"expected SubmissionResult, got {type(result).__name__}")
    # An unhashable status (a list or dict) would make the membership test raise.
    if not isinstance(result.status, str) or result.status not in _SUBMISSION_STATUSES:
        raise InvalidSubmissionResult("unsupported submission status")
    if not isinstance(result.detail, dict):
        raise InvalidSubmissionResult("detail must be a dict (a JSON object)")
    problem = find_json_value_problem(result.detail)
    if problem is not None:
        raise InvalidSubmissionResult(f"detail is not JSON: {problem}")
    try:
        copied = json.loads(json.dumps(result.detail))
    except (TypeError, ValueError) as exc:  # e.g. a nested read-only mapping
        raise InvalidSubmissionResult("detail is not JSON-serializable") from exc
    return SubmissionResult(result.status, copied)


class EvidenceSink(Protocol):
    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult: ...


@dataclass(frozen=True)
class ReplayConfig:
    run_origin: datetime  # timezone-aware; recorded with the run
    speed: float | Literal["unpaced"]  # 1.0 is real time, 10.0 ten times faster


@dataclass(frozen=True)
class EventOutcome:
    event_id: str
    sequence: int
    result: SubmissionResult


FailedOperation = Literal["pacing", "submission"]


@dataclass(frozen=True)
class ReplayFailure:
    """Where an unexpected failure stopped the run, before or while delivering an event.

    `pacing` means the wait before `event_id` failed, so that event was not delivered;
    `submission` means the sink raised for it. Only the exception type is kept:
    messages from drivers or HTTP clients can carry credentials, and results are
    exported (no secrets in exports). Expected failures belong in a `rejected` result
    with structured detail instead.
    """

    event_id: str
    sequence: int
    operation: FailedOperation
    error_type: str


ReplayStatus = Literal["completed", "failed", "cancelled"]


@dataclass(frozen=True)
class ReplayResult:
    context: ScenarioRunContext
    run_origin: str
    status: ReplayStatus
    outcomes: tuple[EventOutcome, ...]  # one per submitted event, in delivery order
    failure: ReplayFailure | None  # set exactly when status is "failed"


class ReplayControl:
    """Stop requests from outside a running replay (operator, UI, test).

    A stop takes effect between events, including during a wait, and never interrupts
    a submission in progress; the run then ends as "cancelled".
    """

    def __init__(self) -> None:
        self._stop = asyncio.Event()

    def request_stop(self) -> None:
        self._stop.set()

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    async def wait(self, seconds: float, sleep: Sleep) -> None:
        """Sleep for `seconds` unless a stop is requested first.

        A failing sleep raises here, so the caller records a pacing failure instead of
        delivering the next event. Both helper tasks are cancelled and awaited before
        returning, so neither outlives the wait nor leaves an unretrieved exception.
        """
        sleeper = asyncio.ensure_future(sleep(seconds))
        stopper = asyncio.ensure_future(self._stop.wait())
        try:
            done, _ = await asyncio.wait(
                {sleeper, stopper}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            sleeper.cancel()
            stopper.cancel()
            await asyncio.gather(sleeper, stopper, return_exceptions=True)
        if sleeper in done:
            sleeper.result()  # re-raises the sleep's exception, if any


def describe_speed(speed: object) -> str:
    """Printable form of a configured speed for errors and records.

    An int beyond the float range is described by size: repr() of an int with more
    than 4300 digits raises ValueError.
    """
    if isinstance(speed, int) and not isinstance(speed, bool):
        try:
            float(speed)
        except OverflowError:
            sign = "negative " if speed < 0 else ""
            return f"<{sign}int of {speed.bit_length()} bits>"
    return repr(speed)


def _speed(config: ReplayConfig) -> float | None:
    speed = config.speed
    if speed == "unpaced":
        return None
    invalid = ReplayPreflightError("INVALID_REPLAY_SPEED", {"speed": describe_speed(speed)})
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise invalid
    try:
        value = float(speed)  # an int such as 10**400 overflows here
    except OverflowError:
        raise invalid from None
    if not math.isfinite(value) or value <= 0:
        raise invalid
    return value


def utc_text(moment: datetime) -> str:
    """A UTC datetime in the PLAN-04 §4.2 form YYYY-MM-DDTHH:mm:ss.ffffffZ.

    isoformat() always pads the year to four digits; strftime("%Y") does not on every
    platform (glibc prints year 1 as "1").
    """
    text = moment.isoformat(timespec="microseconds")
    if not text.endswith(_UTC_SUFFIX):
        raise ValueError("utc_text needs a UTC datetime")
    return text[: -len(_UTC_SUFFIX)] + "Z"


def _origin(config: ReplayConfig) -> datetime:
    origin = config.run_origin
    if not isinstance(origin, datetime):  # dataclass fields are not type-checked
        raise ReplayPreflightError(
            "INVALID_RUN_ORIGIN", {"run_origin_type": type(origin).__name__}
        )
    if origin.tzinfo is None or origin.utcoffset() is None:
        raise ReplayPreflightError("NAIVE_RUN_ORIGIN", {"run_origin": origin.isoformat()})
    try:
        return origin.astimezone(UTC)
    except OverflowError as exc:
        # e.g. datetime.min at UTC+14: aware, but its UTC instant is outside datetime.
        raise ReplayPreflightError(
            "TIMESTAMP_OUT_OF_RANGE", {"run_origin": origin.isoformat()}
        ) from exc


def _at(origin: datetime, offset_ms: int, event_id: str) -> str:
    try:
        return utc_text(origin + timedelta(milliseconds=offset_ms))
    except OverflowError as exc:
        raise ReplayPreflightError(
            "TIMESTAMP_OUT_OF_RANGE",
            {"event_id": event_id, "offset_ms": offset_ms, "run_origin": origin.isoformat()},
        ) from exc


def _revalidated_events(
    events: tuple[object, ...],
) -> tuple[tuple[EvidenceInjectionEvent, ...], list[ContractViolation]]:
    """Validate every event's full schema, not only the timeline invariants.

    model_copy(update=...) and model_construct() skip validation, and model_validate()
    trusts an existing instance, so each event is validated again from a fresh dump.
    The dump uses Python mode: JSON mode would first turn bytes or a datetime into a
    string that could then pass. Attributes outside the schema, which model_copy()
    accepts and model_dump() omits, are reported separately.
    """
    validated: list[EvidenceInjectionEvent] = []
    violations: list[ContractViolation] = []
    for i, event in enumerate(events):
        if not isinstance(event, EvidenceInjectionEvent):
            violations.append(
                ContractViolation(
                    "NOT_AN_EVENT", ("events", i), f"{type(event).__name__} is not an event"
                )
            )
            continue
        try:
            unknown = _unknown_attributes(event, ("events", i), set())
            dumped = event.model_dump(mode="python", exclude_unset=True, warnings=False)
        except (PydanticSerializationError, RecursionError):
            # e.g. a payload that contains itself: reported without the raw message.
            violations.append(
                ContractViolation("NOT_AN_EVENT", ("events", i), "event cannot be serialized")
            )
            continue
        try:
            validated.append(EvidenceInjectionEvent.model_validate(dumped))
        except ValidationError as exc:
            violations.extend(violations_from_pydantic(exc, ("events", i)))
        violations.extend(unknown)
    return tuple(validated), violations


def _unknown_attributes(
    model: BaseModel, loc: tuple[str | int, ...], seen: set[int]
) -> list[ContractViolation]:
    """Attributes outside the schema of `model` or of the models it contains.

    Nested models are searched inside lists as well as tuples, since an unvalidated
    copy may hold a list where the schema declares a tuple; `seen` stops a model
    graph that contains itself.
    """
    if id(model) in seen:
        return []
    seen.add(id(model))
    found = [
        ContractViolation("extra_forbidden", (*loc, name), "attribute outside the schema")
        for name in vars(model)
        if name not in type(model).model_fields
    ]
    for name in type(model).model_fields:
        value = vars(model).get(name)
        nested: list[tuple[tuple[str | int, ...], object]]
        if isinstance(value, (list, tuple)):
            nested = [((*loc, name, index), item) for index, item in enumerate(value)]
        else:
            nested = [((*loc, name), value)]
        for at, item in nested:
            if isinstance(item, BaseModel):
                found.extend(_unknown_attributes(item, at, seen))
    return found


class _RunContextFields(FrozenContract):
    """Field rules of ScenarioRunContext, a plain dataclass that validates nothing."""

    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    source_path: StrictStr


def _check_context(context: object) -> None:
    """A hand-built context must look like one the loader (§9) would produce.

    Its identity is copied into every submission and the run record, so a malformed
    or inconsistent context (an instance ID naming another condition, a host path
    as source_path) is rejected before any delivery.
    """
    violations: list[ContractViolation] = []
    if not isinstance(context, ScenarioRunContext):
        violations.append(
            ContractViolation(
                "NOT_A_RUN_CONTEXT", ("context",), f"{type(context).__name__} is not a run context"
            )
        )
    else:
        try:
            fields = _RunContextFields.model_validate(context.to_dict())
        except ValidationError as exc:
            violations.extend(violations_from_pydantic(exc, ("context",)))
        else:
            expected_id = instance_id(fields.scenario_id, fields.evidence_variant)
            if fields.scenario_instance_id != expected_id:
                violations.append(
                    ContractViolation(
                        "CONTEXT_MISMATCH",
                        ("context", "scenario_instance_id"),
                        f"expected {expected_id!r} for this scenario and condition",
                    )
                )
            parts = fields.source_path.split("/")
            expected_tail = [fields.scenario_id, f"{fields.scenario_version}.json"]
            if len(parts) != 3 or parts[0] not in FAMILY_DIRECTORIES or parts[1:] != expected_tail:
                violations.append(
                    ContractViolation(
                        "CONTEXT_MISMATCH",
                        ("context", "source_path"),
                        "expected the catalog path <family>/<scenario_id>/<scenario_version>.json",
                    )
                )
    if violations:
        raise ReplayPreflightError(
            "INVALID_RUN_CONTEXT", {"violations": [v.to_dict() for v in violations]}
        )


def _checked_stream(loaded: LoadedScenario, speed: float | None) -> LoadedScenario:
    # A hand-built LoadedScenario has not passed the loader: its events may carry
    # values that never passed validation, and a negative gap would otherwise be
    # skipped silently, delivering events out of order. An empty stream would
    # "complete" without delivering any evidence.
    events, violations = _revalidated_events(loaded.events)
    if not violations:
        violations = find_timeline_violations(events)
    if not loaded.events:
        violations.append(
            ContractViolation("EMPTY_EVENT_STREAM", ("events",), "a run must deliver evidence")
        )
    if violations:
        raise ReplayPreflightError(
            "INVALID_EVENT_STREAM", {"violations": [v.to_dict() for v in violations]}
        )
    if speed is not None and events:
        longest_wait = events[-1].received_offset_ms / 1000 / speed
        if not math.isfinite(longest_wait):
            # e.g. a subnormal speed: the run would hang instead of failing.
            raise ReplayPreflightError("INVALID_REPLAY_SPEED", {"speed": repr(speed)})
    return LoadedScenario(loaded.context, events)


def build_submissions(
    loaded: LoadedScenario, config: ReplayConfig, run_id: str
) -> tuple[EvidenceSubmission, ...]:
    """Every submission with its absolute times; fails before any delivery."""
    origin = _origin(config)
    return tuple(
        EvidenceSubmission(
            run_id=run_id,
            scenario_id=loaded.context.scenario_id,
            scenario_version=loaded.context.scenario_version,
            event_id=event.event_id,
            sequence=event.sequence,
            observed_at=_at(origin, event.evidence_input.observed_offset_ms, event.event_id),
            received_at=_at(origin, event.received_offset_ms, event.event_id),
            evidence_input=event.evidence_input,
        )
        for event in loaded.events
    )


async def replay(
    loaded: LoadedScenario,
    sink: EvidenceSink,
    config: ReplayConfig,
    *,
    run_id: str,
    sleep: Sleep = asyncio.sleep,
    control: ReplayControl | None = None,
) -> ReplayResult:
    speed = _speed(config)
    _check_context(loaded.context)
    loaded = _checked_stream(loaded, speed)  # replay only the revalidated events
    submissions = build_submissions(loaded, config, run_id)
    run_origin = utc_text(_origin(config))
    outcomes: list[EventOutcome] = []

    def cancelled() -> ReplayResult:
        return ReplayResult(loaded.context, run_origin, "cancelled", tuple(outcomes), None)

    def failed(
        event: EvidenceInjectionEvent, operation: FailedOperation, exc: Exception
    ) -> ReplayResult:
        failure = ReplayFailure(event.event_id, event.sequence, operation, type(exc).__name__)
        return ReplayResult(loaded.context, run_origin, "failed", tuple(outcomes), failure)

    # Both handlers below are deliberately broad: an injected sleep or sink may fail in
    # any way, and the run must end with the failure recorded in its result instead of
    # losing the outcomes so far (I1 §3). Cancellation is a BaseException and propagates.
    previous_offset_ms = 0
    for event, submission in zip(loaded.events, submissions, strict=True):
        if control is not None and control.stop_requested:
            return cancelled()
        gap_ms = event.received_offset_ms - previous_offset_ms
        previous_offset_ms = event.received_offset_ms
        if speed is not None and gap_ms > 0:
            try:
                if control is None:
                    await sleep(gap_ms / 1000 / speed)
                else:
                    await control.wait(gap_ms / 1000 / speed, sleep)
            except Exception as exc:  # noqa: BLE001
                return failed(event, "pacing", exc)
        else:
            # Unpaced or tied: without a wait, a sink that never awaits would hold the
            # event loop for the whole stream. One yield per event lets other runs, a
            # stop request and cancellation in; it is not pacing, so the injected sleep
            # is not used.
            await asyncio.sleep(0)
        if control is not None and control.stop_requested:
            return cancelled()
        try:
            result = _snapshot_result(await sink.submit(submission))
        except Exception as exc:  # noqa: BLE001
            return failed(event, "submission", exc)
        outcomes.append(EventOutcome(event.event_id, event.sequence, result))
    return ReplayResult(loaded.context, run_origin, "completed", tuple(outcomes), None)
