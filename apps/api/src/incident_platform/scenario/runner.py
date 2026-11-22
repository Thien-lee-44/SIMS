"""Scenario runner: one auditable run record per attempt (SCEN-02C, part of #38).

Every attempt, including one rejected while loading, yields a `ScenarioRunRecord`
whose field names follow RunRecord (B1–B4 contract §5.3) where they overlap. It is
an in-memory, exportable record; the persisted run_record artifact belongs to WP9
(docs/architecture/scenario-contract.md §11).
"""

import asyncio
import dataclasses
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.model import StableId
from incident_platform.scenario.run import LoadedScenario, load_scenario_run, select_scenario_run
from incident_platform.scenario.scheduler import (
    EventOutcome,
    EvidenceSink,
    ReplayConfig,
    ReplayControl,
    ReplayPreflightError,
    ReplayResult,
    ReplayStatus,
    Sleep,
    describe_speed,
    replay,
    utc_text,
)

# A catalog root, validated for one run, or the snapshot `load_seed_catalog` returned,
# validated once and shared by the runs of a batch (docs/architecture/scenario-contract.md §9).
CatalogSource = Path | ValidatedCatalog
Clock = Callable[[], datetime]
Monotonic = Callable[[], float]
RunIdSource = Callable[[], str]
FailureClass = Literal[
    "load_rejected",  # the request or the catalog was rejected (structured detail)
    "load_error",  # the catalog could not be read (exception type only)
    "preflight_rejected",  # replay configuration or event stream rejected
    "pacing_error",  # the wait before an event failed; that event was not delivered
    "ingestion_error",  # the sink raised (event and exception type only)
    "stopped",  # a stop request ended the run before its last event
]


@dataclass(frozen=True)
class RunRequest:
    scenario_id: str
    scenario_version: str
    evidence_variant: str


@dataclass(frozen=True)
class ScenarioRunRecord:
    run_id: str
    # As requested; checked by the loader, so they are echoed even when loading fails.
    scenario_id: str
    scenario_version: str
    evidence_variant: str
    # Known only once the scenario loaded; None means it never did (see failure_class).
    scenario_instance_id: str | None
    source_path: str | None
    planned_event_count: int | None
    # Replay configuration and controls, recorded as given for audit. stop_requested
    # is true if a stop arrived before the record was written, even after the last
    # event; execution_status says whether it cut the run short.
    run_origin: str
    replay_speed: str
    stop_requested: bool
    started_at: str
    finished_at: str
    duration_ms: int
    execution_status: ReplayStatus
    outcomes: tuple[EventOutcome, ...]
    # Set exactly when execution_status is "failed" or "cancelled" (§5.3).
    failure_class: FailureClass | None
    failure_details: dict[str, object] | None

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_run_id() -> str:
    return str(uuid.uuid4())


_STABLE_ID = TypeAdapter(StableId)


def _checked_run_id(value: object) -> str:
    # Like the clock, the injected source is not type-checked at runtime. Its value is
    # copied into every submission and the record, so a wrong one is a programming
    # error raised before loading, not a recorded run: it must be an exportable
    # StableId, the identifier shape the DATA-02 boundary expects.
    if not isinstance(value, str):
        raise TypeError(f"new_run_id returned {type(value).__name__}, expected str")
    try:
        return _STABLE_ID.validate_python(value)
    except ValidationError as exc:
        raise ValueError("new_run_id must return a StableId") from exc


def _utc_text(moment: datetime) -> str:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("the run clock must return timezone-aware datetimes")
    return utc_text(moment.astimezone(UTC))


def _recorded_text(value: object) -> str:
    """A request value as the record shows it: strings as given, anything else (which
    the request rejects) by type only, so the record always exports as JSON."""
    return value if isinstance(value, str) else f"<{type(value).__name__}>"


def _request_problems(request: RunRequest) -> dict[str, object]:
    # RunRequest is a dataclass, so its str annotations are not enforced at runtime.
    return {
        name: type(value).__name__
        for name, value in vars(request).items()
        if not isinstance(value, str)
    }


def _catalog_problem(catalog: object) -> str | None:
    # The annotation is not enforced at runtime. A wrong type, including a hand-built
    # collection of seeds, is a recorded rejection rather than an unvalidated run.
    if isinstance(catalog, Path | ValidatedCatalog):
        return None
    return type(catalog).__name__


def _origin_text(origin: object) -> str:
    # Origins that preflight rejects are recorded as given, not reinterpreted: a value
    # that is not a datetime (by type only), a naive one, or one whose UTC instant lies
    # outside datetime (e.g. datetime.min at UTC+14), which must not crash the record.
    if not isinstance(origin, datetime):
        return _recorded_text(origin)
    if origin.tzinfo is None or origin.utcoffset() is None:
        return origin.isoformat()
    try:
        return _utc_text(origin)
    except OverflowError:
        return origin.isoformat()


def _failure(
    result: ReplayResult | None, rejection: tuple[FailureClass, dict[str, object]] | None
) -> tuple[FailureClass, dict[str, object]] | tuple[None, None]:
    if rejection is not None:
        return rejection
    if result is not None and result.failure is not None:
        failure = result.failure
        details: dict[str, object] = {
            "event_id": failure.event_id,
            "sequence": failure.sequence,
            "error_type": failure.error_type,
        }
        return ("pacing_error" if failure.operation == "pacing" else "ingestion_error"), details
    if result is not None and result.status == "cancelled":
        stopped: dict[str, object] = {"delivered_event_count": len(result.outcomes)}
        return "stopped", stopped
    return None, None


async def run_scenario(
    catalog: CatalogSource,
    request: RunRequest,
    sink: EvidenceSink,
    config: ReplayConfig,
    *,
    control: ReplayControl | None = None,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = _utc_now,
    monotonic: Monotonic = time.monotonic,
    new_run_id: RunIdSource = _new_run_id,
) -> ScenarioRunRecord:
    """Load, replay and record one run; rejections become a failed record, not an error.

    Task cancellation still propagates; use `control` to stop a run with a record.
    A batch passes the `ValidatedCatalog` of one `load_seed_catalog` call as
    `catalog`, so the catalog is validated once instead of once per run.
    """
    return await _run_scenario(
        catalog,
        request,
        sink,
        config,
        control=control,
        sleep=sleep,
        clock=clock,
        monotonic=monotonic,
        new_run_id=new_run_id,
    )


async def _run_prepared_scenario(
    loaded: LoadedScenario,
    sink: EvidenceSink,
    config: ReplayConfig,
    *,
    clock: Clock,
    monotonic: Monotonic,
    new_run_id: RunIdSource,
) -> ScenarioRunRecord:
    """Replay a privately retained validated stream without resolving mutable sources."""
    context = loaded.context
    return await _run_scenario(
        None,
        RunRequest(context.scenario_id, context.scenario_version, context.evidence_variant),
        sink,
        config,
        clock=clock,
        monotonic=monotonic,
        new_run_id=new_run_id,
        prepared=loaded,
    )


async def _run_scenario(
    catalog: CatalogSource | None,
    request: RunRequest,
    sink: EvidenceSink,
    config: ReplayConfig,
    *,
    control: ReplayControl | None = None,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = _utc_now,
    monotonic: Monotonic = time.monotonic,
    new_run_id: RunIdSource = _new_run_id,
    prepared: LoadedScenario | None = None,
) -> ScenarioRunRecord:
    run_id = _checked_run_id(new_run_id())
    started_at = _utc_text(clock())
    started = monotonic()
    loaded: LoadedScenario | None = None
    result: ReplayResult | None = None
    rejection: tuple[FailureClass, dict[str, object]] | None = None
    wrong_types = _request_problems(request)
    wrong_catalog = _catalog_problem(catalog)
    try:
        if prepared is not None:
            loaded = prepared
        elif wrong_types:
            rejection = (
                "load_rejected",
                {"code": "INVALID_RUN_REQUEST", "detail": {"field_types": wrong_types}},
            )
        elif wrong_catalog is not None:
            rejection = (
                "load_rejected",
                {"code": "INVALID_CATALOG_SOURCE", "detail": {"type": wrong_catalog}},
            )
        else:
            # Reading and validating a catalog and generating the instance are
            # blocking work; in a thread they leave the event loop to other runs.
            identity = (request.scenario_id, request.scenario_version, request.evidence_variant)
            if isinstance(catalog, ValidatedCatalog):
                loaded = await asyncio.to_thread(select_scenario_run, catalog, *identity)
            else:
                loaded = await asyncio.to_thread(load_scenario_run, cast(Path, catalog), *identity)
    except ArtifactRejectedError as exc:
        rejection = ("load_rejected", exc.to_dict())
    except OSError as exc:
        # Unreadable catalog file: record the type only, the message may hold paths.
        rejection = ("load_error", {"error_type": type(exc).__name__})
    if loaded is not None:
        try:
            result = await replay(loaded, sink, config, run_id=run_id, sleep=sleep, control=control)
        except ReplayPreflightError as exc:
            rejection = ("preflight_rejected", exc.to_dict())
    failure_class, failure_details = _failure(result, rejection)
    duration_ms = round((monotonic() - started) * 1000)
    finished_at = _utc_text(clock())
    return ScenarioRunRecord(
        run_id=run_id,
        scenario_id=_recorded_text(request.scenario_id),
        scenario_version=_recorded_text(request.scenario_version),
        evidence_variant=_recorded_text(request.evidence_variant),
        scenario_instance_id=loaded.context.scenario_instance_id if loaded else None,
        source_path=loaded.context.source_path if loaded else None,
        planned_event_count=len(loaded.events) if loaded else None,
        run_origin=_origin_text(config.run_origin),
        replay_speed=config.speed if config.speed == "unpaced" else describe_speed(config.speed),
        stop_requested=control is not None and control.stop_requested,
        started_at=started_at,
        finished_at=finished_at,
        duration_ms=duration_ms,
        execution_status=result.status if result is not None else "failed",
        outcomes=result.outcomes if result is not None else (),
        failure_class=failure_class,
        failure_details=failure_details,
    )
