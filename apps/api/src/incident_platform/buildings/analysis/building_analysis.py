"""Run the selected workflow against a saved building incident."""

from asyncio import CancelledError, to_thread
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from logging import getLogger
from time import perf_counter
from types import MappingProxyType
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import func, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.source_role_response import CommonRoleResponse
from incident_platform.buildings.analysis.calibrated_readings import SourceReadingUnavailable
from incident_platform.buildings.analysis.measurement_display import (
    cited_measurement_groups,
    operator_display_metadata,
)
from incident_platform.buildings.analysis.reading_reference import ReadingReference
from incident_platform.buildings.analysis.source_readings import (
    SavedSourceAssessment,
    SourceAssessmentResult,
    SourceAssessmentStore,
    SourceReadingPlan,
    assess_source_readings,
)
from incident_platform.buildings.reports.demo_reports import READ_OPERATOR_REPORT, DemoReportView
from incident_platform.buildings.reports.incident_context import ReportBuildingContext
from incident_platform.buildings.reports.saved_reports import saved_report_view
from incident_platform.buildings.simulation.observations import BuildingRun
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.baselines import B3, B4, Baseline
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.reply_check_codes import MODEL_ROLE_RESPONSE_INVALID
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.experiments.runs.adaptive_workflow import AdaptiveRunService
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.output.semantic_payload import bind_semantic_payload
from incident_platform.persistence.adaptive.adaptive_result_reader import read_adaptive_result
from incident_platform.persistence.adaptive.adaptive_run_records import (
    AdaptiveEvent,
    AdaptiveExecution,
    RouteAdmitted,
    replay_adaptive,
)
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    B4_RESULT_CANCELLED,
    B4_RESULT_FAILED,
    AdaptiveRunRecord,
    AdaptiveRunResult,
)
from incident_platform.persistence.building_observations import BuildingObservationStore
from incident_platform.persistence.building_sources import BuildingSourceStore
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import (
    ROLE_HISTORY_INVALID,
    SAVED_PLANNING_INPUT_REQUIRED,
    PersistenceError,
)
from incident_platform.persistence.records import checked_bytes, checked_id
from incident_platform.persistence.roles.five_role_producer import FixedRoleRun
from incident_platform.persistence.roles.five_role_records import (
    FiveRoleCallReserved,
    FiveRoleEvent,
    FiveRoleExecution,
)
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_history import (
    ToolEpisodeHistory,
    replay_five_roles,
    replay_neutral_roles,
)
from incident_platform.persistence.roles.role_tool_records import (
    SourceToolObserved,
    ToolCallObserved,
)
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralRoleEvent,
    NeutralRoleExecution,
)
from incident_platform.persistence.schema import role_episode_events, role_episode_executions
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.persistence.transaction import read_transaction
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.change_error_codes import UNSUPPORTED_TRANSITION_RULES
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import SUPPORTED_OPEN_INCIDENT_CHANGE_RULES
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED
from incident_platform.tracing.run_logs import (
    LOG_CANCELLED,
    LOG_CODE_RUN_FAILED,
    LOG_COMPLETED,
    LOG_EVENT_BUILDING_ANALYSIS_FAILED,
    LOG_EVENT_BUILDING_ANALYSIS_FINISHED,
    LOG_EVENT_BUILDING_ANALYSIS_STARTED,
    LOG_EVENT_BUILDING_ANALYSIS_STOPPED,
    LOG_FAILED,
    LOG_UNRESOLVED,
    EventName,
    LogFields,
    log_run,
    write_run_log,
)

ANALYSIS_SERVICE_ID = "building_analysis"
ANALYSIS_EXECUTION_PREFIX = "building_analysis_"
ANALYSIS_TRACE_PREFIX = "building_trace_"
_LOG = getLogger(__name__)

AnalysisStatus = Literal["not_started", "started", "completed", "workflow_stopped", "failed", "cancelled"]


class BuildingAnalysisError(ValueError):
    """The requested analysis cannot use the saved incident or approved sources."""

    def __init__(self, message: str, *, execution_id: str | None = None) -> None:
        super().__init__(message)
        self.execution_id = execution_id


class BuildingAnalysisAttempt(BaseModel):
    """Small view of a result already saved by the role store."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    configuration: Baseline
    execution_id: str
    incident_id: str
    trace_id: str
    started_from_state: int
    last_saved_state: int
    roles_started: int
    model_calls: int
    status: AnalysisStatus
    outcome: str | None
    answer: dict[str, object] | None
    problems: tuple[dict[str, object], ...]
    source_assessment: SourceAssessmentResult | None = None
    source_assessment_reason: str | None = None
    model_response: dict[str, object] | None = None
    verification_response: dict[str, object] | None = None
    building_id: str | None = None
    operator_measurements: tuple[dict[str, object], ...] = ()
    operator_evidence_times: tuple[dict[str, str], ...] = ()
    operator_labels: dict[str, str] = {}


@dataclass(frozen=True, slots=True)
class BuildingAnalysisInput:
    execution_id: str
    trace_id: str
    basis: StateBinding
    report: AcceptedEvidence
    building: ReportBuildingContext
    source_assessment: SourceAssessmentResult | None = None
    source_assessment_reason: str | None = None


class BuildingAnalysisRunner(Protocol):
    async def run(self, inputs: BuildingAnalysisInput) -> BuildingAnalysisAttempt: ...


@dataclass(frozen=True, slots=True)
class BuildingAnalysisInstallation:
    """Use one source check and a table of workflow runners installed by the app."""

    check_sources: Callable[[AcceptedEvidence, ReportBuildingContext], Awaitable[None]]
    runners: Mapping[Baseline, BuildingAnalysisRunner]
    plan_source_readings: Callable[
        [AcceptedEvidence, ReportBuildingContext], Awaitable[SourceReadingPlan | None]
    ] | None = None

    register_reading_reference: Callable[[ReadingReference], None] | None = None
    assess_published_observations: Callable[[ReportBuildingContext], Awaitable[SourceAssessmentResult | None]] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "runners", MappingProxyType(dict(self.runners)))


@dataclass(frozen=True, slots=True)
class FixedBuildingAnalysis:
    make_runner: Callable[[BuildingAnalysisInput], FixedRoleRun]
    source_assessments: SourceAssessmentStore | None = None

    async def run(self, inputs: BuildingAnalysisInput) -> BuildingAnalysisAttempt:
        runner = self.make_runner(inputs)
        basis = inputs.basis
        original = await runner.start(inputs.execution_id, basis.run_id, basis.incident_id, inputs.trace_id)
        _check_start(inputs, original.execution.initial_basis, original.execution.service_id)
        if self.source_assessments is not None and inputs.source_assessment is not None:
            await self.source_assessments.save(_source_assessment_record(inputs))
        return _fixed_attempt(await runner.run(inputs.execution_id))


@dataclass(frozen=True, slots=True)
class AdaptiveBuildingAnalysis:
    make_runner: Callable[[BuildingAnalysisInput], AdaptiveRunService]

    async def run(self, inputs: BuildingAnalysisInput) -> BuildingAnalysisAttempt:
        runner = self.make_runner(inputs)
        basis = inputs.basis
        original = await runner.create(inputs.execution_id, basis.run_id, basis.incident_id, inputs.trace_id)
        _check_start(inputs, original.execution.initial_basis, original.execution.service_id)
        result = await runner.run(inputs.execution_id)
        return _adaptive_attempt(result)


def _source_assessment_record(inputs: BuildingAnalysisInput) -> SavedSourceAssessment:
    if inputs.source_assessment is None:
        raise ValueError("A source assessment must exist before it is recorded.")
    return SavedSourceAssessment(
        execution_id=inputs.execution_id, incident_id=inputs.basis.incident_id,
        trace_id=inputs.trace_id, state_version=inputs.basis.state_version,
        report_id=inputs.report.record.evidence_id, building_run_id=inputs.building.run.run_id,
        report_context_checksum=hash_bytes(write_model_json(inputs.building)),
        result=inputs.source_assessment,
    )


def _check_start(inputs: BuildingAnalysisInput, basis: StateBinding, service_id: str) -> None:
    if basis != inputs.basis or service_id != ANALYSIS_SERVICE_ID:
        raise BuildingAnalysisError(
            "The incident changed or the installed workflow service is wrong. Start analysis again.",
            execution_id=inputs.execution_id,
        )


class BuildingAnalysisService:
    """Check a saved report before calling the selected runner."""

    def __init__(
        self, store: PostgresStore, installation: BuildingAnalysisInstallation | None = None,
        source_assessments: SourceAssessmentStore | None = None,
    ) -> None:
        self._store = store
        self._installation = installation
        self._readings = BuildingObservationStore(store.engine)
        self._source_assessments = source_assessments

    @property
    def configurations(self) -> tuple[Baseline, ...]:
        return tuple(self._installation.runners) if self._installation is not None else ()

    async def read_building_run(self, incident_id: str) -> BuildingRun:
        """Read the simulator identity already bound to this incident's reports."""
        _, _, building = await self._read_current_report(incident_id)
        return building.run

    async def saved_reports(self, incident_id: str) -> tuple[DemoReportView, ...]:
        incident_id = checked_id(incident_id)
        state = await self._store.current_state(incident_id, incident_id)
        if state is None:
            raise BuildingAnalysisError("Choose a saved building incident.")
        saved = await self._store.evidence_many(state.run_id, tuple(ref.evidence_id for ref in state.evidence_refs))
        reports = []
        for accepted in saved:
            if accepted is None:
                raise BuildingAnalysisError("A saved report is missing.")
            if not isinstance(accepted.record, EvidenceWithSource):
                continue
            operations = {step.operation for step in accepted.record.processing_steps}
            if not operations.intersection({"read_simulation_signal", "read_practice_report", "read_fire_illustration", READ_OPERATOR_REPORT}):
                continue
            context = await self._read_building_context(incident_id, accepted)
            reports.append((accepted.delivery.sequence, saved_report_view(accepted.record, context)))
        return tuple(view for _, view in sorted(reports, key=lambda item: item[0]))

    async def read_basis(self, incident_id: str) -> StateBinding:
        basis, _, _ = await self._read_current_report(incident_id)
        return basis

    async def analyze_current(self, incident_id: str, configuration: Baseline, *, report_id: str | None = None, require_source_assessment: bool = False, expected_context_checksum: str | None = None) -> BuildingAnalysisAttempt:
        """Use the sources and workflow installed by the app."""
        installation = self._installation
        if installation is None:
            raise BuildingAnalysisError("Install approved building sources and model settings before analysis.")

        runner = installation.runners.get(configuration)
        if runner is None:
            raise BuildingAnalysisError("Choose a configuration installed on this server.")

        basis, report, building = await (
            self._read_current_report(incident_id) if report_id is None
            else self._read_current_report(incident_id, report_id=report_id)
        )
        if expected_context_checksum is not None and hash_bytes(write_model_json(building)) != expected_context_checksum:
            raise BuildingAnalysisError("The queued analysis does not match the saved report context.")
        try:
            await installation.check_sources(report, building)
        except BuildingAnalysisError:
            raise
        except (PersistenceError, ValueError) as error:
            raise BuildingAnalysisError("The building sources could not be checked.") from error
        assessment, assessment_reason = await self._check_source_readings(installation, report, building)
        if require_source_assessment and assessment is None:
            raise BuildingAnalysisError("Source search is not ready: " + (assessment_reason or "saved_readings_unavailable"))
        if await self.read_basis(incident_id) != basis:
            raise BuildingAnalysisError("A new report changed the incident. Start analysis again.")

        inputs = BuildingAnalysisInput(
            execution_id=f"{ANALYSIS_EXECUTION_PREFIX}{uuid4().hex}",
            trace_id=f"{ANALYSIS_TRACE_PREFIX}{uuid4().hex}",
            basis=basis,
            report=report,
            building=building,
            source_assessment=assessment, source_assessment_reason=assessment_reason,
        )
        with log_run(run_id=basis.run_id, incident_id=basis.incident_id, trace_id=inputs.trace_id):
            return await self._run_analysis(inputs, configuration, runner, assessment)

    async def _run_analysis(
        self, inputs: BuildingAnalysisInput, configuration: Baseline, runner: BuildingAnalysisRunner,
        assessment: SourceAssessmentResult | None,
    ) -> BuildingAnalysisAttempt:
        start = perf_counter()
        basis = inputs.basis
        write_run_log(LOG_EVENT_BUILDING_ANALYSIS_STARTED, state_version=basis.state_version)
        try:
            attempt = await runner.run(inputs)
            if (attempt.configuration, attempt.execution_id, attempt.incident_id, attempt.trace_id) != (
                configuration, inputs.execution_id, basis.incident_id, inputs.trace_id,
            ) or attempt.started_from_state != basis.state_version or attempt.source_assessment is not None:
                raise BuildingAnalysisError("The analysis result does not match the request.")
            attempt = await self._save_source_assessment(inputs, attempt, assessment)
            attempt = attempt.model_copy(update={"source_assessment_reason": inputs.source_assessment_reason})
        except CancelledError:
            write_run_log(LOG_EVENT_BUILDING_ANALYSIS_STOPPED, result=LOG_CANCELLED)
            raise
        except BuildingAnalysisError:
            write_run_log(LOG_EVENT_BUILDING_ANALYSIS_FAILED, code=LOG_CODE_RUN_FAILED, result=LOG_FAILED)
            raise
        except (ArtifactRejectedError, PersistenceError, ValueError, RuntimeError) as error:
            write_run_log(LOG_EVENT_BUILDING_ANALYSIS_FAILED, code=LOG_CODE_RUN_FAILED, result=LOG_FAILED)
            raise BuildingAnalysisError(
                "Analysis stopped. Read the saved attempt before starting another one.",
                execution_id=inputs.execution_id,
            ) from error
        fields: LogFields = {
            "state_version": attempt.last_saved_state, "call_count": attempt.model_calls,
            "duration_ms": round((perf_counter() - start) * 1000),
        }
        event: EventName
        if attempt.status == LOG_COMPLETED:
            event = LOG_EVENT_BUILDING_ANALYSIS_FINISHED
            fields["result"] = LOG_COMPLETED
        elif attempt.status == LOG_FAILED:
            event = LOG_EVENT_BUILDING_ANALYSIS_FAILED
            fields["code"] = LOG_CODE_RUN_FAILED
            fields["result"] = LOG_FAILED
        else:
            event = LOG_EVENT_BUILDING_ANALYSIS_STOPPED
            fields["result"] = LOG_CANCELLED if attempt.status == LOG_CANCELLED else LOG_UNRESOLVED
        write_run_log(event, **fields)
        return attempt

    async def _save_source_assessment(
        self, inputs: BuildingAnalysisInput, attempt: BuildingAnalysisAttempt,
        assessment: SourceAssessmentResult | None,
    ) -> BuildingAnalysisAttempt:
        if assessment is None or self._source_assessments is None:
            return attempt
        saved = _source_assessment_record(inputs)
        try:
            await self._source_assessments.save(saved)
        except (PersistenceError, ValueError) as error:
            raise BuildingAnalysisError(
                "The source check could not be saved. Read the saved workflow result.",
                execution_id=attempt.execution_id,
            ) from error
        return attempt.model_copy(update={"source_assessment": assessment})

    async def _check_source_readings(
        self, installation: BuildingAnalysisInstallation,
        report: AcceptedEvidence, building: ReportBuildingContext,
    ) -> tuple[SourceAssessmentResult | None, str | None]:
        if building.indicators and not building.latest:
            return None, "safety_indicator_independent_of_hvac_source_search"
        if installation.assess_published_observations is not None:
            if self._source_assessments is None:
                return None, "source_assessment_store_unavailable"
            try:
                result = await installation.assess_published_observations(building)
                return result, None if result is not None else "published_observations_unavailable"
            except (OSError, PersistenceError, ValueError):
                return None, "published_observation_check_failed"
        make_plan = installation.plan_source_readings
        if make_plan is None:
            return None, "source_plan_not_installed"
        if self._source_assessments is None:
            return None, "source_assessment_store_unavailable"
        try:
            plan = await make_plan(report, building)
            if plan is None:
                return None, "compatible_reading_plan_unavailable"
            result = await to_thread(assess_source_readings, plan, report.record.evidence_id, building)
            return result, None if result is not None else "saved_readings_unavailable"
        except SourceReadingUnavailable as error:
            reason = error.code
        except (OSError, PersistenceError, ValueError):
            reason = "source_plan_invalid"
        _LOG.warning("The building report source could not be checked.", extra={
            "report_id": report.record.evidence_id, "source_assessment_reason": reason,
        })
        return None, reason

    async def attempt(self, incident_id: str, execution_id: str) -> BuildingAnalysisAttempt:
        """Read a saved attempt for the requested incident."""
        attempts = await self._read_attempts(incident_id, execution_id=execution_id)
        if not attempts:
            raise BuildingAnalysisError("The analysis attempt was not found for this incident.")
        return attempts[0]

    async def recent_incidents(
        self, allowed_run_ids: tuple[str, ...], building_ids: tuple[str, ...], *,
        limit: int, offset: int, search: str, analysed_only: bool,
        related_run_id: str = "", incident_id: str = "",
    ) -> tuple[tuple[str, BuildingRun, str, int], ...]:
        return await self._readings.saved_incidents(
            allowed_run_ids, building_ids, execution_prefix=ANALYSIS_EXECUTION_PREFIX,
            limit=limit, offset=offset, search=search, analysed_only=analysed_only,
            related_run_id=related_run_id, incident_id=incident_id)

    async def attempts(self, incident_id: str) -> tuple[BuildingAnalysisAttempt, ...]:
        """Show saved attempts without starting a model or trusting unfinished output."""
        return await self._read_attempts(incident_id)

    async def _read_current_report(
        self, incident_id: str, *, report_id: str | None = None,
    ) -> tuple[StateBinding, AcceptedEvidence, ReportBuildingContext]:
        incident_id = checked_id(incident_id)
        state = await self._store.current_state(incident_id, incident_id)
        if state is None or not state.evidence_refs:
            raise BuildingAnalysisError("Choose a saved building incident with a report.")
        basis = bind_incident_state(state)
        report = await self._read_last_report(state) if report_id is None else await self._read_selected_report(state, report_id)
        building = await self._read_building_context(incident_id, report)
        return basis, report, building

    async def _read_selected_report(self, state: IncidentState, report_id: str) -> AcceptedEvidence:
        report_id = checked_id(report_id)
        if report_id not in {ref.evidence_id for ref in state.evidence_refs}:
            raise BuildingAnalysisError("Choose a report saved for this incident.")
        records = await self._store.evidence_many(state.run_id, (report_id,))
        if len(records) != 1 or records[0] is None:
            raise BuildingAnalysisError("The selected report is missing.")
        return records[0]

    async def _read_last_report(self, state: IncidentState) -> AcceptedEvidence:
        report_ids = tuple(ref.evidence_id for ref in state.evidence_refs)
        saved = await self._store.evidence_many(state.run_id, report_ids)
        if not saved or any(report is None for report in saved):
            raise BuildingAnalysisError("A report saved for this incident is missing.")
        return max((report for report in saved if report is not None), key=lambda report: report.delivery.sequence)

    async def _read_building_context(
        self, incident_id: str, report: AcceptedEvidence,
    ) -> ReportBuildingContext:
        document = await self._readings.read_context(incident_id, report.record.evidence_id)
        if document is None:
            raise BuildingAnalysisError("The last report has no saved building readings.")
        building = ReportBuildingContext.model_validate(document)
        if building.report_received_at != report.record.received_at:
            raise BuildingAnalysisError("The building readings belong to another report.")
        return building

    async def _read_attempts(
        self, incident_id: str, *, execution_id: str | None = None,
    ) -> tuple[BuildingAnalysisAttempt, ...]:
        incident_id = checked_id(incident_id)
        statement = select(role_episode_executions).where(
            role_episode_executions.c.run_id == incident_id,
            role_episode_executions.c.incident_id == incident_id,
            func.left(
                role_episode_executions.c.execution_id, len(ANALYSIS_EXECUTION_PREFIX)
            ) == ANALYSIS_EXECUTION_PREFIX,
        )
        if execution_id is not None:
            statement = statement.where(role_episode_executions.c.execution_id == checked_id(execution_id))
        else:
            statement = statement.order_by(
                role_episode_executions.c.state_version,
                role_episode_executions.c.execution_id,
            )
        async with read_transaction(self._store.engine) as connection:
            headers = (await connection.execute(statement)).mappings().all()
            result = []
            for row in headers:
                result.append(await _read_attempt(connection, row))
        attempts = tuple([await self._read_source_assessment(attempt, basis) for attempt, basis in result])
        if not attempts:
            return attempts
        try:
            _, _, building = await self._read_current_report(incident_id)
        except BuildingAnalysisError:
            return attempts
        return tuple(attempt.model_copy(update={"building_id": building.run.source.building_id}) for attempt in attempts)

    async def _read_source_assessment(
        self, attempt: BuildingAnalysisAttempt, basis: StateBinding,
    ) -> BuildingAnalysisAttempt:
        if self._source_assessments is None:
            return attempt
        saved = await self._source_assessments.read(attempt.incident_id, attempt.execution_id)
        if saved is None:
            return attempt
        if (saved.execution_id, saved.incident_id, saved.trace_id, saved.state_version) != (
            attempt.execution_id, attempt.incident_id, attempt.trace_id, attempt.started_from_state,
        ):
            raise BuildingAnalysisError("The saved source check does not match the workflow run.")
        report = await self._read_selected_report(await self._store.state_at(basis), saved.report_id)
        if report.record.evidence_id != saved.report_id:
            raise BuildingAnalysisError("The source check belongs to another report.")
        building = await self._read_building_context(attempt.incident_id, report)
        if (building.run.run_id, hash_bytes(write_model_json(building))) != (
            saved.building_run_id, saved.report_context_checksum,
        ):
            raise BuildingAnalysisError("The saved source check does not match the report readings.")
        return attempt.model_copy(update={"source_assessment": saved.result})


async def _read_attempt(
    connection: AsyncConnection, row: RowMapping,
) -> tuple[BuildingAnalysisAttempt, StateBinding]:
    document = _read_document(row)
    kind = document.get("schema_id")
    if kind == RoleRecordKind.WORKFLOW_RUN:
        header = _read_record(document, row, AdaptiveRunRecord)
        _check_record_scope(header.execution_id, header.initial_basis, header.service_id, row)
        child_row = (await connection.execute(select(role_episode_executions).where(
            role_episode_executions.c.execution_id == header.adaptive_execution_id,
        ))).mappings().one()
        child = _read_record(_read_document(child_row), child_row, AdaptiveExecution)
        _check_record_scope(child.execution_id, child.initial_basis, child.service_id, child_row)
        if (child.initial_basis, child.trace_id, child.profile, child.initial_receipt_ids) != (
            header.initial_basis, header.trace_id, header.profile.adaptive, header.source_receipt_ids,
        ):
            raise BuildingAnalysisError("The adaptive role record does not match the saved workflow.")
        events = await _read_events(connection, child.execution_id, AdaptiveEvent)
        result = await read_adaptive_result(connection, header, replay_adaptive(child, events))
        return _adaptive_attempt(result), header.initial_basis

    if kind == RoleRecordKind.SEPARATE_VERIFIER_RUN:
        neutral = _read_record(document, row, NeutralRoleExecution)
        _check_record_scope(neutral.execution_id, neutral.initial_basis, neutral.service_id, row)
        neutral_events = await _read_events(connection, neutral.execution_id, NeutralRoleEvent)
        return _fixed_attempt(replay_neutral_roles(neutral, neutral_events)), neutral.initial_basis
    fixed = _read_record(document, row, FiveRoleExecution)
    _check_record_scope(fixed.execution_id, fixed.initial_basis, fixed.service_id, row)
    fixed_events = await _read_events(connection, fixed.execution_id, FiveRoleEvent)
    return _fixed_attempt(replay_five_roles(fixed, fixed_events)), fixed.initial_basis


def _check_record_scope(execution_id: str, basis: StateBinding, service_id: str, row: RowMapping) -> None:
    if service_id != ANALYSIS_SERVICE_ID or (
        execution_id, basis.run_id, basis.incident_id, basis.state_version,
    ) != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"]):
        raise BuildingAnalysisError("The saved analysis record does not match the incident.")


async def _read_events[T: BaseModel](
    connection: AsyncConnection, execution_id: str, model: type[T],
) -> tuple[T, ...]:
    event_rows = (await connection.execute(
        select(role_episode_events).where(
            role_episode_events.c.execution_id == execution_id,
        ).order_by(role_episode_events.c.sequence)
    )).mappings().all()
    return tuple(_read_record(_read_document(row), row, model) for row in event_rows)


def _saved_model_response(history: ToolEpisodeHistory, role: str) -> dict[str, object] | None:
    for event in reversed(history.events):
        observed = event.observation
        if not isinstance(observed, ToolCallObserved):
            continue
        result = observed.result
        if (result.context.role == role and result.status == CALL_COMPLETED
            and result.completion_text and not result.tool_requests):
            return {
                "call_id": result.call_id, "role": result.context.role,
                "requested_model": result.requested_model.model_dump(mode="json"),
                "resolved_model": result.resolved_model.model_dump(mode="json") if result.resolved_model else None,
                "content": result.completion_text,
            }
    return None


def _saved_payload_problems(history: ToolEpisodeHistory) -> tuple[dict[str, object], ...]:
    if history.completion is not None or history.reservation is None:
        return ()
    try:
        response = history.response()
        if history.reservation.request.context.role != ROLE_PLANNING:
            return ()
        if not isinstance(response, CommonRoleResponse) or not isinstance(history.reservation, FiveRoleCallReserved):
            return ()
        if response.payload is None:
            return ({
                "code": SAVED_PLANNING_INPUT_REQUIRED, "loc": ("payload",),
                "message": "The saved planning response has no structured final result.",
            },)
        try:
            bind_semantic_payload(response.payload, history.reservation.payload_scope)
        except ValueError:
            return ({
                "code": MODEL_ROLE_RESPONSE_INVALID, "loc": ("payload",),
                "message": "The saved planning response selects an unavailable source citation.",
            },)
    except InvalidJsonError as error:
        return ({
            "code": error.code, "loc": ("response",),
            "message": "The saved model response is not valid JSON.",
        },)
    except ValidationError as error:
        return tuple(
            {"code": problem["code"], "loc": (*item["loc"], *problem["loc"]),
             "message": "The saved model response did not pass the output contract."}
            for item in error.errors(include_input=False)
            for problem in item.get("ctx", {}).get("violations", ()) or (
                {"code": MODEL_ROLE_RESPONSE_INVALID, "loc": ()},
            )
        )
    except PersistenceError as error:
        observed = history.result
        if (error.code == ROLE_HISTORY_INVALID and observed is not None
            and observed.result.status == CALL_COMPLETED and not observed.result.tool_requests):
            return ({
                "code": MODEL_ROLE_RESPONSE_INVALID, "loc": ("response",),
                "message": "The saved response differs from its assigned role or allowed response fields.",
            },)
        return ()
    except ValueError:
        return ()
    return ()


def _saved_proposal_problems(history: ToolEpisodeHistory) -> tuple[dict[str, object], ...]:
    """Expose an impossible pending proposal without rewriting its saved response."""
    if history.completion is not None or history.reservation is None or history.consumption is not None:
        return ()
    try:
        response = history.response()
    except (ArtifactRejectedError, PersistenceError, ValueError):
        return ()
    return tuple(
        {"code": UNSUPPORTED_TRANSITION_RULES, "loc": ("proposals", index, "delta", "change_rule"),
         "message": "The saved proposal names transition rules not installed in the state engine."}
        for index, proposal in enumerate(response.proposals)
        if proposal.delta.change_rule not in SUPPORTED_OPEN_INCIDENT_CHANGE_RULES
    )


def _saved_source_assessment_reason(history: ToolEpisodeHistory) -> str | None:
    for event in history.events:
        reservation = event.observation
        if not isinstance(reservation, FiveRoleCallReserved):
            continue
        for message in reservation.request.messages:
            if message.role != "user":
                continue
            try:
                document = strict_json_loads(message.content)
            except ValueError:
                continue
            if isinstance(document, dict) and isinstance(document.get("source_assessment"), dict):
                reason = document["source_assessment"].get("reason")
                return reason if isinstance(reason, str) else None
    return None



def _saved_source_tool_problems(history: ToolEpisodeHistory) -> tuple[dict[str, object], ...]:
    if history.completion is not None or not history.events:
        return ()
    observed = history.events[-1].observation
    if not isinstance(observed, SourceToolObserved) or observed.status == TOOL_CALL_SUCCEEDED:
        return ()
    return ({
        "code": observed.error_code,
        "loc": ("source_tool", observed.action_id),
        "message": "The saved source tool call failed before analysis completed.",
    },)

def _saved_call_problems(history: ToolEpisodeHistory) -> tuple[dict[str, object], ...]:
    if history.completion is not None or not history.events:
        return ()
    observed = history.events[-1].observation
    if not isinstance(observed, ToolCallObserved) or observed.result.error is None:
        return ()
    error = observed.result.error
    return ({
        "code": error.code, "loc": ("model_call", observed.result.call_id),
        "message": "The saved model call failed before analysis completed.",
        "provider_code": error.provider_code,
    },)


def _saved_measurement_display(history: ToolEpisodeHistory, answer: dict[str, object] | None) -> tuple[dict[str, object], ...]:
    for event in reversed(history.events):
        reservation = event.observation
        if not isinstance(reservation, FiveRoleCallReserved) or reservation.request.context.role != ROLE_PLANNING:
            continue
        if answer is None:
            # Resolve display metadata for the original draft without accepting it.
            saved = _saved_model_response(history, ROLE_PLANNING)
            if saved is None or not isinstance(saved.get("content"), str):
                return ()
            content = saved["content"]
            if not isinstance(content, str):
                return ()
            try:
                response = CommonRoleResponse.model_validate(strict_json_loads(content))
                if response.payload is None:
                    return ()
                answer = bind_semantic_payload(response.payload, reservation.payload_scope).model_dump(mode="json")
            except (ArtifactRejectedError, ValueError, TypeError):
                return ()
        return cited_measurement_groups(reservation.request.messages, reservation.request.context, answer)
    return ()


def _saved_operator_metadata(history: ToolEpisodeHistory) -> tuple[tuple[dict[str, str], ...], dict[str, str]]:
    for event in reversed(history.events):
        reservation = event.observation
        if isinstance(reservation, FiveRoleCallReserved) and reservation.request.context.role == ROLE_PLANNING:
            return operator_display_metadata(reservation.request.messages, reservation.request.context)
    return (), {}


def _fixed_attempt(history: ToolEpisodeHistory) -> BuildingAnalysisAttempt:
    completion = history.completion
    answer = None if completion is None else completion.acceptance.observation.output
    model_response = _saved_model_response(history, ROLE_PLANNING)
    payload_problems = (
        _saved_call_problems(history) + _saved_source_tool_problems(history)
        + _saved_proposal_problems(history) + _saved_payload_problems(history)
    )
    times, labels = _saved_operator_metadata(history)
    return BuildingAnalysisAttempt(
        operator_evidence_times=times, operator_labels=labels,
        configuration=B3,
        execution_id=history.execution.execution_id,
        incident_id=history.execution.initial_basis.incident_id,
        trace_id=history.execution.trace_id,
        started_from_state=history.execution.initial_basis.state_version,
        last_saved_state=history.basis.state_version,
        roles_started=len(history.admissions),
        model_calls=history.provider_calls,
        status="completed" if completion is not None else "failed" if payload_problems else "started" if history.events else "not_started",
        outcome=completion.acceptance.outcome if completion is not None else None,
        answer=answer.model_dump(mode="json") if answer is not None else None,
        model_response=model_response,
        operator_measurements=_saved_measurement_display(history, answer.model_dump(mode="json") if answer is not None else None),
        source_assessment_reason=_saved_source_assessment_reason(history),
        verification_response=_saved_model_response(history, ROLE_VERIFICATION),
        problems=payload_problems if completion is None else tuple(
            problem.model_dump(mode="json") for problem in completion.acceptance.violations
        ),
    )


def _adaptive_attempt(result: AdaptiveRunResult) -> BuildingAnalysisAttempt:
    header, history = result.run_status.execution, result.run_status.history
    completion = history.completion
    checked = completion.completed.acceptance if completion is not None else None
    saved_decision = result.assessed or result.policy
    state = saved_decision.state if saved_decision is not None else None
    status: AnalysisStatus
    if saved_decision is not None and saved_decision.disposition == DECISION_COMMITTED and state is not None:
        status = "completed"
    elif result.disposition in (B4_RESULT_FAILED, B4_RESULT_CANCELLED):
        status = result.disposition
    elif history.stopped:
        status = "workflow_stopped"
    else:
        status = "started" if history.events else "not_started"
    answer = checked.observation.output if checked is not None and result.assessed is not None and state else None
    return BuildingAnalysisAttempt(
        configuration=B4,
        execution_id=header.execution_id,
        incident_id=header.initial_basis.incident_id,
        trace_id=header.trace_id,
        started_from_state=header.initial_basis.state_version,
        last_saved_state=state.state_version if state is not None else history.basis.state_version,
        roles_started=sum(
            isinstance(event.observation, RouteAdmitted) and event.observation.child_execution_id is not None
            for event in history.events
        ),
        model_calls=history.provider_calls,
        status=status,
        outcome=result.disposition if history.stopped else None,
        answer=None if answer is None else answer.model_dump(mode="json"),
        problems=() if checked is None else tuple(problem.model_dump(mode="json") for problem in checked.violations),
    )


def _read_document(row: RowMapping) -> dict[str, object]:
    raw = checked_bytes(row["document"], row["storage_sha256"])
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise BuildingAnalysisError("The saved analysis record must be an object.")
    return document


def _read_record[T: BaseModel](document: dict[str, object], row: RowMapping, model: type[T]) -> T:
    result = model.model_validate(document)
    if write_model_json(result) != row["document"]:
        raise BuildingAnalysisError("A saved analysis record does not match its stored data.")
    return result


@asynccontextmanager
async def open_building_analysis(
    database_url: str, installation: BuildingAnalysisInstallation | None = None,
    source_assessments: SourceAssessmentStore | None = None,
) -> AsyncIterator[BuildingAnalysisService]:
    """Keep one database pool for the Building page and close it on shutdown."""
    store = PostgresStore.from_url(database_url)
    try:
        if source_assessments is None:
            source_assessments = BuildingSourceStore(store.engine)
        yield BuildingAnalysisService(store, installation, source_assessments)
    finally:
        await store.close()
