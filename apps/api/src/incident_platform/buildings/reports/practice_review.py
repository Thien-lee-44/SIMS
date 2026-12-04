"""Run a single-agent review of a saved Practice incident."""

from dataclasses import dataclass
from uuid import uuid4

from incident_platform.agents.role_ids import RoleId
from incident_platform.buildings.reports.incident_context import (
    ReportBuildingContext,
    ReviewSourceStatus,
    TimedReading,
    reading_source_state,
)
from incident_platform.buildings.reports.practice_intake import PRACTICE_INTAKE
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, RunOutcome
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_CONDITIONS,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.runs.case_workflow import run_single_agent_steps
from incident_platform.inference.model import (
    CALL_COMPLETED,
    GenerationSettings,
    InferenceRequest,
    InferenceResult,
    ModelIdentity,
    PositiveInt,
    PromptReference,
    RunContext,
    messages_with_json_input,
)
from incident_platform.inference.port import InferencePort
from incident_platform.output.model import StructuredOutput
from incident_platform.output.operator_response import operator_response_instructions
from incident_platform.output.validator import OutputContext, validate_structured_output
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.building_observations import BuildingObservationStore
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.evidence_session import state_reasoning_input

BUILDING_CONTEXT_FIELD = "report_building_context"
BUILDING_SOURCE_AT_REVIEW = "building_source_at_review"
_PROMPT = PromptReference(prompt_id="practice_review", instruction_set="practice_handoff")
_INSTRUCTIONS = (
    "Prepare an operator handoff for this practice incident. Use the incident reports and any "
    "building readings saved for the last report. The source status at review can differ from its "
    "status when those readings were saved. Treat old or unknown readings as uncertain. If equipment "
    "is listed outside the reported rooms, ask the operator to check the location. Report the fan "
    "setting as an input. Describe what the reports say and ask the operator what to check next. "
    "Cite a supplied report for each claim. Return a human_handoff with proposed_actions empty."
)


class PracticeReviewError(ValueError):
    """The saved case or the model reply could not be checked for review."""


@dataclass(frozen=True, slots=True)
class PracticeReview:
    basis: StateBinding
    report_id: str
    digital_twin: DigitalTwinCondition
    request: InferenceRequest
    call: InferenceResult
    draft_handoff: StructuredOutput
    saved_readings: tuple[TimedReading, ...]
    source_at_review: ReviewSourceStatus | None


class _ReviewSteps:
    def __init__(
        self, store: PostgresStore, port: InferencePort, request: InferenceRequest,
        basis: StateBinding, report_ids: frozenset[str],
    ) -> None:
        self._store = store
        self._port = port
        self._basis = basis
        self._request = request
        self._report_ids = report_ids
        self.call: InferenceResult | None = None
        self.draft_handoff: StructuredOutput | None = None

    async def reason(self, role_id: RoleId | None) -> None:
        if role_id is not None:
            raise PracticeReviewError("Practice review uses one agent.")
        self.call = await self._port.invoke(self._request)

    async def verify(self) -> None:
        call = self.call
        if call is None or call.status != CALL_COMPLETED or call.completion_text is None:
            raise PracticeReviewError("The model did not return a practice handoff.")
        check = validate_structured_output(call.completion_text, OutputContext(
            run_id=self._basis.run_id,
            incident_id=self._basis.incident_id,
            state_version=self._basis.state_version,
            delivered_evidence_ids=self._report_ids,
            max_raw_output_chars=self._port.limits.max_output_chars,
        ))
        handoff = check.output
        if handoff is None or handoff.recommended_decision != HUMAN_HANDOFF or handoff.proposed_actions:
            raise PracticeReviewError("The reply must be a valid handoff for the supplied reports.")
        if any(not claim.evidence_refs for claim in handoff.assessment.claims):
            raise PracticeReviewError("Each draft claim must cite a supplied report.")
        current = await self._store.current_state(self._basis.run_id, self._basis.incident_id)
        if current is None or bind_incident_state(current) != self._basis:
            raise PracticeReviewError("The incident changed. Start a review of the current reports.")
        self.draft_handoff = handoff

    async def finish_decision(self, *, policy_stop: bool = False) -> RunOutcome:
        if policy_stop or self.draft_handoff is None:
            raise PracticeReviewError("The practice handoff has not been checked.")
        return HUMAN_HANDOFF


async def review_practice_incident(
    store: PostgresStore, port: InferencePort, incident_id: str, *,
    digital_twin: DigitalTwinCondition, model: ModelIdentity, settings: GenerationSettings,
    timeout_ms: PositiveInt,
) -> PracticeReview:
    """Review the saved state at the report scope chosen by intake."""
    if digital_twin not in DIGITAL_TWIN_CONDITIONS:
        raise PracticeReviewError("Choose whether to include Digital Twin readings.")
    state = await store.current_state(incident_id, incident_id)
    if state is None or state.routing_metadata.rule_set != PRACTICE_INTAKE or not state.evidence_refs:
        raise PracticeReviewError("Choose a saved practice incident with reports.")
    basis = bind_incident_state(state)
    report_ids = tuple(ref.evidence_id for ref in state.evidence_refs)
    reports = await store.evidence_many(incident_id, report_ids)
    if any(report is None for report in reports):
        raise PracticeReviewError("A saved report is missing.")
    accepted = sorted((report for report in reports if report is not None), key=lambda report: report.delivery.sequence)
    last_report = accepted[-1].record
    material = state_reasoning_input(state, (item.record for item in accepted))
    saved_readings: tuple[TimedReading, ...] = ()
    source_at_review = None
    if digital_twin == DIGITAL_TWIN_ON:
        readings = BuildingObservationStore(store.engine)
        document = await readings.read_context(incident_id, last_report.evidence_id)
        if document is None:
            raise PracticeReviewError("The last report has no saved Digital Twin readings.")
        building = ReportBuildingContext.model_validate(document)
        if building.report_received_at != last_report.received_at:
            raise PracticeReviewError("The building readings belong to a different report.")
        checked_at, last_received, end = await readings.source_status(building.run.run_id)
        source_at_review = ReviewSourceStatus(
            checked_at=checked_at.isoformat(), end=end,
            state=reading_source_state(checked_at, last_received, end, building.run.collect_every_seconds),
        )
        material[BUILDING_CONTEXT_FIELD] = building.model_dump(mode="json")
        material[BUILDING_SOURCE_AT_REVIEW] = source_at_review.model_dump(mode="json")
        saved_readings = building.history
    material["output_schema"] = StructuredOutput.model_json_schema()
    request = InferenceRequest(
        call_id=f"review_{uuid4().hex}",
        context=RunContext(
            run_id=basis.run_id, incident_id=basis.incident_id,
            state_version=basis.state_version, trace_id=f"review_{uuid4().hex}", role=None,
        ),
        model=model, settings=settings, prompt=_PROMPT,
        messages=messages_with_json_input(operator_response_instructions(_INSTRUCTIONS, material=material), material), allowed_tools=(), timeout_ms=timeout_ms,
    )
    flow = _ReviewSteps(store, port, request, basis, frozenset(report_ids))
    await run_single_agent_steps(flow)
    assert flow.call is not None and flow.draft_handoff is not None
    return PracticeReview(
        basis, last_report.evidence_id, digital_twin, request, flow.call, flow.draft_handoff,
        saved_readings, source_at_review,
    )
