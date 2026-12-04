"""Save and check run records with their original sources and measurements.

Reading an archive checks stored facts. Recovery also needs the records held by
the original source, State, role, and final decision services.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, Self, cast, get_args

from pydantic import BaseModel, model_validator

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.baselines import B1, B4
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.incident_reply import POLICY_HANDOFF
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.raw_context import RawDtContext
from incident_platform.experiments.inputs.input_hashes import (
    hash_event_sequence,
    validate_planned_replay_timestamps,
)
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedNativePlan,
    ObservedNativeRun,
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    SelectedB4Run,
    check_run_settings_hashes,
    load_observed_config,
    parse_observed_run,
    role_source_usage_guidance,
)
from incident_platform.experiments.runs.call_history import ModelCallRecord
from incident_platform.experiments.runs.check_attempt_output import (
    ObservedAcceptanceObservation,
)
from incident_platform.experiments.runs.evidence_attempt import effective_seed, seed_support
from incident_platform.experiments.sources.source_reads import CaseSourceRead
from incident_platform.experiments.storage.batch_export import MANIFEST_PATH
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
from incident_platform.experiments.storage.publish_files import (
    list_archive_files,
    publish_inspected_files,
    require_empty_archive,
    save_checked_final_result,
)
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    RUN_UNRESOLVED,
    SAVED_RUN_STRUCTURE,
    STATE_SAVE_UNCONFIRMED,
    ArtifactEntry,
    ArtifactPath,
    CostMeasurement,
    MissingRun,
    RunUsage,
    SavedRunStructure,
    Sha256Hex,
    path_safe_id,
)
from incident_platform.experiments.storage.tool_run_usage import total_common_usage
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_MEASUREMENTS_MISSING,
    CALL_RESULTS_MISSING,
    Measurement,
    NonNegativeInt,
)
from incident_platform.output.check_source_claims import (
    verifier_prompt_for,
    verifier_system_message,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.persistence.roles.source_output_check_records import (
    ObservedAcceptanceRecord,
    observed_acceptance_record,
)
from incident_platform.scenario.loader import dump_scenario
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.sop.location_models import RawCaseSopEvaluation, StateCaseSopEvaluation
from incident_platform.state.binding import StateBinding
from incident_platform.tools.model import (
    TOOL_CALL_CANCELLED,
    TOOL_CALL_SUCCEEDED,
    CancelledToolExecution,
    ToolExecution,
)
from incident_platform.tools.source_contracts import CaseSourceToolObservation
from incident_platform.tracing.errors import ACTION_CANCELLED_CODE
from incident_platform.tracing.inference import _observation, _request_observation
from incident_platform.tracing.model import (
    AvailableInput,
    CampaignTrace,
    FinishedEvent,
    LlmOperation,
    StartedEvent,
    ToolOperation,
    ToolResult,
)

COMPARISON_RESULT = "comparison-run"


def _scenario_documents(original: object, document: object) -> object:
    """Keep fields left out of the scenario absent. Keep defaults in other records.

    The caller first validates all original attributes through FullRecord. Only
    typed scenarios use their existing exact writer; explicit nulls in input
    documents are never repaired or removed.
    """
    if isinstance(original, ScenarioDefinition):
        return dump_scenario(original)
    if isinstance(document, dict):
        source = original.__dict__ if isinstance(original, BaseModel) else original
        if isinstance(source, Mapping):
            return {key: _scenario_documents(source[key], child)
                    for key, child in document.items()}
    if isinstance(original, (list, tuple)) and isinstance(document, (list, tuple)):
        children = [_scenario_documents(source, child)
                    for source, child in zip(original, document, strict=True)]
        return tuple(children) if isinstance(document, tuple) else children
    return document


class _ScenarioRecord(FullRecord):
    @model_validator(mode="before")
    @classmethod
    def _original_attributes(cls, value: object) -> object:
        try:
            detached = copy_source_values(value)
        except SourceCopyError as exc:
            raise_violations(exc.violations)
        except AttributeError:
            raise_violations(
                [ContractViolation(INVALID_JSON_VALUE, (), "source model metadata is unreadable")]
            )
        return _scenario_documents(value, detached)


def _wire(value: FullRecord) -> bytes:
    # Keep the public records' full/default/null serialization unchanged.
    copy_source_values(value)
    document = _scenario_documents(value, value.model_dump(mode="json"))
    return write_stable_json(document)


class ObservedToolRecord(FullRecord):
    action_id: StableId
    status: Literal["succeeded", "rejected", "error", "timeout", "cancelled"]
    result: CaseSourceToolObservation | None
    error_code: str | None
    handler_invoked: bool

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        if self.status == TOOL_CALL_SUCCEEDED:
            if self.result is None or self.error_code is not None or not self.handler_invoked:
                raise ValueError("successful observed tool requires its original invoked result")
        elif self.result is not None or (self.status != TOOL_CALL_CANCELLED and self.error_code is None):
            raise ValueError("failed observed tool cannot contain a successful result")
        if self.status == TOOL_CALL_CANCELLED and self.error_code != ACTION_CANCELLED_CODE:
            raise ValueError("The tool result must keep the original cancellation code.")
        return self

    def restored(self) -> ToolExecution | CancelledToolExecution:
        if self.status == TOOL_CALL_CANCELLED:
            return CancelledToolExecution(self.action_id, self.handler_invoked)
        return ToolExecution(self.action_id, self.status, self.result, self.error_code, self.handler_invoked)


ComparisonRunDetailsKind = Literal["comparison_run_details"]
COMPARISON_RUN_DETAILS: Final = get_args(ComparisonRunDetailsKind)[0]


class ObservedExecutionRecord(FullRecord):
    schema_id: ComparisonRunDetailsKind
    run_id: StableId
    incident_id: StableId
    call_prefix: tuple[ModelCallRecord, ...]
    tools: tuple[ObservedToolRecord, ...]
    source_receipts: tuple[CaseSourceRead, ...]
    planning_call_id: StableId | None
    verifier_call_id: StableId | None
    candidate: ObservedStructuredOutput | None
    acceptance: ObservedAcceptanceRecord | None

    @model_validator(mode="after")
    def _originals(self) -> Self:
        calls = {call_record.request.call_id: call_record for call_record in self.call_prefix}
        if len(calls) != len(self.call_prefix):
            raise ValueError("observed original call identity repeats")
        for call_record in self.call_prefix:
            if (call_record.request.context.run_id, call_record.request.context.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("observed call belongs to another run/incident")
        for values in (tuple(tool.action_id for tool in self.tools), tuple(receipt.receipt_id for receipt in self.source_receipts)):
            if len(set(values)) != len(values):
                raise ValueError("a tool call or source read ID is repeated")
        if (self.candidate is None) != (self.planning_call_id is None):
            raise ValueError("observed candidate requires its original planning call")
        if self.acceptance is None and (self.candidate is not None or self.verifier_call_id is not None):
            raise ValueError("finalized observed candidate metadata requires its original acceptance observation")
        if self.candidate is not None:
            planning = calls.get(self.planning_call_id or "")
            if planning is None or planning.result is None or planning.result.tool_requests or planning.result.completion_text is None:
                raise ValueError("observed planning call is unavailable")
            from incident_platform.output.planning_evidence import read_planning_candidate

            expected = self.acceptance.context.evidence_sources if self.acceptance is not None else None
            if read_planning_candidate(
                planning.result.completion_text, request=planning.request, received_evidence=expected,
            ) != self.candidate:
                raise ValueError("observed candidate differs from original model completion")
        if self.acceptance is not None:
            if self.candidate is None or (self.acceptance.run_id, self.acceptance.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("observed acceptance differs from original candidate/run")
            if self.acceptance.result.output is not None and self.acceptance.result.output != self.candidate:
                raise ValueError("observed accepted output differs from original candidate")
            if self.acceptance.result.verification is not None and self.verifier_call_id is None:
                raise ValueError("observed verification requires its original call")
        if self.verifier_call_id is not None and self.verifier_call_id not in calls:
            raise ValueError("observed verifier call is unavailable")
        for receipt in self.source_receipts:
            if (receipt.context.run_id, receipt.context.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("the source read belongs to another run or incident")
        return self


@dataclass(frozen=True)
class ObservedNativeAttempt:
    record: ObservedNativeRun | SelectedB4Run
    scenario: ScenarioDefinition
    action_trace: CampaignTrace
    ingestion_trace: CampaignTrace
    calls: tuple[ModelCallRecord, ...]
    tools: tuple[ToolExecution | CancelledToolExecution, ...]
    source_receipts: tuple[CaseSourceRead, ...]
    acceptance: ObservedAcceptanceObservation | None
    inputs: dict[str, bytes]
    role_history_files: dict[str, bytes]
    decision_files: dict[str, bytes]
    auxiliary_traces: tuple[CampaignTrace, ...] = ()

    @property
    def execution(self) -> ObservedExecutionRecord:
        accepted = self.acceptance
        return ObservedExecutionRecord(
            schema_id=COMPARISON_RUN_DETAILS, run_id=self.record.run_id,
            incident_id=self.record.incident_id, call_prefix=self.calls,
            tools=tuple(ObservedToolRecord(action_id=tool.action_id, status=tool.status,
                                           result=cast(CaseSourceToolObservation | None, tool.result),
                                           error_code=tool.error_code, handler_invoked=tool.handler_invoked)
                        for tool in self.tools),
            source_receipts=self.source_receipts,
            planning_call_id=accepted.planning_call_id if accepted else None,
            verifier_call_id=accepted.verifier_call_id if accepted else None,
            candidate=accepted.candidate if accepted else None,
            acceptance=observed_acceptance_record(accepted.context, accepted.result) if accepted else None,
        )


class _ObservedAttemptArtifacts(_ScenarioRecord):
    scenario: ScenarioDefinition
    action_trace: CampaignTrace
    ingestion_trace: CampaignTrace
    auxiliary_traces: tuple[CampaignTrace, ...]
    execution: ObservedExecutionRecord
    inputs: dict[str, str]
    role_history_files: dict[str, str]
    decision_files: dict[str, str]

    def _restore(self, record: ObservedNativeRun | SelectedB4Run) -> ObservedNativeAttempt:
        value = self.execution
        acceptance = value.acceptance
        observation = None
        if acceptance is not None:
            assert value.planning_call_id is not None and value.candidate is not None
            observation = ObservedAcceptanceObservation(value.planning_call_id, value.verifier_call_id,
                value.candidate, acceptance.context, acceptance.result.restored())
        return ObservedNativeAttempt(record, self.scenario, self.action_trace, self.ingestion_trace,
            value.call_prefix, tuple(tool.restored() for tool in value.tools), value.source_receipts,
            observation, {key: raw.encode() for key, raw in self.inputs.items()},
            {key: raw.encode() for key, raw in self.role_history_files.items()},
            {key: raw.encode() for key, raw in self.decision_files.items()}, self.auxiliary_traces)


ComparisonAttemptKind = Literal["comparison_attempt"]
COMPARISON_ATTEMPT: Final = get_args(ComparisonAttemptKind)[0]


class SavedComparisonAttempt(_ObservedAttemptArtifacts):
    schema_id: ComparisonAttemptKind
    record: ObservedNativeRun

    @model_validator(mode="after")
    def _identity(self) -> Self:
        if (self.execution.run_id, self.execution.incident_id) != (self.record.run_id, self.record.incident_id):
            raise ValueError("observed original execution differs from saved run identity")
        return self

    def restored(self) -> ObservedNativeAttempt:
        return self._restore(self.record)


class SelectedB4AttemptPayload(_ObservedAttemptArtifacts):
    """Checked result for a selected B4 run."""

    record: SelectedB4Run

    @model_validator(mode="after")
    def _identity(self) -> Self:
        if (self.execution.run_id, self.execution.incident_id) != (self.record.run_id, self.record.incident_id):
            raise ValueError("selected B4 execution differs from saved run identity")
        return self


    def restored(self) -> ObservedNativeAttempt:
        return self._restore(self.record)

class UnfinishedCaseAttempt(_ScenarioRecord):
    reservation: ReservedAttempt
    incident_id: StableId
    ingestion_trace_id: StableId
    execution_id: StableId | None
    started_at: UtcTimestamp
    scenario: ScenarioDefinition
    stage: Literal["reserved", "ingestion", "reasoning", "verification", "finishing", "publication", "unresolved"]
    initial_saved_state_id: StableId | None
    current_basis: StateBinding | None
    execution: ObservedExecutionRecord | None
    action_trace: CampaignTrace | None
    ingestion_trace: CampaignTrace | None
    inputs: dict[str, str]
    role_history_files: dict[str, str]
    decision_files: dict[str, str]
    completed_attempt: SavedComparisonAttempt | None

    @model_validator(mode="after")
    def _original_scope(self) -> Self:
        if self.reservation.trace_id == self.ingestion_trace_id:
            raise ValueError("The unfinished attempt needs separate ingestion and action traces.")
        for trace, trace_id in ((self.action_trace, self.reservation.trace_id),
                                (self.ingestion_trace, self.ingestion_trace_id)):
            if trace is not None and (trace.run_id, trace.trace_id, trace.incident_id, trace.config.config_id) != (
                self.reservation.run_id, trace_id, self.incident_id, self.reservation.config_id,
            ):
                raise ValueError("The trace does not match the reserved attempt.")
        if self.current_basis is not None and (self.current_basis.run_id, self.current_basis.incident_id) != (
            self.reservation.run_id, self.incident_id,
        ):
            raise ValueError("The current state belongs to a different attempt.")
        if self.completed_attempt is not None and self.stage != "publication":
            raise ValueError("A finished result belongs to the step that saves it.")
        return self


ComparisonArchiveSchema = Literal["comparison_archive"]
COMPARISON_ARCHIVE_SCHEMA: Final = get_args(ComparisonArchiveSchema)[0]


class ObservedArchiveManifest(_ScenarioRecord):
    schema_id: ComparisonArchiveSchema
    export_id: StableId
    created_at: UtcTimestamp
    plan: ObservedNativePlan
    checkpoint_sequence: NonNegativeInt
    parent_manifest_sha256: Sha256Hex | None
    in_flight: UnfinishedCaseAttempt | None
    planned_run_count: NonNegativeInt
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    total_attempt_usage: RunUsage
    inspection: SavedRunStructure

    @model_validator(mode="after")
    def _inventory(self) -> Self:
        if (self.checkpoint_sequence == 0) != (self.parent_manifest_sha256 is None):
            raise ValueError("observed checkpoint sequence requires its original parent digest")
        if self.planned_run_count != len(self.plan.configs) or len(self.config_refs) != self.planned_run_count:
            raise ValueError("observed manifest differs from original planned cells")
        for values in (self.config_refs, self.runs, tuple(item.path for item in self.artifact_index)):
            if len({value.casefold() for value in values}) != len(values):
                raise ValueError("observed archive path inventory cannot repeat")
        return self


@dataclass(frozen=True)
class InspectedObservedArchive:
    manifest: ObservedArchiveManifest
    attempts: tuple[ObservedNativeAttempt, ...]
    content: dict[str, bytes]
    final_record: bytes | None = None

    @property
    def file_bytes(self) -> dict[str, bytes]:
        if self.final_record is None:
            return self.content
        return {**self.content, FINAL_RESULT_NAME: self.final_record}


SourceLoader = Callable[[ObservedNativeConfig], ScenarioDefinition]
CheckSavedAttempt = Callable[[ObservedNativeConfig, ObservedNativeAttempt], Awaitable[None]]


def observed_usage(calls: tuple[ModelCallRecord, ...], tools: tuple[ToolExecution | CancelledToolExecution, ...]) -> RunUsage:
    complete = all(call_record.result is not None for call_record in calls)
    actual = tuple(call_record.result for call_record in calls if call_record.result is not None)

    def total(field: str) -> Measurement:
        values = tuple(getattr(result.usage, field) for result in actual)
        if not complete or any(value.value is None for value in values):
            return Measurement.unavailable(CALL_MEASUREMENTS_MISSING)
        return Measurement.reported(sum(value.value for value in values))

    return RunUsage(agent_calls=Measurement.reported(len(calls)),
        llm_calls=(Measurement.reported(sum(result.adapter_invoked for result in actual)) if complete
                   else Measurement.unavailable(CALL_RESULTS_MISSING)),
        tool_calls=Measurement.reported(len(tools)), retrieval_calls=Measurement.reported(sum(tool.handler_invoked for tool in tools)),
        input_tokens=total("input_tokens"), output_tokens=total("output_tokens"), provider_latency_ms=total("provider_latency_ms"),
        provider_cost=CostMeasurement.unavailable("the inference port reports no provider cost"))


def _check_attempt(config: ObservedNativeConfig, attempt: ObservedNativeAttempt, original: ScenarioDefinition) -> None:
    _check_recorded_attempt(config, attempt, original, parse_observed_run(attempt.record))


def _check_selected_b4(
    config: ObservedNativeConfig, attempt: ObservedNativeAttempt, original: ScenarioDefinition,
) -> None:
    record = SelectedB4Run.model_validate(copy_source_values(attempt.record))
    _check_recorded_attempt(config, attempt, original, record)


def _check_recorded_attempt(
    config: ObservedNativeConfig, attempt: ObservedNativeAttempt, original: ScenarioDefinition,
    record: ObservedNativeRun | SelectedB4Run,
) -> None:
    for name in ("config_id", "config_hash", "comparison_inputs_hash", "suite_id", "batch_id",
                 "configuration", "dt_condition", "repetition_index"):
        if getattr(record, name) != getattr(config, name):
            raise ValueError("the run does not match the checked settings")
    for name in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(record, name) != getattr(original, name) or getattr(config.scenario, name) != getattr(original, name):
            raise ValueError("observed scenario selection differs from independent source")
    if attempt.scenario != original or config.scenario.event_sequence_identity != hash_event_sequence(original):
        raise ValueError("observed attempt differs from actual original event sequence")
    validate_planned_replay_timestamps(config.common_factors.replay, original)
    execution = attempt.execution
    last = attempt.calls[-1].result if attempt.calls else None
    if (record.seed, record.seed_support) != (effective_seed(last), seed_support(last)):
        raise ValueError("observed effective seed differs from original final call observation")
    if record.seed is not None and record.seed != config.randomness.requested_seed:
        raise ValueError("the model seed differs from the requested seed")
    if record.usage != observed_usage(attempt.calls, attempt.tools):
        raise ValueError("recorded usage does not match the model calls made")
    traces = (attempt.action_trace, *attempt.auxiliary_traces)
    all_traces = (*traces, attempt.ingestion_trace)
    if (attempt.action_trace.trace_id, attempt.ingestion_trace.trace_id) != (record.trace_id, record.ingestion_trace_id):
        raise ValueError("observed trace selection differs from original record")
    if len({trace.trace_id for trace in all_traces}) != len(all_traces):
        raise ValueError("observed original trace identities repeat")
    for trace in all_traces:
        CampaignTrace.model_validate(trace)
        if ((trace.run_id, trace.incident_id, trace.config.config_id, trace.config.config_hash)
                != (record.run_id, record.incident_id, config.config_id, config.config_hash)):
            raise ValueError("observed trace differs from original run/configuration")
    action_ids = [event.action_id for trace in all_traces for event in trace.events if isinstance(event, StartedEvent)]
    if len(set(action_ids)) != len(action_ids):
        raise ValueError("observed action identity repeats across original traces")
    starts = [event for trace in traces for event in trace.events
              if isinstance(event, StartedEvent) and isinstance(event.details.operation, LlmOperation)]
    finishes = {event.action_id: event for trace in traces for event in trace.events if isinstance(event, FinishedEvent)}
    if len(starts) != len(attempt.calls):
        raise ValueError("observed trace and original call inventory differ")
    by_call: dict[str, StartedEvent] = {}
    for event in starts:
        operation = event.details.operation
        assert isinstance(operation, LlmOperation)
        call_id = getattr(operation.request, "call_id", None)
        if call_id is not None:
            if call_id in by_call:
                raise ValueError("observed inference call has repeated original trace starts")
            by_call[call_id] = event
    for call_record in attempt.calls:
        resources = config.common_factors.resources
        request = call_record.request
        if (request.model, request.settings, request.timeout_ms) != (resources.model, resources.settings, resources.timeout_ms):
            raise ValueError("the saved call changed the required model, settings or time limit")
        specific = config.configuration_specific
        if len(request.messages) != 2 or tuple(message.role for message in request.messages) != ("system", "user"):
            raise ValueError("the saved request does not match the two planned messages")
        from incident_platform.output.planning_evidence import (
            planning_evidence_handles_enabled,
            planning_request_uses_handles,
        )

        if planning_request_uses_handles(request) != planning_evidence_handles_enabled(
            config.configuration, config.suite_id, request.context.role,
        ):
            raise ValueError("the planner evidence differs from the selected case data")
        if request.context.role == ROLE_VERIFICATION:
            profile = config.common_factors.verifier
            if (request.prompt != verifier_prompt_for(profile) or request.allowed_tools
                or request.messages[0].content != verifier_system_message(profile)):
                raise ValueError("the saved verifier request differs from its required inputs")
        elif isinstance(specific, ObservedSingleConfiguration):
            if (request.prompt != specific.prompt or request.context.role is not None
                    or request.allowed_tools != tuple(tool.declaration for tool in resources.tools)
                    or request.messages[0].content != specific.instructions):
                raise ValueError("original observed single-agent prompt/role differs")
        elif isinstance(specific, ObservedRoleConfiguration):
            role = next((role for role in specific.roles if role.role_id == request.context.role), None)
            if (role is None or request.prompt != role.prompt or request.allowed_tools != role.allowed_tools
                    or request.messages[0].content != role.instructions):
                raise ValueError("the saved role prompt or tools do not match the plan")
        guidance = role_source_usage_guidance(config, request.context.role)
        if guidance is not None:
            material = strict_json_loads(request.messages[1].content)
            if not isinstance(material, dict) or material.get("source_usage_guidance") != guidance:
                raise ValueError("the saved role request changed the planned source instructions")
        started = by_call.get(call_record.request.call_id)
        if (started is None or not isinstance(started.details.operation, LlmOperation)
                or started.details.operation.request != _request_observation(call_record.request, call_record.scope)):
            raise ValueError("observed inference trace differs from original request")
        if started.actor != call_record.scope.actor or started.basis != call_record.scope.basis:
            raise ValueError("observed inference trace scope differs from original request")
        if attempt.inputs.get(call_record.request.call_id + ":inference_request") != write_stable_json(call_record.request.model_dump(mode="json")):
            raise ValueError("observed original inference request bytes are missing or changed")
        finished = finishes.get(started.action_id)
        if call_record.result is None:
            if finished is not None:
                raise ValueError("unobserved call acquired a fabricated finished trace")
        else:
            observed = _observation(call_record.result, call_record.request, _request_observation(call_record.request, call_record.scope))
            if finished is None or (finished.details.status, finished.details.result, finished.details.issues) != (observed.status, observed.result, observed.issues):
                raise ValueError("observed inference trace differs from original result")
    if config.uses_paired_source_budget and len(attempt.tools) > config.source_tool_attempt_limit:
        raise ValueError("the source calls exceeded the run limit")
    _check_tools(attempt, traces)
    selectors = config.common_factors.resources.source_profile
    for tool in attempt.tools:
        if tool.status == TOOL_CALL_SUCCEEDED and sum(
            receipt.observation == tool.result for receipt in attempt.source_receipts
        ) != 1:
            raise ValueError("the successful source call needs one original read record")
    for receipt in attempt.source_receipts:
        if (receipt.case_id, receipt.source_profile_sha256, receipt.dt_mode) != (
            original.scenario_instance_id, config.common_factors.source_profile_sha256, config.dt_condition,
        ) or receipt.context.trace_id not in {trace.trace_id for trace in traces}:
            raise ValueError("the source read does not match the case, source settings or trace")
        artifact = receipt.observation.artifact
        if isinstance(artifact, RawCaseSopEvaluation | StateCaseSopEvaluation):
            sop = next((item for item in selectors.sop if item.resource_id == receipt.observation.resource_id), None)
            if sop is None or (artifact.selection.sop, artifact.selection.step_ids) != (sop.sop, sop.step_ids):
                raise ValueError("the SOP read does not match the chosen source file")
        else:
            dt = next((item for item in selectors.digital_twin if item.resource_id == receipt.observation.resource_id), None)
            query = artifact.request.query if isinstance(artifact, RawDtContext) else artifact.query.to_graph_query()
            if dt is None or query != dt.query:
                raise ValueError("the Digital Twin read does not match the chosen source file")
    if record.final_outcome == POLICY_HANDOFF:
        from incident_platform.persistence.roles.source_run_completion import (
            SourceRunCompletionPreparation,
        )

        preparation = SourceRunCompletionPreparation.model_validate(strict_json_loads(
            attempt.decision_files["decision/preparation.json"],
        ))
        if (record.configuration != B4 or preparation.assessment.policy_stop is None
                or preparation.command_id != record.decision_command_id):
            raise ValueError("policy handoff requires the original record that prepared the policy handoff")
        # Keep the earlier acceptance as evidence. Only the actual policy
        # assessment commits the handoff; the verifier checks the original database row.
    elif record.execution_status == RUN_COMPLETED and (
        execution.acceptance is None
        or record.final_outcome != execution.acceptance.result.outcome
    ):
        raise ValueError("completed observed result differs from original acceptance")
    if execution.acceptance is not None and record.acceptance_basis != execution.acceptance.context.basis:
        raise ValueError("observed acceptance basis differs from original record")
    if record.configuration == B1 and (attempt.role_history_files or attempt.decision_files):
        raise ValueError("B1 reads reports directly and cannot include saved incident state or decision history.")
    if record.execution_status == RUN_COMPLETED and record.configuration != B1 and not attempt.role_history_files:
        raise ValueError("A completed state run needs the original role history files.")


def _check_tools(attempt: ObservedNativeAttempt, traces: tuple[CampaignTrace, ...]) -> None:
    starts = [event for trace in traces for event in trace.events
              if isinstance(event, StartedEvent) and isinstance(event.details.operation, ToolOperation)]
    finishes = {event.action_id: event for trace in traces for event in trace.events if isinstance(event, FinishedEvent)}
    tools = {tool.action_id: tool for tool in attempt.tools}
    if len(tools) != len(attempt.tools) or set(tools) != {event.action_id for event in starts}:
        raise ValueError("observed tool trace differs from exact original execution inventory")
    calls = {call_record.request.call_id: call_record for call_record in attempt.calls}
    linked: set[tuple[str, int]] = set()
    for started in starts:
        operation = started.details.operation
        assert isinstance(operation, ToolOperation)
        call_id, ordinal = operation.requesting_call_id, operation.request_ordinal
        call_record = calls.get(call_id) if call_id is not None else None
        if (call_record is None or call_record.result is None or call_record.result.status != CALL_COMPLETED
                or ordinal is None or not 0 <= ordinal < len(call_record.result.tool_requests)):
            raise ValueError("observed tool lacks its original requesting inference result")
        key = (call_record.request.call_id, ordinal)
        if key in linked:
            raise ValueError("observed model tool request was dispatched more than once")
        linked.add(key)
        request = call_record.result.tool_requests[ordinal]
        if (operation.tool != request.declaration
                or started.actor != call_record.scope.actor or started.basis != call_record.scope.basis):
            raise ValueError("observed tool request or original actor/basis differs")
        tool, finished = tools[started.action_id], finishes.get(started.action_id)
        if finished is None:
            if isinstance(tool, CancelledToolExecution):
                continue  # Original cancellation may have failed to finish its trace.
            raise ValueError("observed tool result lacks its original finished trace")
        if finished.details.status != tool.status:
            raise ValueError("observed tool status differs from original trace")
        if tool.status == TOOL_CALL_SUCCEEDED:
            result = finished.details.result
            if not isinstance(result, ToolResult) or not result.handler_invoked or not tool.handler_invoked:
                raise ValueError("observed successful tool lacks its original invocation")
            if not isinstance(result.output, AvailableInput) or tool.result is None:
                raise ValueError("observed successful tool lacks saved original output")
            reference = result.output.reference
            if attempt.inputs.get(reference.input_id + ":" + reference.representation) != write_stable_json(tool.result.model_dump(mode="json")):
                raise ValueError("observed tool output bytes differ from original trace result")
        else:
            code = ACTION_CANCELLED_CODE if isinstance(tool, CancelledToolExecution) else tool.error_code
            if tuple(item.code for item in finished.details.issues) != (code,):
                raise ValueError("observed tool failure differs from original error code")
            # Failed ToolOperation traces do not encode handler entry. The
            # required independent store check compares the saved actual
            # ToolExecution prefix; do not infer invocation from failure status.


def _inventory(plan: ObservedNativePlan, attempts: tuple[ObservedNativeAttempt, ...], unfinished_attempt: UnfinishedCaseAttempt | None) -> None:
    configs = {config.config_id: config for config in plan.configs}
    chains: dict[str, list[ObservedNativeAttempt]] = {}
    runs: set[str] = set()
    incidents: set[str] = set()
    for attempt in attempts:
        record = attempt.record
        if record.config_id not in configs or record.run_id.casefold() in runs or record.incident_id in incidents:
            raise ValueError("observed attempt config/run/incident inventory collides")
        runs.add(record.run_id.casefold())
        incidents.add(record.incident_id)
        chain = chains.setdefault(record.config_id, [])
        policy = configs[record.config_id].common_factors.inference.retry
        if record.retry_of_run_id != (chain[-1].record.run_id if chain else None):
            raise ValueError("observed retry does not link its original previous attempt")
        if chain and (len(chain) >= policy.max_attempts or chain[-1].record.failure_class not in policy.retry_on
                      or chain[-1].record.execution_status == RUN_UNRESOLVED):
            raise ValueError("the retry exceeds the saved rules or the earlier attempt is still unresolved")
        chain.append(attempt)
    if unfinished_attempt is not None:
        reserved = unfinished_attempt.reservation
        if reserved.config_id not in configs or reserved.run_id.casefold() in runs or unfinished_attempt.incident_id in incidents:
            raise ValueError("The unfinished attempt does not match the saved run inventory.")
        chain = chains.get(reserved.config_id, [])
        policy = configs[reserved.config_id].common_factors.inference.retry
        if reserved.retry_of_run_id != (chain[-1].record.run_id if chain else None) or (chain and (
            len(chain) >= policy.max_attempts or chain[-1].record.failure_class not in policy.retry_on
            or chain[-1].record.execution_status == RUN_UNRESOLVED
        )):
            raise ValueError("The unfinished retry does not match the saved retry rules and outcomes.")
        if unfinished_attempt.execution is not None:
            if (unfinished_attempt.execution.run_id, unfinished_attempt.execution.incident_id) != (reserved.run_id, unfinished_attempt.incident_id):
                raise ValueError("The unfinished run does not match its reservation.")
            if reserved.usage != observed_usage(unfinished_attempt.execution.call_prefix, tuple(tool.restored() for tool in unfinished_attempt.execution.tools)):
                raise ValueError("The usage so far does not match the saved calls.")
        if unfinished_attempt.completed_attempt is not None:
            record = unfinished_attempt.completed_attempt.record
            if (record.run_id, record.config_id, record.trace_id, record.ingestion_trace_id,
                record.incident_id, record.retry_of_run_id) != (reserved.run_id, reserved.config_id,
                reserved.trace_id, unfinished_attempt.ingestion_trace_id, unfinished_attempt.incident_id, reserved.retry_of_run_id):
                raise ValueError("The completed result does not match the reservation.")
            if reserved.usage != record.usage:
                raise ValueError("The completed result reports different usage from the saved result.")


async def load_saved_run(directory: Path, *, expected_plan: ObservedNativePlan,
    source: SourceLoader, check_run_artifacts: CheckSavedAttempt,
) -> InspectedObservedArchive:
    """Check a saved run with its original sources and records."""
    return await _inspect_observed_archive(directory, expected_plan=expected_plan,
        source=source, check_run_artifacts=check_run_artifacts)


def _load_observed_archive_manifest(raw: bytes) -> ObservedArchiveManifest:
    return ObservedArchiveManifest.model_validate(strict_json_loads(raw))


async def _inspect_observed_archive(directory: Path, *, expected_plan: ObservedNativePlan,
    source: SourceLoader, check_run_artifacts: CheckSavedAttempt,
    authenticated_parent: InspectedObservedArchive | None = None,
    reverify_unresolved_parent: bool = False,
    checked_archive: InspectedObservedArchive | None = None,
) -> InspectedObservedArchive:
    names = list_archive_files(directory, expected_kind=COMPARISON_RESULT, expected_entry=MANIFEST_PATH)
    final_path = directory / FINAL_RESULT_NAME
    final_record = final_path.read_bytes() if final_path.is_file() else None
    checked = ObservedNativePlan.model_validate(expected_plan)
    if checked_archive is not None:
        # The receipt reader supplies the archive it checked.
        # Independently read every byte again before reusing its decoded values.
        content = checked_archive.content
        if names != set(content) or any((directory / name).read_bytes() != raw for name, raw in content.items()):
            raise ValueError("the archive differs from the original records")
        manifest = checked_archive.manifest
    else:
        content = {name: (directory / name).read_bytes() for name in names}
        manifest = _load_observed_archive_manifest(content["manifest.json"])
        hashes = {entry.path: entry.sha256 for entry in manifest.artifact_index}
        if set(hashes) != names - {"manifest.json"} or any(
            hash_bytes(content[name]) != digest for name, digest in hashes.items()
        ):
            raise ValueError("observed archive bytes differ from exact inventory")
    if manifest.plan != checked:
        raise ValueError("observed archive differs from independently supplied plan")
    def source_path(config: ObservedNativeConfig) -> str:
        return f"sources/{path_safe_id(config.config_id)}.json"

    def checked_source(config: ObservedNativeConfig) -> ScenarioDefinition:
        original = source(config)
        stored = ScenarioDefinition.model_validate(strict_json_loads(content[source_path(config)]))
        if stored != original or config.scenario.event_sequence_identity != hash_event_sequence(original):
            raise ValueError("observed archive scenario differs from independent original")
        return original

    if authenticated_parent is None:
        for config, path in zip(checked.configs, manifest.config_refs, strict=True):
            if load_observed_config(content[path]) != config:
                raise ValueError("observed archive config differs from independent plan")
            checked_source(config)
    else:
        # The producer already matched the current receipt and all current
        # archive bytes. No changed saved artifact may use this path.
        if manifest.config_refs != authenticated_parent.manifest.config_refs or any(
            path not in content or content[path] != authenticated_parent.content.get(path)
            for config, reference in zip(checked.configs, manifest.config_refs, strict=True)
            for path in (reference, source_path(config))
        ):
            raise ValueError("the result changed the verified settings or source bytes")
    current_source = checked_source if authenticated_parent is not None else source
    prior_runs = authenticated_parent.manifest.runs if authenticated_parent is not None else ()
    prior_attempts = authenticated_parent.attempts if authenticated_parent is not None else ()
    if authenticated_parent is not None and (
        manifest.runs[:len(prior_runs)] != prior_runs
        or any(content[path] != authenticated_parent.content[path] for path in prior_runs)
    ):
        raise ValueError("candidate changed previously authenticated attempt bytes")
    if checked_archive is not None:
        attempts = checked_archive.attempts
    else:
        attempts = prior_attempts + tuple(SavedComparisonAttempt.model_validate(
            strict_json_loads(content[path])).restored() for path in manifest.runs[len(prior_runs):])
        _inventory(checked, attempts, manifest.in_flight)
    configs = {config.config_id: config for config in checked.configs}
    for index, attempt in enumerate(attempts):
        if index < len(prior_attempts) and not (
            reverify_unresolved_parent and (
                attempt.record.execution_status == RUN_UNRESOLVED
                or attempt.record.state_commit_status == STATE_SAVE_UNCONFIRMED
            )
        ):
            continue
        config = configs[attempt.record.config_id]
        _check_attempt(config, attempt, current_source(config))
        await check_run_artifacts(config, attempt)
    unfinished_attempt = manifest.in_flight
    if unfinished_attempt is not None:
        config = configs[unfinished_attempt.reservation.config_id]
        original = current_source(config)
        if unfinished_attempt.scenario != original:
            raise ValueError("The unfinished attempt does not match the independently checked scenario.")
        if unfinished_attempt.completed_attempt is not None:
            completed = unfinished_attempt.completed_attempt.restored()
            _check_attempt(config, completed, original if authenticated_parent is not None else source(config))
            await check_run_artifacts(config, completed)
    done = {attempt.record.config_id for attempt in attempts}
    missing = tuple(MissingRun(config_id=config.config_id, reason="not-executed") for config in checked.configs if config.config_id not in done)
    if manifest.missing_or_unexecuted != missing:
        raise ValueError("observed manifest missing cells differ from original attempts")
    usage = tuple(attempt.record.usage for attempt in attempts) + ((manifest.in_flight.reservation.usage,) if manifest.in_flight else ())
    if manifest.total_attempt_usage != total_common_usage(usage):
        raise ValueError("observed manifest usage differs from original attempts/reservation")
    if final_record is not None:
        _check_finished_attempts(checked, attempts, unfinished_attempt)
    saved_files = InspectedObservedArchive(manifest, attempts, content, final_record)
    if (
        list_archive_files(directory) != saved_files.file_bytes.keys()
        or any((directory / name).read_bytes() != raw for name, raw in saved_files.file_bytes.items())
    ):
        raise ValueError("observed archive changed during independent inspection")
    return saved_files


def _check_finished_attempts(
    plan: ObservedNativePlan, attempts: tuple[ObservedNativeAttempt, ...],
    unfinished_attempt: UnfinishedCaseAttempt | None,
) -> None:
    if unfinished_attempt is not None:
        raise ValueError("a final comparison cannot have an open attempt")
    counts: dict[str, int] = {}
    latest = {}
    for attempt in attempts:
        record = attempt.record
        counts[record.config_id] = counts.get(record.config_id, 0) + 1
        latest[record.config_id] = record
    for config in plan.configs:
        last = latest.get(config.config_id)
        if last is None or last.execution_status == RUN_UNRESOLVED or last.state_commit_status == STATE_SAVE_UNCONFIRMED:
            raise ValueError("a final comparison requires a settled attempt for each planned run")
        retry = config.common_factors.inference.retry
        if counts[config.config_id] < retry.max_attempts and last.failure_class in retry.retry_on:
            raise ValueError("a final comparison cannot leave a retry to run")


async def save_run(directory: Path, *, plan: ObservedNativePlan,
    attempts: tuple[ObservedNativeAttempt, ...], source: SourceLoader,
    check_run_artifacts: CheckSavedAttempt, export_id: str, created_at: str,
    checkpoint_sequence: int = 0, parent_manifest_sha256: str | None = None,
    unfinished_attempt: UnfinishedCaseAttempt | None = None, final: bool = False,
) -> InspectedObservedArchive:
    """Save a new run archive only after its original records pass inspection."""
    return await _save_run(directory, plan=plan, attempts=attempts, source=source,
        check_run_artifacts=check_run_artifacts, export_id=export_id, created_at=created_at,
        checkpoint_sequence=checkpoint_sequence, parent_manifest_sha256=parent_manifest_sha256,
        unfinished_attempt=unfinished_attempt, final=final)


async def _save_run(directory: Path, *, plan: ObservedNativePlan,
    attempts: tuple[ObservedNativeAttempt, ...], source: SourceLoader,
    check_run_artifacts: CheckSavedAttempt, export_id: str, created_at: str,
    checkpoint_sequence: int = 0, parent_manifest_sha256: str | None = None,
    unfinished_attempt: UnfinishedCaseAttempt | None = None,
    authenticated_parent: InspectedObservedArchive | None = None,
    final: bool = False,
) -> InspectedObservedArchive:
    require_empty_archive(directory)
    plan = ObservedNativePlan.model_validate(plan)
    _inventory(plan, attempts, unfinished_attempt)
    if final:
        _check_finished_attempts(plan, attempts, unfinished_attempt)
    files: dict[str, bytes] = {}
    config_refs = []
    if authenticated_parent is None:
        for config in plan.configs:
            check_run_settings_hashes(config)
            path = f"configs/{path_safe_id(config.config_id)}.json"
            config_refs.append(path)
            files[path] = _wire(config)
            files[f"sources/{path_safe_id(config.config_id)}.json"] = write_stable_json(dump_scenario(source(config)))
    else:
        if plan != authenticated_parent.manifest.plan:
            raise ValueError("the result does not match the verified plan")
        config_refs.extend(authenticated_parent.manifest.config_refs)
        for config, path in zip(plan.configs, config_refs, strict=True):
            source_path = f"sources/{path_safe_id(config.config_id)}.json"
            files[path] = authenticated_parent.content[path]
            files[source_path] = authenticated_parent.content[source_path]
    runs = []
    prior = authenticated_parent
    for index, attempt in enumerate(attempts):
        record = attempt.record
        if isinstance(record, SelectedB4Run):
            raise TypeError("A selected B4 attempt cannot be saved as a comparison run")
        path = f"runs/{path_safe_id(record.run_id)}.json"
        runs.append(path)
        if prior is not None and index < len(prior.attempts) and attempt is prior.attempts[index]:
            # Only byte-copy materialized runs from the authenticated current
            # archive; independently authored new runs still serialize normally.
            files[path] = prior.content[path]
            continue
        payload = SavedComparisonAttempt(schema_id=COMPARISON_ATTEMPT,
            record=record, scenario=attempt.scenario, action_trace=attempt.action_trace,
            ingestion_trace=attempt.ingestion_trace, auxiliary_traces=attempt.auxiliary_traces,
            execution=attempt.execution, inputs={key: raw.decode() for key, raw in attempt.inputs.items()},
            role_history_files={key: raw.decode() for key, raw in attempt.role_history_files.items()},
            decision_files={key: raw.decode() for key, raw in attempt.decision_files.items()})
        files[path] = _wire(payload)
    done = {attempt.record.config_id for attempt in attempts}
    usage = tuple(attempt.record.usage for attempt in attempts) + ((unfinished_attempt.reservation.usage,) if unfinished_attempt else ())
    manifest = ObservedArchiveManifest(schema_id=COMPARISON_ARCHIVE_SCHEMA,
        export_id=export_id, created_at=created_at, plan=plan, checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256, in_flight=unfinished_attempt,
        planned_run_count=len(plan.configs), config_refs=tuple(config_refs), runs=tuple(runs),
        artifact_index=tuple(ArtifactEntry(path=name, sha256=hash_bytes(raw)) for name, raw in files.items()),
        missing_or_unexecuted=tuple(MissingRun(config_id=config.config_id, reason="not-executed") for config in plan.configs if config.config_id not in done),
        total_attempt_usage=total_common_usage(usage), inspection=SAVED_RUN_STRUCTURE)
    files[MANIFEST_PATH] = _wire(manifest)

    async def inspect(path: Path) -> InspectedObservedArchive:
        return await _inspect_observed_archive(
            path, expected_plan=plan, source=source, check_run_artifacts=check_run_artifacts,
            authenticated_parent=authenticated_parent,
        )

    if final:
        checked = await save_checked_final_result(
            directory, files, inspect, kind=COMPARISON_RESULT, entry=MANIFEST_PATH,
        )
        return replace(checked, final_record=(directory / FINAL_RESULT_NAME).read_bytes())
    return await publish_inspected_files(directory, files, inspect)
