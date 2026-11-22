"""Immutable manifest8 archives with exact original owner artifacts and accounting.

Readers perform no inference or reassessment. The independently installed owner
inspector verifies retained source/State/role/terminal proofs; an index digest or
accepted-result document alone is never that proof or live recovery authority.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Self, cast

import rfc8785
from pydantic import BaseModel, JsonValue, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.raw_context import RawDtContext
from incident_platform.experiments.archive_publication import publish_inspected_files
from incident_platform.experiments.common_usage import total_common_usage
from incident_platform.experiments.dev30_source_observations import Dev30SourceReadReceipt
from incident_platform.experiments.export import _export_files, _require_empty_target
from incident_platform.experiments.identities import (
    hash_event_sequence,
    validate_planned_replay_timestamps,
)
from incident_platform.experiments.observed_acceptance_integration import (
    ObservedAcceptanceObservation,
)
from incident_platform.experiments.observed_native_records import (
    ObservedB4DiagnosticRun,
    ObservedNativeConfig,
    ObservedNativePlan,
    ObservedNativeRun,
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    role_source_usage_guidance,
    load_observed_config,
    parse_observed_run,
    require_frozen_config,
)
from incident_platform.experiments.owned_common_calls import PendingCallCapture
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import (
    ArtifactEntry,
    ArtifactPath,
    CostMeasurement,
    MissingRun,
    RunUsage,
    Sha256Hex,
    path_safe_id,
)
from incident_platform.experiments.runner import effective_seed, seed_support
from incident_platform.experiments.source_tool_model import SourceToolObservationV2
from incident_platform.inference.model import Measurement, NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.output.observed_model import ObservedStructuredOutput
from incident_platform.output.observed_verifier import verifier_prompt_for, verifier_system_message
from incident_platform.persistence.observed_records import (
    ObservedAcceptanceRecord,
    observed_acceptance_record,
)
from incident_platform.scenario.loader import dump_scenario
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.sop.location_models import RawSopEvaluationV2, SopEvaluationV2
from incident_platform.state.binding import StateBinding
from incident_platform.tools.model import CancelledToolExecution, ToolExecution
from incident_platform.tracing.inference import _observation, _request_observation
from incident_platform.tracing.model import (
    AvailableInput,
    FinishedEvent,
    LlmOperation,
    StartedEvent,
    ToolOperation,
    ToolResult,
    TraceRecordV8,
)


def _scenario_documents(original: object, document: object) -> object:
    """Preserve scenario omissions without dropping defaults from other records.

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
            detached = source_snapshot(value)
        except SourceSnapshotError as exc:
            raise_violations(exc.violations)
        except AttributeError:
            raise_violations(
                [ContractViolation("INVALID_JSON_VALUE", (), "source model metadata is unreadable")]
            )
        return _scenario_documents(value, detached)


def _wire(value: FullRecord) -> bytes:
    # Keep the public records' full/default/null serialization unchanged.
    source_snapshot(value)
    document = _scenario_documents(value, value.model_dump(mode="json"))
    return rfc8785.dumps(cast(JsonValue, document))


class ObservedToolRecord(FullRecord):
    action_id: StableId
    status: Literal["succeeded", "rejected", "error", "timeout", "cancelled"]
    result: SourceToolObservationV2 | None
    error_code: str | None
    handler_invoked: bool

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        if self.status == "succeeded":
            if self.result is None or self.error_code is not None or not self.handler_invoked:
                raise ValueError("successful observed tool requires its original invoked result")
        elif self.result is not None or (self.status != "cancelled" and self.error_code is None):
            raise ValueError("failed observed tool cannot contain a successful result")
        if self.status == "cancelled" and self.error_code != "CANCELLED":
            raise ValueError("original tool cancellation must retain its cancellation diagnostic")
        return self

    def restored(self) -> ToolExecution | CancelledToolExecution:
        if self.status == "cancelled":
            return CancelledToolExecution(self.action_id, self.handler_invoked)
        return ToolExecution(self.action_id, self.status, self.result, self.error_code, self.handler_invoked)


class ObservedExecutionRecord(FullRecord):
    schema_id: Literal["common_execution"]
    schema_version: Literal["3.0.0"]
    run_id: StableId
    incident_id: StableId
    call_prefix: tuple[PendingCallCapture, ...]
    tools: tuple[ObservedToolRecord, ...]
    source_receipts: tuple[Dev30SourceReadReceipt, ...]
    planning_call_id: StableId | None
    verifier_call_id: StableId | None
    candidate: ObservedStructuredOutput | None
    acceptance: ObservedAcceptanceRecord | None

    @model_validator(mode="after")
    def _originals(self) -> Self:
        calls = {capture.request.call_id: capture for capture in self.call_prefix}
        if len(calls) != len(self.call_prefix):
            raise ValueError("observed original call identity repeats")
        for capture in self.call_prefix:
            if (capture.request.context.run_id, capture.request.context.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("observed call belongs to another run/incident")
        for values in (tuple(tool.action_id for tool in self.tools), tuple(receipt.receipt_id for receipt in self.source_receipts)):
            if len(set(values)) != len(values):
                raise ValueError("observed tool/receipt identities repeat")
        if (self.candidate is None) != (self.planning_call_id is None):
            raise ValueError("observed candidate requires its original planning call")
        if self.acceptance is None and (self.candidate is not None or self.verifier_call_id is not None):
            raise ValueError("finalized observed candidate metadata requires its original acceptance observation")
        if self.candidate is not None:
            planning = calls.get(self.planning_call_id or "")
            if planning is None or planning.result is None or planning.result.tool_requests or planning.result.completion_text is None:
                raise ValueError("observed planning call is unavailable")
            from incident_platform.experiments.observed_planning_evidence import parse_owned_planning_candidate

            expected = self.acceptance.context.evidence_sources if self.acceptance is not None else None
            if parse_owned_planning_candidate(
                planning.result.completion_text, request=planning.request, owned_evidence=expected,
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
                raise ValueError("observed receipt belongs to another run/incident")
        return self


@dataclass(frozen=True)
class ObservedNativeAttempt:
    record: ObservedNativeRun | ObservedB4DiagnosticRun
    scenario: ScenarioDefinition
    action_trace: TraceRecordV8
    ingestion_trace: TraceRecordV8
    calls: tuple[PendingCallCapture, ...]
    tools: tuple[ToolExecution | CancelledToolExecution, ...]
    source_receipts: tuple[Dev30SourceReadReceipt, ...]
    acceptance: ObservedAcceptanceObservation | None
    inputs: dict[str, bytes]
    journals: dict[str, bytes]
    terminal_artifacts: dict[str, bytes]
    auxiliary_traces: tuple[TraceRecordV8, ...] = ()

    @property
    def execution(self) -> ObservedExecutionRecord:
        accepted = self.acceptance
        return ObservedExecutionRecord(
            schema_id="common_execution", schema_version="3.0.0", run_id=self.record.run_id,
            incident_id=self.record.incident_id, call_prefix=self.calls,
            tools=tuple(ObservedToolRecord(action_id=tool.action_id, status=tool.status,
                                           result=cast(SourceToolObservationV2 | None, tool.result),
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
    action_trace: TraceRecordV8
    ingestion_trace: TraceRecordV8
    auxiliary_traces: tuple[TraceRecordV8, ...]
    execution: ObservedExecutionRecord
    inputs: dict[str, str]
    journals: dict[str, str]
    terminal_artifacts: dict[str, str]

class ObservedAttemptPayload(_ObservedAttemptArtifacts):
    schema_id: Literal["observed_native_attempt"]
    schema_version: Literal["1.0.0"]
    record: ObservedNativeRun

    @model_validator(mode="after")
    def _identity(self) -> Self:
        if (self.execution.run_id, self.execution.incident_id) != (self.record.run_id, self.record.incident_id):
            raise ValueError("observed original execution differs from retained run identity")
        return self

    def restored(self) -> ObservedNativeAttempt:
        value = self.execution
        acceptance = value.acceptance
        observation = None
        if acceptance is not None:
            assert value.planning_call_id is not None and value.candidate is not None
            observation = ObservedAcceptanceObservation(value.planning_call_id, value.verifier_call_id,
                value.candidate, acceptance.context, acceptance.result.restored())
        return ObservedNativeAttempt(self.record, self.scenario, self.action_trace, self.ingestion_trace,
            value.call_prefix, tuple(tool.restored() for tool in value.tools), value.source_receipts,
            observation, {key: raw.encode() for key, raw in self.inputs.items()},
            {key: raw.encode() for key, raw in self.journals.items()},
            {key: raw.encode() for key, raw in self.terminal_artifacts.items()}, self.auxiliary_traces)


class ObservedB4DiagnosticAttemptPayload(_ObservedAttemptArtifacts):
    """In-memory independent diagnostic proof; not a native checkpoint payload."""

    record: ObservedB4DiagnosticRun

    @model_validator(mode="after")
    def _identity(self) -> Self:
        if (self.execution.run_id, self.execution.incident_id) != (self.record.run_id, self.record.incident_id):
            raise ValueError("observed diagnostic execution differs from retained run identity")
        return self


class ObservedPendingAttempt(_ScenarioRecord):
    reservation: ReservedAttempt
    incident_id: StableId
    ingestion_trace_id: StableId
    execution_id: StableId | None
    reference_b3_run_id: StableId | None
    started_at: UtcTimestamp
    scenario: ScenarioDefinition
    stage: Literal["reserved", "ingestion", "reasoning", "verification", "terminal", "publication", "unresolved"]
    initial_snapshot_id: StableId | None
    current_basis: StateBinding | None
    execution: ObservedExecutionRecord | None
    action_trace: TraceRecordV8 | None
    ingestion_trace: TraceRecordV8 | None
    inputs: dict[str, str]
    journals: dict[str, str]
    terminal_artifacts: dict[str, str]
    completed_attempt: ObservedAttemptPayload | None

    @model_validator(mode="after")
    def _original_scope(self) -> Self:
        if self.reservation.trace_id == self.ingestion_trace_id:
            raise ValueError("pending original ingestion and action traces must differ")
        for trace, trace_id in ((self.action_trace, self.reservation.trace_id),
                                (self.ingestion_trace, self.ingestion_trace_id)):
            if trace is not None and (trace.run_id, trace.trace_id, trace.incident_id, trace.config.config_id) != (
                self.reservation.run_id, trace_id, self.incident_id, self.reservation.config_id,
            ):
                raise ValueError("pending original trace differs from reservation identity")
        if self.current_basis is not None and (self.current_basis.run_id, self.current_basis.incident_id) != (
            self.reservation.run_id, self.incident_id,
        ):
            raise ValueError("pending current State belongs to another original attempt")
        if self.completed_attempt is not None and self.stage != "publication":
            raise ValueError("finalized pending artifact belongs only to publication recovery")
        return self


class ObservedArchiveManifest(_ScenarioRecord):
    schema_id: Literal["export_manifest"]
    schema_version: Literal["8.0.0"]
    export_id: StableId
    created_at: UtcTimestamp
    plan: ObservedNativePlan
    checkpoint_sequence: NonNegativeInt
    parent_manifest_sha256: Sha256Hex | None
    in_flight: ObservedPendingAttempt | None
    planned_run_count: NonNegativeInt
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    total_attempt_usage: RunUsage
    inspection: Literal["structural-original-observations-only"]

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


SourceLoader = Callable[[ObservedNativeConfig], ScenarioDefinition]
OwnedArtifactVerifier = Callable[[ObservedNativeConfig, ObservedNativeAttempt], Awaitable[None]]


def observed_usage(calls: tuple[PendingCallCapture, ...], tools: tuple[ToolExecution | CancelledToolExecution, ...]) -> RunUsage:
    complete = all(capture.result is not None for capture in calls)
    actual = tuple(capture.result for capture in calls if capture.result is not None)

    def total(field: str) -> Measurement:
        values = tuple(getattr(result.usage, field) for result in actual)
        if not complete or any(value.value is None for value in values):
            return Measurement.unavailable("one-or-more-call-measurements-unavailable")
        return Measurement.reported(sum(value.value for value in values))

    return RunUsage(agent_calls=Measurement.reported(len(calls)),
        llm_calls=(Measurement.reported(sum(result.adapter_invoked for result in actual)) if complete
                   else Measurement.unavailable("one-or-more-call-results-unavailable")),
        tool_calls=Measurement.reported(len(tools)), retrieval_calls=Measurement.reported(sum(tool.handler_invoked for tool in tools)),
        input_tokens=total("input_tokens"), output_tokens=total("output_tokens"), provider_latency_ms=total("provider_latency_ms"),
        provider_cost=CostMeasurement.unavailable("the inference port reports no provider cost"))


def _check_attempt(config: ObservedNativeConfig, attempt: ObservedNativeAttempt, original: ScenarioDefinition) -> None:
    _check_attempt_capture(config, attempt, original, parse_observed_run(attempt.record))


def _check_b4_diagnostic_attempt(
    config: ObservedNativeConfig, attempt: ObservedNativeAttempt, original: ScenarioDefinition,
) -> None:
    record = ObservedB4DiagnosticRun.model_validate(source_snapshot(attempt.record))
    _check_attempt_capture(config, attempt, original, record)


def _check_attempt_capture(
    config: ObservedNativeConfig, attempt: ObservedNativeAttempt, original: ScenarioDefinition,
    record: ObservedNativeRun | ObservedB4DiagnosticRun,
) -> None:
    for name in ("config_id", "config_hash", "shared_factors_fingerprint", "suite_id", "batch_id",
                 "configuration", "dt_condition", "repetition_index"):
        if getattr(record, name) != getattr(config, name):
            raise ValueError("observed run differs from independently frozen configuration")
    for name in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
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
        raise ValueError("observed effective seed differs from the frozen requested seed")
    if record.usage != observed_usage(attempt.calls, attempt.tools):
        raise ValueError("observed usage differs from original captured invocation inventory")
    traces = (attempt.action_trace, *attempt.auxiliary_traces)
    all_traces = (*traces, attempt.ingestion_trace)
    if (attempt.action_trace.trace_id, attempt.ingestion_trace.trace_id) != (record.trace_id, record.ingestion_trace_id):
        raise ValueError("observed trace selection differs from original record")
    if len({trace.trace_id for trace in all_traces}) != len(all_traces):
        raise ValueError("observed original trace identities repeat")
    for trace in all_traces:
        TraceRecordV8.model_validate(trace)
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
    for capture in attempt.calls:
        resources = config.common_factors.resources
        request = capture.request
        if (request.model, request.settings, request.timeout_ms) != (resources.model, resources.settings, resources.timeout_ms):
            raise ValueError("original observed call changed frozen model/settings/timeout")
        specific = config.configuration_specific
        if len(request.messages) != 2 or tuple(message.role for message in request.messages) != ("system", "user"):
            raise ValueError("original observed request is not the frozen two-message projection")
        from incident_platform.experiments.observed_planning_evidence import planning_evidence_handles_enabled, planning_request_uses_handles

        if planning_request_uses_handles(request) != planning_evidence_handles_enabled(
            config.configuration, config.suite_id, request.context.role,
        ):
            raise ValueError("observed planning evidence projection differs from frozen diagnostic scope")
        if request.context.role == "verification":
            profile = config.common_factors.verifier
            if (request.prompt != verifier_prompt_for(profile) or request.allowed_tools
                or request.messages[0].content != verifier_system_message(profile)):
                raise ValueError("original observed verifier differs from frozen projection")
        elif isinstance(specific, ObservedSingleConfiguration):
            if (request.prompt != specific.prompt or request.context.role is not None
                    or request.allowed_tools != tuple(tool.declaration for tool in resources.tools)
                    or request.messages[0].content != specific.instructions):
                raise ValueError("original observed single-agent prompt/role differs")
        elif isinstance(specific, ObservedRoleConfiguration):
            role = next((role for role in specific.roles if role.role_id == request.context.role), None)
            if (role is None or request.prompt != role.prompt or request.allowed_tools != role.allowed_tools
                    or request.messages[0].content != role.instructions):
                raise ValueError("original observed role prompt/tools differ from frozen resources")
        guidance = role_source_usage_guidance(config, request.context.role)
        if guidance is not None:
            material = strict_json_loads(request.messages[1].content)
            if not isinstance(material, dict) or material.get("source_usage_guidance") != guidance:
                raise ValueError("original role request changed frozen source guidance")
        started = by_call.get(capture.request.call_id)
        if (started is None or not isinstance(started.details.operation, LlmOperation)
                or started.details.operation.request != _request_observation(capture.request, capture.scope)):
            raise ValueError("observed inference trace differs from original request")
        if started.actor != capture.scope.actor or started.basis != capture.scope.basis:
            raise ValueError("observed inference trace scope differs from original request")
        if attempt.inputs.get(capture.request.call_id + ":inference_request") != rfc8785.dumps(capture.request.model_dump(mode="json")):
            raise ValueError("observed original inference request bytes are missing or changed")
        finished = finishes.get(started.action_id)
        if capture.result is None:
            if finished is not None:
                raise ValueError("unobserved call acquired a fabricated finished trace")
        else:
            observed = _observation(capture.result, capture.request, _request_observation(capture.request, capture.scope))
            if finished is None or (finished.details.status, finished.details.result, finished.details.diagnostics) != (observed.status, observed.result, observed.diagnostics):
                raise ValueError("observed inference trace differs from original result")
    if config.uses_paired_source_budget and len(attempt.tools) > config.source_tool_attempt_limit:
        raise ValueError("observed source dispatch exceeded frozen attempt budget")
    _check_tools(attempt, traces)
    selectors = config.common_factors.resources.source_profile
    for tool in attempt.tools:
        if tool.status == "succeeded" and sum(
            receipt.observation == tool.result for receipt in attempt.source_receipts
        ) != 1:
            raise ValueError("observed successful source tool lacks its unique original read receipt")
    for receipt in attempt.source_receipts:
        if (receipt.case_id, receipt.source_profile_sha256, receipt.dt_mode) != (
            original.scenario_instance_id, config.common_factors.source_profile_sha256, config.dt_condition,
        ) or receipt.context.trace_id not in {trace.trace_id for trace in traces}:
            raise ValueError("observed receipt differs from frozen case/profile/trace")
        artifact = receipt.observation.artifact
        if isinstance(artifact, RawSopEvaluationV2 | SopEvaluationV2):
            sop = next((item for item in selectors.sop if item.resource_id == receipt.observation.resource_id), None)
            if sop is None or (artifact.selection.sop, artifact.selection.step_ids) != (sop.sop, sop.step_ids):
                raise ValueError("observed SOP receipt differs from frozen source selector")
        else:
            dt = next((item for item in selectors.digital_twin if item.resource_id == receipt.observation.resource_id), None)
            query = artifact.request.query if isinstance(artifact, RawDtContext) else artifact.query.to_graph_query()
            if dt is None or query != dt.query:
                raise ValueError("observed DT receipt differs from frozen source selector")
    if record.terminal_outcome == "policy_handoff":
        from incident_platform.persistence.observed_terminal_commands import (
            ObservedTerminalPreparation,
        )

        preparation = ObservedTerminalPreparation.model_validate(strict_json_loads(
            attempt.terminal_artifacts["terminal/preparation.json"],
        ))
        if (record.configuration != "B4" or preparation.assessment.policy_stop is None
                or preparation.command_id != record.terminal_command_id):
            raise ValueError("policy handoff requires the original explicit a7 terminal preparation")
        # A prior acceptance remains diagnostic evidence. Only the actual policy
        # assessment commits this terminal; the owner verifier checks its DB row.
    elif record.execution_status == "completed" and (
        execution.acceptance is None
        or record.terminal_outcome != execution.acceptance.result.outcome
    ):
        raise ValueError("completed observed result differs from original acceptance")
    if execution.acceptance is not None and record.acceptance_basis != execution.acceptance.context.basis:
        raise ValueError("observed acceptance basis differs from original record")
    if record.configuration == "B1" and (attempt.journals or attempt.terminal_artifacts):
        raise ValueError("raw B1 cannot carry a canonical State/terminal journal")
    if record.execution_status == "completed" and record.configuration != "B1" and not attempt.journals:
        raise ValueError("completed State attempt requires original owned journal artifacts")


def _check_tools(attempt: ObservedNativeAttempt, traces: tuple[TraceRecordV8, ...]) -> None:
    starts = [event for trace in traces for event in trace.events
              if isinstance(event, StartedEvent) and isinstance(event.details.operation, ToolOperation)]
    finishes = {event.action_id: event for trace in traces for event in trace.events if isinstance(event, FinishedEvent)}
    tools = {tool.action_id: tool for tool in attempt.tools}
    if len(tools) != len(attempt.tools) or set(tools) != {event.action_id for event in starts}:
        raise ValueError("observed tool trace differs from exact original execution inventory")
    calls = {capture.request.call_id: capture for capture in attempt.calls}
    linked: set[tuple[str, int]] = set()
    for started in starts:
        operation = started.details.operation
        assert isinstance(operation, ToolOperation)
        call_id, ordinal = operation.requesting_call_id, operation.request_ordinal
        capture = calls.get(call_id) if call_id is not None else None
        if (capture is None or capture.result is None or capture.result.status != "completed"
                or ordinal is None or not 0 <= ordinal < len(capture.result.tool_requests)):
            raise ValueError("observed tool lacks its original requesting inference result")
        key = (capture.request.call_id, ordinal)
        if key in linked:
            raise ValueError("observed model tool request was dispatched more than once")
        linked.add(key)
        request = capture.result.tool_requests[ordinal]
        if ((operation.tool.name, operation.tool.version) != (request.name, request.version)
                or started.actor != capture.scope.actor or started.basis != capture.scope.basis):
            raise ValueError("observed tool request or original actor/basis differs")
        tool, finished = tools[started.action_id], finishes.get(started.action_id)
        if finished is None:
            if isinstance(tool, CancelledToolExecution):
                continue  # Original cancellation may have failed to finish its trace.
            raise ValueError("observed tool result lacks its original finished trace")
        if finished.details.status != tool.status:
            raise ValueError("observed tool status differs from original trace")
        if tool.status == "succeeded":
            result = finished.details.result
            if not isinstance(result, ToolResult) or not result.handler_invoked or not tool.handler_invoked:
                raise ValueError("observed successful tool lacks its original invocation")
            if not isinstance(result.output, AvailableInput) or tool.result is None:
                raise ValueError("observed successful tool lacks retained original output")
            reference = result.output.reference
            if attempt.inputs.get(reference.input_id + ":" + reference.representation) != rfc8785.dumps(tool.result.model_dump(mode="json")):
                raise ValueError("observed tool output bytes differ from original trace result")
        else:
            code = "CANCELLED" if isinstance(tool, CancelledToolExecution) else tool.error_code
            if tuple(item.code for item in finished.details.diagnostics) != (code,):
                raise ValueError("observed tool failure differs from original diagnostic")
            # Failed ToolOperation traces do not encode handler entry. The
            # required independent owner inspector compares the retained actual
            # ToolExecution prefix; do not infer invocation from failure status.


def _check_b3_reference(config: ObservedNativeConfig, reference: str | None,
                        chains: dict[str, list[ObservedNativeAttempt]]) -> None:
    if config.configuration != "B4":
        if reference is not None:
            raise ValueError("only B4 may reference an original B3 attempt")
        return
    assert config.reference_b3 is not None
    chain = chains.get(config.reference_b3.config_id, [])
    if not chain or chain[-1].record.run_id != reference:
        raise ValueError("observed B4 reference is not the earlier resolved same-condition B3 tip")
    record = chain[-1].record
    if record.execution_status == "unresolved" or record.state_commit_status == "unresolved":
        raise ValueError("observed B4 reference B3 has an unresolved original outcome")


def _inventory(plan: ObservedNativePlan, attempts: tuple[ObservedNativeAttempt, ...], pending: ObservedPendingAttempt | None) -> None:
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
                      or chain[-1].record.execution_status == "unresolved"):
            raise ValueError("observed retry exceeds frozen policy or retries unknown ownership")
        chain.append(attempt)
        _check_b3_reference(configs[record.config_id], record.reference_b3_run_id, chains)
    if pending is not None:
        reserved = pending.reservation
        if reserved.config_id not in configs or reserved.run_id.casefold() in runs or pending.incident_id in incidents:
            raise ValueError("observed pending attempt differs from original inventory")
        chain = chains.get(reserved.config_id, [])
        policy = configs[reserved.config_id].common_factors.inference.retry
        if reserved.retry_of_run_id != (chain[-1].record.run_id if chain else None) or (chain and (
            len(chain) >= policy.max_attempts or chain[-1].record.failure_class not in policy.retry_on
            or chain[-1].record.execution_status == "unresolved"
        )):
            raise ValueError("observed pending retry differs from original policy/outcomes")
        if pending.execution is not None:
            if (pending.execution.run_id, pending.execution.incident_id) != (reserved.run_id, pending.incident_id):
                raise ValueError("observed pending execution differs from original reservation")
            if reserved.usage != observed_usage(pending.execution.call_prefix, tuple(tool.restored() for tool in pending.execution.tools)):
                raise ValueError("observed pending usage differs from retained actual prefix")
        _check_b3_reference(configs[reserved.config_id], pending.reference_b3_run_id, chains)
        if pending.completed_attempt is not None:
            record = pending.completed_attempt.record
            if (record.run_id, record.config_id, record.trace_id, record.ingestion_trace_id,
                record.incident_id, record.retry_of_run_id) != (reserved.run_id, reserved.config_id,
                reserved.trace_id, pending.ingestion_trace_id, pending.incident_id, reserved.retry_of_run_id):
                raise ValueError("observed completed pending attempt differs from original reservation")
            if reserved.usage != record.usage:
                raise ValueError("observed completed pending usage differs from original finalized record")
            if record.reference_b3_run_id != pending.reference_b3_run_id:
                raise ValueError("observed completed pending attempt changed its original B3 reference")


async def inspect_observed_archive(directory: Path, *, expected_plan: ObservedNativePlan,
    source: SourceLoader, verify_owned_artifacts: OwnedArtifactVerifier,
) -> InspectedObservedArchive:
    return await _inspect_observed_archive(directory, expected_plan=expected_plan,
        source=source, verify_owned_artifacts=verify_owned_artifacts)


def _load_observed_archive_manifest(raw: bytes) -> ObservedArchiveManifest:
    document = strict_json_loads(raw)
    check_envelope(cast(Mapping[str, object], document), "export_manifest", frozenset({"8.0.0"}))
    return ObservedArchiveManifest.model_validate(document)


async def _inspect_observed_archive(directory: Path, *, expected_plan: ObservedNativePlan,
    source: SourceLoader, verify_owned_artifacts: OwnedArtifactVerifier,
    authenticated_parent: InspectedObservedArchive | None = None,
    reverify_unresolved_parent: bool = False,
    private_snapshot: InspectedObservedArchive | None = None,
) -> InspectedObservedArchive:
    names = _export_files(directory)
    checked = ObservedNativePlan.model_validate(expected_plan)
    if private_snapshot is not None:
        # Only the private receipt walker supplies the structural snapshot.
        # Independently read every byte again before reusing its decoded values.
        content = private_snapshot.content
        if names != set(content) or any((directory / name).read_bytes() != raw for name, raw in content.items()):
            raise ValueError("independent archive read differs from privately captured original bytes")
        manifest = private_snapshot.manifest
    else:
        content = {name: (directory / name).read_bytes() for name in names}
        manifest = _load_observed_archive_manifest(content["manifest.json"])
        index = {entry.path: entry.sha256 for entry in manifest.artifact_index}
        if set(index) != names - {"manifest.json"} or any(sha256(content[name]).hexdigest() != digest for name, digest in index.items()):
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
        # archive bytes. No changed frozen artifact may use this path.
        if manifest.config_refs != authenticated_parent.manifest.config_refs or any(
            path not in content or content[path] != authenticated_parent.content.get(path)
            for config, reference in zip(checked.configs, manifest.config_refs, strict=True)
            for path in (reference, source_path(config))
        ):
            raise ValueError("candidate changed authenticated frozen config/source bytes")
    current_source = checked_source if authenticated_parent is not None else source
    prior_runs = authenticated_parent.manifest.runs if authenticated_parent is not None else ()
    prior_attempts = authenticated_parent.attempts if authenticated_parent is not None else ()
    if authenticated_parent is not None and (
        manifest.runs[:len(prior_runs)] != prior_runs
        or any(content[path] != authenticated_parent.content[path] for path in prior_runs)
    ):
        raise ValueError("candidate changed previously authenticated attempt bytes")
    if private_snapshot is not None:
        attempts = private_snapshot.attempts
    else:
        attempts = prior_attempts + tuple(ObservedAttemptPayload.model_validate(
            strict_json_loads(content[path])).restored() for path in manifest.runs[len(prior_runs):])
        _inventory(checked, attempts, manifest.in_flight)
    configs = {config.config_id: config for config in checked.configs}
    for index, attempt in enumerate(attempts):
        if index < len(prior_attempts) and not (
            reverify_unresolved_parent and (
                attempt.record.execution_status == "unresolved"
                or attempt.record.state_commit_status == "unresolved"
            )
        ):
            continue
        config = configs[attempt.record.config_id]
        _check_attempt(config, attempt, current_source(config))
        await verify_owned_artifacts(config, attempt)
    pending = manifest.in_flight
    if pending is not None:
        config = configs[pending.reservation.config_id]
        original = current_source(config)
        if pending.scenario != original:
            raise ValueError("observed pending scenario differs from independent original")
        if pending.completed_attempt is not None:
            completed = pending.completed_attempt.restored()
            _check_attempt(config, completed, original if authenticated_parent is not None else source(config))
            await verify_owned_artifacts(config, completed)
    done = {attempt.record.config_id for attempt in attempts}
    missing = tuple(MissingRun(config_id=config.config_id, reason="not-executed") for config in checked.configs if config.config_id not in done)
    if manifest.missing_or_unexecuted != missing:
        raise ValueError("observed manifest missing cells differ from original attempts")
    usage = tuple(attempt.record.usage for attempt in attempts) + ((manifest.in_flight.reservation.usage,) if manifest.in_flight else ())
    if manifest.total_attempt_usage != total_common_usage(usage):
        raise ValueError("observed manifest usage differs from original attempts/reservation")
    if _export_files(directory) != names or any((directory / name).read_bytes() != raw for name, raw in content.items()):
        raise ValueError("observed archive changed during independent inspection")
    return InspectedObservedArchive(manifest, attempts, content)


async def write_observed_archive(directory: Path, *, plan: ObservedNativePlan,
    attempts: tuple[ObservedNativeAttempt, ...], source: SourceLoader,
    verify_owned_artifacts: OwnedArtifactVerifier, export_id: str, created_at: str,
    checkpoint_sequence: int = 0, parent_manifest_sha256: str | None = None,
    pending: ObservedPendingAttempt | None = None,
) -> InspectedObservedArchive:
    return await _write_observed_archive(directory, plan=plan, attempts=attempts, source=source,
        verify_owned_artifacts=verify_owned_artifacts, export_id=export_id, created_at=created_at,
        checkpoint_sequence=checkpoint_sequence, parent_manifest_sha256=parent_manifest_sha256, pending=pending)


async def _write_observed_archive(directory: Path, *, plan: ObservedNativePlan,
    attempts: tuple[ObservedNativeAttempt, ...], source: SourceLoader,
    verify_owned_artifacts: OwnedArtifactVerifier, export_id: str, created_at: str,
    checkpoint_sequence: int = 0, parent_manifest_sha256: str | None = None,
    pending: ObservedPendingAttempt | None = None,
    authenticated_parent: InspectedObservedArchive | None = None,
) -> InspectedObservedArchive:
    _require_empty_target(directory)
    plan = ObservedNativePlan.model_validate(plan)
    _inventory(plan, attempts, pending)
    files: dict[str, bytes] = {}
    config_refs = []
    if authenticated_parent is None:
        for config in plan.configs:
            require_frozen_config(config)
            path = f"configs/{path_safe_id(config.config_id)}.json"
            config_refs.append(path)
            files[path] = _wire(config)
            files[f"sources/{path_safe_id(config.config_id)}.json"] = rfc8785.dumps(dump_scenario(source(config)))
    else:
        if plan != authenticated_parent.manifest.plan:
            raise ValueError("candidate differs from authenticated frozen plan")
        config_refs.extend(authenticated_parent.manifest.config_refs)
        for config, path in zip(plan.configs, config_refs, strict=True):
            source_path = f"sources/{path_safe_id(config.config_id)}.json"
            files[path] = authenticated_parent.content[path]
            files[source_path] = authenticated_parent.content[source_path]
    runs = []
    prior = authenticated_parent
    for index, attempt in enumerate(attempts):
        path = f"runs/{path_safe_id(attempt.record.run_id)}.json"
        runs.append(path)
        if prior is not None and index < len(prior.attempts) and attempt is prior.attempts[index]:
            # Only byte-copy materialized runs from the authenticated current
            # archive; independently authored new runs still serialize normally.
            files[path] = prior.content[path]
            continue
        payload = ObservedAttemptPayload(schema_id="observed_native_attempt", schema_version="1.0.0",
            record=attempt.record, scenario=attempt.scenario, action_trace=attempt.action_trace,
            ingestion_trace=attempt.ingestion_trace, auxiliary_traces=attempt.auxiliary_traces,
            execution=attempt.execution, inputs={key: raw.decode() for key, raw in attempt.inputs.items()},
            journals={key: raw.decode() for key, raw in attempt.journals.items()},
            terminal_artifacts={key: raw.decode() for key, raw in attempt.terminal_artifacts.items()})
        files[path] = _wire(payload)
    done = {attempt.record.config_id for attempt in attempts}
    usage = tuple(attempt.record.usage for attempt in attempts) + ((pending.reservation.usage,) if pending else ())
    manifest = ObservedArchiveManifest(schema_id="export_manifest", schema_version="8.0.0",
        export_id=export_id, created_at=created_at, plan=plan, checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256, in_flight=pending,
        planned_run_count=len(plan.configs), config_refs=tuple(config_refs), runs=tuple(runs),
        artifact_index=tuple(ArtifactEntry(path=name, sha256=sha256(raw).hexdigest()) for name, raw in files.items()),
        missing_or_unexecuted=tuple(MissingRun(config_id=config.config_id, reason="not-executed") for config in plan.configs if config.config_id not in done),
        total_attempt_usage=total_common_usage(usage), inspection="structural-original-observations-only")
    files["manifest.json"] = _wire(manifest)
    return await publish_inspected_files(directory, files, lambda path: _inspect_observed_archive(
        path, expected_plan=plan, source=source, verify_owned_artifacts=verify_owned_artifacts,
        authenticated_parent=authenticated_parent))
