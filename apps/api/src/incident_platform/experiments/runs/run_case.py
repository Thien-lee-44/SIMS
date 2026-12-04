"""Load the case, then run its B1–B4 workflow and save the result."""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Literal, cast

from pydantic import JsonValue, ValidationError

from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_VERIFICATION,
    ROUTING_ROLE_REQUIRED,
    RoleId,
)
from incident_platform.agents.route_choices import ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF
from incident_platform.agents.router import role_for_route
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.baselines import B1
from incident_platform.contracts.errors import ArtifactRejectedError, violations_from_pydantic
from incident_platform.contracts.experiment_hashes import RunConfigHash
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
    POLICY_HANDOFF,
    RunOutcome,
)
from incident_platform.contracts.raw_evidence import bind_raw_evidence
from incident_platform.contracts.reply_check_codes import (
    MODEL_PLANNING_CONTENT_MISSING,
    MODEL_PLANNING_OUTPUT_INVALID,
    MODEL_ROLE_RESPONSE_INVALID,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.settings import (
    COMPARISON_RUN_SCHEMA,
    SELECTED_B4_RUN,
    ObservedNativeConfig,
    ObservedNativeRun,
    ObservedRoleConfiguration,
    SelectedB4Run,
    check_run_settings_hashes,
)
from incident_platform.experiments.runs.call_history import ModelCallRecord, ModelCallRunner
from incident_platform.experiments.runs.case_failure_codes import (
    ASSESSED_DECISION_NOT_COMMITTED,
    MANDATORY_SOURCE_OBSERVATIONS_MISSING,
    MODEL_CALL_LIMIT_REACHED,
    ORIGINAL_ACCEPTANCE_UNAVAILABLE,
    ORIGINAL_PLANNING_CALL_UNAVAILABLE,
    POLICY_DECISION_NOT_COMMITTED,
    SCENARIO_INGESTION_FAILED,
    SOURCE_TOOL_FAILED,
    TOOL_CALL_LIMIT_REACHED,
)
from incident_platform.experiments.runs.case_workflow import STEP_FINISH, STEP_HAND_OFF, RoleStep
from incident_platform.experiments.runs.check_attempt_output import (
    CaseOutputCheck,
    VerifierWaitTimeout,
)
from incident_platform.experiments.runs.evidence_attempt import (
    _rejected_deliveries,
    _scenario_artifact,
    _utc_text,
    effective_seed,
    seed_support,
)
from incident_platform.experiments.runs.model_calls import CaseModelCalls
from incident_platform.experiments.runs.model_requests import (
    build_reasoning_request,
    source_tool_round_limit,
)
from incident_platform.experiments.runs.plan_errors import (
    planning_parse_rejection,
    planning_rejection,
    stored_planning_rejection,
)
from incident_platform.experiments.runs.run_dependencies import (
    ObservedAttemptEnvironment,
    ObservedAttemptIds,
)
from incident_platform.experiments.runs.save_state_for_run import SavedEvidenceStateSession
from incident_platform.experiments.sources.source_reads import (
    CaseSourceRead,
    CaseSourceReader,
)
from incident_platform.experiments.storage.archive import (
    COMPARISON_RUN_DETAILS,
    ObservedExecutionRecord,
    ObservedNativeAttempt,
    ObservedToolRecord,
    UnfinishedCaseAttempt,
    observed_usage,
)
from incident_platform.experiments.storage.run_records import (
    NO_STATE_TO_SAVE,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_CANCELLED,
    RUN_FAILURE_TIMEOUT,
    RUN_TIMED_OUT,
    RUN_UNRESOLVED,
    STATE_NOT_SAVED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
    FailureClass,
)
from incident_platform.inference.model import (
    CALL_CANCELLED,
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    CALL_TIMED_OUT,
    InferenceRequest,
    InferenceResult,
    RunContext,
)
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.model import OutputKind
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.output.planning_evidence import read_planning_candidate
from incident_platform.output.reference_output import CommonBasis
from incident_platform.output.source_output_checks import ObservedAcceptanceResult
from incident_platform.output.validator import INVALID_OUTPUT_FAILURE_CLASS
from incident_platform.output.verifier_timing import verifier_budget
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    ROLE_ROUND_LIMIT_REACHED,
    ROLE_TOOL_ROUND_LIMIT_REACHED,
    STORAGE_CLEANUP_FAILED,
    PersistenceError,
)
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.source_output_check_records import (
    observed_acceptance_record,
)
from incident_platform.persistence.roles.source_role_history_store import (
    SourceRoleHistoryStore,
    role_allows_proposal,
)
from incident_platform.persistence.roles.source_role_records import (
    ObservedRoleProfile,
    ObservedRoleResponse,
    load_observed_role_response,
)
from incident_platform.persistence.roles.source_run_completion import SourceRunCompletionStore
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import REPLAY_COMPLETED, ReplayConfig
from incident_platform.scenario.variants import instance_id
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED, CancelledToolExecution, ToolExecution
from incident_platform.tools.source_contracts import CaseSourceToolObservation
from incident_platform.tracing.model import CampaignSettingsReference, CampaignTrace
from incident_platform.tracing.run_logs import (
    LOG_ACCEPTED,
    LOG_CANCELLED,
    LOG_CODE_REPLY_INVALID,
    LOG_CODE_REQUIRED_SOURCE_MISSING,
    LOG_CODE_REVIEW_REQUIRED,
    LOG_CODE_RUN_CANCELLED,
    LOG_CODE_RUN_FAILED,
    LOG_CODE_TIMEOUT,
    LOG_COMPLETED,
    LOG_EVENT_FALLBACK_USED,
    LOG_EVENT_REPLY_REJECTED,
    LOG_EVENT_RUN_FAILED,
    LOG_EVENT_RUN_FINISHED,
    LOG_EVENT_RUN_STARTED,
    LOG_EVENT_SOURCE_MISSING,
    LOG_FAILED,
    LOG_HANDOFF,
    LOG_UNRESOLVED,
    Result,
    log_run,
    write_run_log,
)
from incident_platform.tracing.session import TraceSession

SaveAttemptProgress = Callable[[UnfinishedCaseAttempt], Awaitable[None]]
_OUTPUT_REJECTION_CODES = frozenset({
    MODEL_ROLE_RESPONSE_INVALID, MODEL_PLANNING_OUTPUT_INVALID, MODEL_PLANNING_CONTENT_MISSING,
    MANDATORY_SOURCE_OBSERVATIONS_MISSING, "OBSERVED_ACCEPTANCE_REJECTED",
})


class _CaseRunFailure(Exception):
    def __init__(
        self, code: str, failure_class: FailureClass = "runner_error", *,
        planning_details: dict[str, JsonValue] | None = None,
    ) -> None:
        super().__init__(code)
        self.code, self.failure_class = code, failure_class
        self.planning_details = planning_details


def _decode_named_role_completion(
    text: str, role_id: RoleId, *, request: InferenceRequest | None = None,
    received_evidence: tuple[EvidenceSourceRef, ...] | None = None,
) -> tuple[ObservedStructuredOutput | None, ObservedRoleResponse | None]:
    """Use the schema needed by the role history reader and keep safe error details."""
    named_response = role_id != ROLE_PLANNING
    try:
        if not named_response:
            document = strict_json_loads(text)
            if isinstance(document, dict) and document.get("schema_id") == OutputKind.WITH_SOURCE_FINDINGS:
                return read_planning_candidate(document, request=request, received_evidence=received_evidence), None
            named_response = True
        return None, load_observed_role_response(text)
    except (ArtifactRejectedError, ValueError, TypeError) as error:
        parse_error = error
        if isinstance(error, ValidationError):
            parse_error = StructuredOutputValidationError(
                tuple(violations_from_pydantic(error, max_violations=1)),
            )
        raise _CaseRunFailure(
            MODEL_ROLE_RESPONSE_INVALID, "invalid_output",
            planning_details=planning_parse_rejection(
                parse_error, named_role_response=named_response,
            ),
        ) from error


def _trace(value: TraceSession) -> CampaignTrace:
    actual = value.read_trace()
    if not isinstance(actual, CampaignTrace):
        raise TypeError("expected the case run trace")
    return actual


class _CaseRun:
    def __init__(self, config: ObservedNativeConfig, unfinished_attempt: UnfinishedCaseAttempt,
                 environment: ObservedAttemptEnvironment, publish: SaveAttemptProgress) -> None:
        check_run_settings_hashes(config)
        assert isinstance(config.config_hash, RunConfigHash)
        self.config_hash = config.config_hash
        self.workflow = environment.workflow_for(config)
        self.config, self.unfinished_attempt, self.env, self.publish = config, unfinished_attempt, environment, publish
        reservation = unfinished_attempt.reservation
        if unfinished_attempt.execution_id is None:
            raise ValueError("original attempt requires a reserved execution identity")
        self.ids = ObservedAttemptIds(config.config_id, reservation.run_id, reservation.trace_id,
            unfinished_attempt.incident_id, unfinished_attempt.ingestion_trace_id, unfinished_attempt.execution_id,
            reservation.retry_of_run_id)
        self.start = environment.monotonic()
        self.stage: Literal["reserved", "ingestion", "reasoning", "verification", "finishing", "publication", "unresolved"] = "reserved"
        self.context = RunContext(run_id=self.ids.run_id, trace_id=self.ids.trace_id,
            incident_id=self.ids.incident_id, state_version=None, role=None)
        self.trace = self._new_trace(self.ids.trace_id)
        self.ingestion_trace = self._new_trace(self.ids.ingestion_trace_id)
        self.installation = environment.sources_for(config, self.ids)
        self.ingestion_session: SavedEvidenceStateSession | None = None
        self.sources: CaseSourceReader | None = None
        self.calls: CaseModelCalls | None = None
        self.prefix: tuple[ModelCallRecord, ...] = ()
        self.receipts: dict[str, CaseSourceRead] = {}
        self.inputs: dict[str, bytes] = {}
        self.role_history_files: dict[str, bytes] = {}
        self.decision_files: dict[str, bytes] = {}
        self.role_history_store: SourceRoleHistoryStore | None = None
        self.acceptance: CaseOutputCheck | None = None
        self.planning_call_id: str | None = None
        self.role_execution_id: str | None = None
        self.decision_command_id: str | None = None
        self.current_basis: CommonBasis | None = None

    def _new_trace(self, trace_id: str) -> TraceSession:
        config = self.config
        return TraceSession(CampaignTrace(schema_id="comparison_trace",
            run_id=self.ids.run_id, trace_id=trace_id, incident_id=self.ids.incident_id,
            config=CampaignSettingsReference(config_id=config.config_id, config_hash=self.config_hash),
            retry_of_run_id=self.ids.retry_of_run_id, trace_status="open",
            limits=config.common_factors.trace_limits, events=()),
            new_id=self.env.new_id, clock=self.env.clock, monotonic=self.env.monotonic)

    def _tools(self) -> tuple[ToolExecution | CancelledToolExecution, ...]:
        return self.calls.tools if self.calls is not None else ()

    def _execution(self) -> ObservedExecutionRecord:
        if self.sources is not None:
            self.receipts.update((receipt.receipt_id, receipt) for receipt in self.sources.source_receipts)
        if self.calls is not None:
            self.inputs.update(self.calls.saved_inputs)
        accepted = self.acceptance.observation if self.acceptance is not None else None
        return ObservedExecutionRecord(schema_id=COMPARISON_RUN_DETAILS,
            run_id=self.ids.run_id, incident_id=self.ids.incident_id, call_prefix=self.prefix,
            tools=tuple(ObservedToolRecord(action_id=value.action_id, status=value.status,
                result=cast(CaseSourceToolObservation | None, value.result),
                error_code=value.error_code, handler_invoked=value.handler_invoked)
                for value in self._tools()), source_receipts=tuple(self.receipts.values()),
            planning_call_id=accepted.planning_call_id if accepted else None,
            verifier_call_id=accepted.verifier_call_id if accepted else None,
            candidate=accepted.candidate if accepted else None,
            acceptance=observed_acceptance_record(accepted.context, accepted.result) if accepted else None)

    async def save_progress(self) -> None:
        execution = self._execution()
        self.unfinished_attempt = UnfinishedCaseAttempt.model_validate(self.unfinished_attempt.model_copy(update={
            "stage": self.stage, "execution": execution,
            "action_trace": _trace(self.trace), "ingestion_trace": _trace(self.ingestion_trace),
            "initial_saved_state_id": (
                self.ingestion_session.saved_state_id if self.ingestion_session is not None else None
            ),
            "current_basis": self.current_basis.state if isinstance(self.current_basis, StateOutputBasis) else None,
            "inputs": {key: value.decode() for key, value in self.inputs.items()},
            "role_history_files": {key: value.decode() for key, value in self.role_history_files.items()},
            "decision_files": {key: value.decode() for key, value in self.decision_files.items()},
            "reservation": self.unfinished_attempt.reservation.model_copy(update={"usage": observed_usage(self.prefix, self._tools())}),
        }))
        await self.publish(self.unfinished_attempt)

    async def save_call_records(self, prefix: tuple[ModelCallRecord, ...]) -> None:
        self.prefix = prefix
        await self.save_progress()

    async def save_role_history(self) -> None:
        if self.role_history_store is not None:
            self.role_history_files = await self.role_history_store.artifacts(self.ids.execution_id)
        await self.save_progress()

    async def ingest(self) -> None:
        self.stage = "ingestion"
        await self.save_progress()
        specific = self.config.configuration_specific
        raw = None
        if not self.workflow.uses_state:
            supplied = self.env.raw_for(self.context)
            raw = await supplied if isinstance(supplied, Awaitable) else supplied
            if (raw.selection_key.run_id, raw.selection_key.incident_id) != (self.ids.run_id, self.ids.incident_id):
                raise ValueError("The raw evidence store differs from the one selected for this attempt.")
            sender = raw.sender
        else:
            if self.env.store is None or specific.initial_state_declarations is None:
                raise ValueError("State configuration requires its actual accepted storage/declarations")
            self.ingestion_session = SavedEvidenceStateSession.for_ingestion(
                specific.initial_state_declarations.build(
                    run_id=self.ids.run_id, incident_id=self.ids.incident_id
                ),
                store=self.env.store,
                new_id=self.env.new_id,
                created_at=lambda: _utc_text(self.env.clock()),
                trace=self.ingestion_trace,
            )
            await self.ingestion_session.initialize()
            self.current_basis = StateOutputBasis(
                kind="state", state=bind_incident_state(self.ingestion_session.current_state)
            )
            sender = self.ingestion_session
            await self.save_progress()
        source = self.unfinished_attempt.scenario
        seed = self.env.catalog.find(source.scenario_id, source.scenario_input_id)
        if seed is None:
            raise ValueError("original scenario is absent from installed accepted catalog")
        loaded = LoadedScenario(ScenarioRunContext(source.scenario_id, source.scenario_input_id,
            instance_id(source.scenario_id, source.evidence_variant), source.evidence_variant, seed.path), source.events)
        ingestion_context = self.context.model_copy(update={"trace_id": self.ids.ingestion_trace_id})
        observed = self.installation.wrap_evidence_sender(ingestion_context, source, sender)
        result = await _run_prepared_scenario(loaded, observed,
            ReplayConfig(datetime.fromisoformat(self.config.common_factors.replay.replay_origin), "unpaced"),
            clock=self.env.clock, monotonic=self.env.monotonic, new_run_id=lambda: self.ids.run_id)
        self.inputs["scenario-run"] = write_stable_json(_scenario_artifact(result))
        if self.ingestion_session is not None:
            self.current_basis = StateOutputBasis(
                kind="state", state=bind_incident_state(self.ingestion_session.current_state)
            )
        await self.save_progress()
        if result.execution_status != REPLAY_COMPLETED or _rejected_deliveries(result):
            raise _CaseRunFailure(SCENARIO_INGESTION_FAILED, "scenario_failed")
        if raw is not None:
            self.sources = await self.installation.raw_sources(self.context, raw.evidence,
                bind_raw_evidence(raw.selection_key, raw.evidence), new_id=self.env.new_id)
        else:
            assert self.env.store is not None and isinstance(self.current_basis, StateOutputBasis)
            self.context = self.context.model_copy(update={"state_version": self.current_basis.state.state_version})
            self.sources = await self.installation.state_sources(self.context, self.env.store, new_id=self.env.new_id)
        self.current_basis = self.sources.basis
        resources = self.config.common_factors.resources
        if resources.tool_limits.max_attempts != self.config.source_tool_attempt_limit:
            resources = resources.model_copy(update={
                "tool_limits": resources.tool_limits.model_copy(update={
                    "max_attempts": self.config.source_tool_attempt_limit,
                }),
            })
        actual = ModelCallRunner(adapter=self.env.adapter_factory(self.config), limits=resources.limits,
            max_calls=resources.max_calls, trace=self.trace, publish=self.save_call_records,
            clock=self.env.clock, monotonic=self.env.monotonic)
        self.calls = CaseModelCalls(resources=resources, calls=actual, sources=self.sources,
                                        trace=self.trace, publish_sources=self.save_progress)
        if self.env.store is not None and self.workflow.uses_state:
            assert self.config.configuration != B1
            roles = specific.roles if isinstance(specific, ObservedRoleConfiguration) else ()
            policy = specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None
            profile = ObservedRoleProfile(schema_id=RoleRecordKind.COMPARISON_PROFILE,
                config_id=self.config.config_id, config_hash=self.config_hash.value,
                configuration=self.config.configuration, roles=roles, orchestration=policy,
                max_agent_calls=resources.max_calls, run_limits=self.config.common_factors.acceptance.policy)
            self.role_history_store = SourceRoleHistoryStore(self.env.store, service_id=self.env.service_id,
                profile=profile, calls=self.calls, clock=lambda: _utc_text(self.env.clock()))
            assert isinstance(self.current_basis, StateOutputBasis)
            await self.role_history_store.create(self.ids.execution_id, self.current_basis.state, self.ids.trace_id)
            self.role_execution_id = self.ids.execution_id
            await self.save_role_history()

    async def refresh_sources(self) -> None:
        assert self.role_history_store is not None and self.calls is not None and self.sources is not None
        assert self.env.store is not None and isinstance(self.sources.basis, StateOutputBasis)
        state = await self.env.store.current_state(self.ids.run_id, self.ids.incident_id)
        if not isinstance(state, IncidentState):
            raise ValueError("role source refresh requires actual active incident state")
        after = bind_incident_state(state)
        if after == self.sources.basis.state:
            return
        self._execution()  # Keep the exact list of records from the previous source reader.
        context = self.context.model_copy(update={"state_version": after.state_version})
        current_sources = await self.installation.state_sources(context, self.env.store, new_id=self.env.new_id)

        async def verified(before: StateBinding, current: StateBinding) -> None:
            assert self.role_history_store is not None
            await self.role_history_store.verify_transition(self.ids.execution_id, before, current)

        await self.calls.rebind_sources(sources=current_sources, verify_transition=verified)
        self.sources, self.context, self.current_basis = current_sources, context, current_sources.basis
        await self.save_progress()

    async def reason(self, role_id: RoleId | None) -> None:
        assert self.calls is not None and self.sources is not None
        if len(self.calls.prefix) >= self.config.common_factors.resources.max_calls:
            raise _CaseRunFailure(MODEL_CALL_LIMIT_REACHED, "inference_rejected")
        specific = self.config.configuration_specific
        role = next((item for item in specific.roles if item.role_id == role_id), None) if isinstance(specific, ObservedRoleConfiguration) else None
        if self.role_history_store is not None:
            await self.role_history_store.start_role(self.ids.execution_id, role_id)
            await self.save_role_history()
            await self.refresh_sources()
        role_limits = specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None
        max_rounds = role_limits.max_rounds_per_role if role_limits else self.config.common_factors.resources.max_calls
        max_tool_rounds = source_tool_round_limit(self.config)
        tool_rounds = 0
        self.stage = "reasoning"
        for round_index in range(max_rounds):
            if len(self.calls.prefix) >= self.config.common_factors.resources.max_calls:
                raise _CaseRunFailure(MODEL_CALL_LIMIT_REACHED, "inference_rejected")
            request, scope = await build_reasoning_request(self.config, sources=self.sources, calls=self.calls,
                call_id=self.env.new_id(), role=role, round_index=round_index, tool_rounds=tool_rounds)
            result = await self.calls.invoke(request, scope=scope)
            self._require_completed(result)
            if result.tool_requests:
                if tool_rounds >= max_tool_rounds:
                    await self.calls.decline_tool_requests(call_id=request.call_id)
                    raise _CaseRunFailure(ROLE_TOOL_ROUND_LIMIT_REACHED, "inference_rejected")
                if len(self.calls.tools) >= self.config.source_tool_attempt_limit:
                    await self.calls.decline_tool_requests(call_id=request.call_id)
                    raise _CaseRunFailure(TOOL_CALL_LIMIT_REACHED, "inference_rejected")
                tools = await self.calls.consume_tools(call_id=request.call_id)
                tool_rounds += 1
                if any(tool.status != TOOL_CALL_SUCCEEDED for tool in tools):
                    raise _CaseRunFailure(SOURCE_TOOL_FAILED, "inference_rejected")
                continue
            if self.role_history_store is None:
                self.planning_call_id = request.call_id
                return
            await self.check_role_reply(role_id, request, result.completion_text or "", role_limits)
            actual = await self.role_history_store.consume_response(self.ids.execution_id, role_id, request.call_id,
                                                         calls=self.calls, sources=self.sources)
            await self.save_role_history()
            await self.refresh_sources()
            if actual.complete:
                if actual.candidate is not None:
                    self.planning_call_id = request.call_id
                return
        raise _CaseRunFailure(ROLE_ROUND_LIMIT_REACHED, "inference_rejected")

    async def check_role_reply(
        self, role_id: RoleId | None, request: InferenceRequest, completion_text: str,
        role_limits: RoleExecutionPolicy | None,
    ) -> None:
        assert self.sources is not None
        # Check who controls the source before checking the model reply.
        active = (await self.sources.verified_state(self.sources.basis.state)
                  if isinstance(self.sources.basis, StateOutputBasis) else None)
        # Only model JSON/schema/content errors become known invalid output.
        # A failed source, state, save or commit check leaves the result unresolved.
        check: tuple[str, tuple[str, ...]] = ("schema_constraint", ("role_response",))
        try:
            candidate = response = None
            if role_id is None:
                candidate = self._planning_candidate(
                    completion_text, failure_code=MODEL_ROLE_RESPONSE_INVALID,
                )
            else:
                candidate, response = _decode_named_role_completion(
                    completion_text, role_id, request=request,
                    received_evidence=self.sources.evidence_sources,
                )
            if candidate is not None:
                if candidate.basis != self.sources.basis:
                    check = ("basis_identity_mismatch", ("basis",))
                    raise ValueError("model candidate names a different request basis")
                if candidate.run_id != self.ids.run_id:
                    check = ("run_mismatch", ("run_id",))
                    raise ValueError("model candidate names a different request basis")
                if candidate.incident_id != self.ids.incident_id:
                    check = ("incident_mismatch", ("incident_id",))
                    raise ValueError("model candidate names a different request basis")
            if response is not None:
                assert active is not None and role_limits is not None and self.role_history_store is not None
                if response.role_id != role_id:
                    check = ("role_identity_mismatch", ("role_response", "role_id"))
                    raise ValueError("model role reply does not match the requested scope or role limits")
                selected = self.role_history_store.role_for(response.role_id)
                check = ("basis_identity_mismatch", ("role_response", "basis"))
                if response.basis != bind_incident_state(active):
                    raise ValueError("model role reply does not match the requested scope or role limits")
                check = ("role_proposal_limit", ("role_response", "proposals"))
                if len(response.proposals) > role_limits.max_proposals_per_response:
                    raise ValueError("model role reply does not match the requested scope or role limits")
                for proposal in response.proposals:
                    check = ("role_proposal_permission", ("role_response", "proposals"))
                    if not role_allows_proposal(selected, proposal):
                        raise ValueError("model proposal exceeds role permissions")
                    check = ("role_state_delta_rejected", ("role_response", "proposals"))
                    active = apply_state_delta(active, proposal.delta)
        except (ArtifactRejectedError, ValueError, TypeError) as error:
            raise _CaseRunFailure(
                MODEL_ROLE_RESPONSE_INVALID, "invalid_output",
                planning_details=planning_rejection(*check),
            ) from error

    @staticmethod
    def _require_completed(result: InferenceResult) -> None:
        if result.status == CALL_COMPLETED:
            return
        failure: FailureClass = (RUN_FAILURE_TIMEOUT if result.status == CALL_TIMED_OUT else
                                "provider_error" if result.status == CALL_PROVIDER_ERROR else
                                RUN_FAILURE_CANCELLED if result.status == CALL_CANCELLED else "inference_rejected")
        raise _CaseRunFailure("ORIGINAL_INFERENCE_" + result.status.upper(), failure)

    def _planning_candidate(
        self, completion_text: str, *,
        failure_code: Literal["MODEL_PLANNING_OUTPUT_INVALID", "MODEL_ROLE_RESPONSE_INVALID"],
        request: InferenceRequest | None = None,
    ) -> ObservedStructuredOutput:
        """Classify an invalid reply using the run and state that the reply came from."""
        assert self.sources is not None
        try:
            candidate = read_planning_candidate(
                completion_text, request=request, received_evidence=self.sources.evidence_sources,
            )
        except (ArtifactRejectedError, ValueError, TypeError) as error:
            raise _CaseRunFailure(
                failure_code, "invalid_output",
                planning_details=planning_parse_rejection(error),
            ) from error
        mismatch = None
        if candidate.run_id != self.ids.run_id:
            mismatch = planning_rejection("run_mismatch", ("run_id",))
        elif candidate.incident_id != self.ids.incident_id:
            mismatch = planning_rejection("incident_mismatch", ("incident_id",))
        elif type(candidate.basis) is not type(self.sources.basis):
            mismatch = planning_rejection("basis_kind_mismatch", ("basis", "kind"))
        elif candidate.basis != self.sources.basis:
            mismatch = planning_rejection("basis_identity_mismatch", ("basis",))
        if mismatch is not None:
            raise _CaseRunFailure(failure_code, "invalid_output", planning_details=mismatch)
        return candidate

    async def verify(self) -> ObservedAcceptanceResult:
        assert self.calls is not None and self.sources is not None
        factors = self.config.common_factors
        verifier_budget(
            "verification_started", attempt_wall_deadline_ms=None, remaining_attempt_wall_ms=None,
            remaining_attempt_model_calls=max(0, factors.resources.max_calls - len(self.calls.prefix)),
            configured_assessor_timeout_ms=factors.acceptance.assessor_timeout_ms,
            configured_model_call_timeout_ms=factors.verifier.timeout_ms,
        )
        if self.planning_call_id is None:
            raise _CaseRunFailure(ORIGINAL_PLANNING_CALL_UNAVAILABLE, "invalid_output")
        call_record = next((item for item in self.calls.prefix if item.request.call_id == self.planning_call_id), None)
        original = call_record.result if call_record is not None else None
        if call_record is None or not isinstance(original, InferenceResult) or original.completion_text is None:
            raise _CaseRunFailure(MODEL_PLANNING_CONTENT_MISSING, "invalid_output")
        self._planning_candidate(original.completion_text, failure_code=MODEL_PLANNING_OUTPUT_INVALID, request=call_record.request)
        if not self.sources.evaluations or not self.sources.delivered_receipt_ids:
            raise _CaseRunFailure(MANDATORY_SOURCE_OBSERVATIONS_MISSING, "invalid_output")
        if len(self.calls.prefix) >= self.config.common_factors.resources.max_calls:
            raise _CaseRunFailure(MODEL_CALL_LIMIT_REACHED, "inference_rejected")
        if self.role_history_store is not None and isinstance(self.config.configuration_specific, ObservedRoleConfiguration):
            await self.role_history_store.start_role(self.ids.execution_id, ROLE_VERIFICATION)
            await self.save_role_history()
        self.stage = "verification"
        self.acceptance = CaseOutputCheck(calls=self.calls, sources=self.sources,
            policy=self.config.common_factors.acceptance, verifier=self.config.common_factors.verifier)
        replan_count = 0
        if isinstance(self.sources.basis, StateOutputBasis):
            replan_count = (await self.sources.verified_state(self.sources.basis.state)).routing_metadata.replan_count

        class Recorder:
            def record(self, result: ObservedAcceptanceResult) -> None:
                # The output checker keeps the immutable original observation;
                # the enclosing publisher persists it after this call returns.
                return None

        result = await self.acceptance.accept(planning_call_id=self.planning_call_id,
            verifier_call_id=self.env.new_id(), replan_count=replan_count, recorder=Recorder())
        if self.role_history_store is not None:
            await self.role_history_store.finish_acceptance(self.ids.execution_id, acceptance=self.acceptance,
                                                  calls=self.calls, sources=self.sources)
            await self.save_role_history()
        await self.save_progress()
        if result.outcome not in (ACCEPTED_RECOMMENDATION, INFORMATION_REQUIRED, HUMAN_HANDOFF):
            raise _CaseRunFailure("OBSERVED_ACCEPTANCE_" + result.outcome.upper(), "invalid_output")
        if result.outcome == HUMAN_HANDOFF and result.output is None:
            write_run_log(LOG_EVENT_FALLBACK_USED, code=LOG_CODE_REVIEW_REQUIRED, result=LOG_HANDOFF)
        return result

    async def finish_decision(self, *, policy_stop: bool = False) -> RunOutcome:
        self.stage = "finishing"
        outcome = None
        if self.role_history_store is not None:
            assert self.sources is not None
            store = SourceRunCompletionStore(self.role_history_store, sources=self.sources,
                clock=lambda: _utc_text(self.env.clock()), routing_rules=self.env.routing_facts_reader)
            await self.save_progress()
            outcome = await store.submit(self.ids.execution_id)
            self.decision_command_id = outcome.command_id
            self.decision_files.update(await store.artifacts(self.ids.execution_id))
            await self.save_progress()
            if policy_stop:
                if outcome.disposition != DECISION_COMMITTED:
                    raise _CaseRunFailure(POLICY_DECISION_NOT_COMMITTED)
                return POLICY_HANDOFF
        if self.acceptance is None or self.acceptance.observation is None:
            raise _CaseRunFailure(ORIGINAL_ACCEPTANCE_UNAVAILABLE)
        selected = self.acceptance.observation.result.outcome
        if selected not in (ACCEPTED_RECOMMENDATION, INFORMATION_REQUIRED, HUMAN_HANDOFF):
            raise _CaseRunFailure("ACCEPTANCE_NOT_FINALIZABLE", "invalid_output")
        if self.role_history_store is not None and selected != INFORMATION_REQUIRED and (outcome is None or outcome.disposition != DECISION_COMMITTED):
            raise _CaseRunFailure(ASSESSED_DECISION_NOT_COMMITTED)
        return selected

    async def run_role(self, role_id: RoleId) -> None:
        if role_id == ROLE_VERIFICATION:
            await self.verify()
        else:
            await self.reason(role_id)

    async def next_role_step(self) -> RoleStep:
        assert self.role_history_store is not None
        route = await self.role_history_store.route(
            self.ids.execution_id, self.env.routing_facts_reader, sources=self.sources,
        )
        await self.save_role_history()
        if route.action == ROUTE_HANDOFF:
            return STEP_HAND_OFF
        if route.action == ROUTE_CONSIDER_FINISH:
            return STEP_FINISH
        role_id = role_for_route(route.action)
        if role_id is None:
            raise _CaseRunFailure(ROUTING_ROLE_REQUIRED)
        return role_id

    async def run(self) -> RunOutcome:
        await self.ingest()
        return await self.workflow.run_steps(self)

    def finish(self, *, status: Literal["completed", "failed", "timeout", "cancelled", "unresolved"],
               failure: FailureClass | None, code: str | None,
               run_outcome: RunOutcome | None, state_unknown: bool = False,
               planning_details: dict[str, JsonValue] | None = None) -> ObservedNativeAttempt:
        self._execution()
        last = self.prefix[-1].result if self.prefix else None
        config, source = self.config, self.unfinished_attempt.scenario
        failure_details: dict[str, JsonValue] | None = None
        if failure is not None:
            failure_details = {"stage": self.stage, "code": code}
            if code in {MODEL_PLANNING_OUTPUT_INVALID, MODEL_ROLE_RESPONSE_INVALID} and planning_details is not None:
                checked_details = stored_planning_rejection(planning_details)
                if checked_details is not None:
                    failure_details["planning_rejection"] = checked_details
        schema_id = SELECTED_B4_RUN if self.workflow.routing_check else COMPARISON_RUN_SCHEMA
        record_model = SelectedB4Run if self.workflow.routing_check else ObservedNativeRun
        record = record_model.model_validate(dict(schema_id=schema_id,
            run_id=self.ids.run_id, config_id=config.config_id, config_hash=config.config_hash,
            comparison_inputs_hash=config.comparison_inputs_hash,
            suite_id=config.suite_id, batch_id=config.batch_id, configuration=config.configuration,
            dt_condition=config.dt_condition, scenario_id=source.scenario_id,
            scenario_input_id=source.scenario_input_id, scenario_instance_id=source.scenario_instance_id,
            evidence_variant=source.evidence_variant, repetition_index=config.repetition_index,
            trace_id=self.ids.trace_id, ingestion_trace_id=self.ids.ingestion_trace_id,
            incident_id=self.ids.incident_id, retry_of_run_id=self.ids.retry_of_run_id,
            role_execution_id=self.role_execution_id, decision_command_id=self.decision_command_id,
            seed=effective_seed(last), seed_support=seed_support(last), started_at=self.unfinished_attempt.started_at,
            finished_at=_utc_text(self.env.clock()), duration_ms=max(0, int((self.env.monotonic() - self.start) * 1000)),
            execution_status=status, failure_class=failure,
            failure_details=failure_details,
            final_outcome=run_outcome,
            state_commit_status=(NO_STATE_TO_SAVE if not self.workflow.uses_state else STATE_SAVE_UNCONFIRMED if state_unknown
                                 else STATE_SAVED if self.current_basis is not None else STATE_NOT_SAVED),
            final_basis=None if state_unknown else self.current_basis,
            acceptance_basis=(self.acceptance.observation.context.basis
                              if self.acceptance is not None and self.acceptance.observation is not None else None),
            usage=observed_usage(self.prefix, self._tools())))
        return ObservedNativeAttempt(record, source, _trace(self.trace), _trace(self.ingestion_trace),
            self.prefix, self._tools(), tuple(self.receipts.values()),
            self.acceptance.observation if self.acceptance is not None else None,
            dict(self.inputs), dict(self.role_history_files), dict(self.decision_files))


async def run_observed_attempt(config: ObservedNativeConfig, unfinished_attempt: UnfinishedCaseAttempt,
                               environment: ObservedAttemptEnvironment, *,
                               publish: SaveAttemptProgress) -> ObservedNativeAttempt:
    """Run one case under the saved settings and record its result."""
    case_run = _CaseRun(config, unfinished_attempt, environment, publish)
    with log_run(run_id=case_run.ids.run_id, trace_id=case_run.ids.trace_id, incident_id=case_run.ids.incident_id):
        write_run_log(LOG_EVENT_RUN_STARTED)
        try:
            attempt = await _run_attempt(case_run)
        except asyncio.CancelledError:
            # Cancellation alone cannot settle an external commit.
            write_run_log(LOG_EVENT_RUN_FAILED, code=LOG_CODE_RUN_CANCELLED, result=LOG_UNRESOLVED)
            raise
        except Exception:
            write_run_log(LOG_EVENT_RUN_FAILED, code=LOG_CODE_RUN_FAILED)
            raise
        _write_run_result(attempt.record)
        return attempt


def _write_run_result(record: ObservedNativeRun | SelectedB4Run) -> None:
    if record.execution_status == RUN_COMPLETED:
        result: Result = LOG_COMPLETED
        if record.final_outcome == ACCEPTED_RECOMMENDATION:
            result = LOG_ACCEPTED
        elif record.final_outcome in (HUMAN_HANDOFF, POLICY_HANDOFF):
            result = LOG_HANDOFF
        elif record.final_outcome == INFORMATION_REQUIRED:
            result = INFORMATION_REQUIRED
        write_run_log(LOG_EVENT_RUN_FINISHED, result=result, duration_ms=record.duration_ms,
                      call_count=record.usage.llm_calls.value)
    elif (record.execution_status == RUN_FAILED and record.failure_class == INVALID_OUTPUT_FAILURE_CLASS
          and record.failure_details is not None
          and isinstance(code := record.failure_details.get("code"), str)
          and code in _OUTPUT_REJECTION_CODES):
        write_run_log(LOG_EVENT_RUN_FINISHED, result=LOG_FAILED, duration_ms=record.duration_ms,
                      call_count=record.usage.llm_calls.value)
    else:
        status = record.execution_status
        write_run_log(LOG_EVENT_RUN_FAILED, code=LOG_CODE_TIMEOUT if status == RUN_TIMED_OUT else LOG_CODE_RUN_FAILED,
                      result=(LOG_UNRESOLVED if status == RUN_UNRESOLVED else
                              LOG_CANCELLED if status == RUN_CANCELLED else LOG_FAILED),
                      duration_ms=record.duration_ms, call_count=record.usage.llm_calls.value)


async def _run_attempt(case_run: _CaseRun) -> ObservedNativeAttempt:
    try:
        run_outcome = await case_run.run()
        return case_run.finish(status=RUN_COMPLETED, failure=None, code=None, run_outcome=run_outcome)
    except asyncio.CancelledError:
        # The caller keeps the unfinished attempt in its checkpoint. An in-memory
        # supervisor cannot assert whether an interrupted external commit settled.
        raise
    except PersistenceError as error:
        if error.code not in (COMMIT_OUTCOME_UNKNOWN, STORAGE_CLEANUP_FAILED):
            raise
        return case_run.finish(status=RUN_UNRESOLVED, failure="runner_error", code=error.code,
                            run_outcome=None, state_unknown=case_run.workflow.uses_state)
    except VerifierWaitTimeout as error:
        if error.published_tail is not None:
            code = ("VERIFIER_SUPERVISOR_TIMEOUT_POST_RESULT" if error.published_tail == "post_result"
                    else "VERIFIER_SUPERVISOR_TIMEOUT")
            return case_run.finish(status=RUN_TIMED_OUT, failure=RUN_FAILURE_TIMEOUT, code=code, run_outcome=None)
        return case_run.finish(status=RUN_UNRESOLVED, failure="runner_error", code="VERIFIER_CANCEL_PUBLICATION_UNRESOLVED",
                            run_outcome=None, state_unknown=case_run.workflow.uses_state)
    except _CaseRunFailure as error:
        if error.code == MANDATORY_SOURCE_OBSERVATIONS_MISSING:
            write_run_log(LOG_EVENT_SOURCE_MISSING, code=LOG_CODE_REQUIRED_SOURCE_MISSING)
        elif error.failure_class == INVALID_OUTPUT_FAILURE_CLASS and error.code != "OBSERVED_ACCEPTANCE_REJECTED":
            write_run_log(LOG_EVENT_REPLY_REJECTED, code=LOG_CODE_REPLY_INVALID)
        if case_run.calls is not None and not case_run.calls.settled:
            return case_run.finish(status=RUN_UNRESOLVED, failure="runner_error", code=error.code,
                                run_outcome=None, state_unknown=case_run.workflow.uses_state)
        status: Literal["failed", "timeout", "cancelled"] = (
            RUN_TIMED_OUT if error.failure_class == RUN_FAILURE_TIMEOUT else
            RUN_CANCELLED if error.failure_class == RUN_FAILURE_CANCELLED else RUN_FAILED)
        return case_run.finish(status=status, failure=error.failure_class, code=error.code, run_outcome=None,
                            planning_details=error.planning_details)
