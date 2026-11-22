"""Actual DEV30 raw/State ingestion and four-arm observation-only execution.

All model/tool calls use the original owned reservation publishers. State roles,
routing decisions and terminal CAS remain owned by their PostgreSQL services.
An uncertain publication is never replayed as a fresh attempt here.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Literal

import rfc8785
from pydantic import JsonValue, ValidationError

from incident_platform.agents.roles import RoleId
from incident_platform.agents.state_session import role_actor
from incident_platform.contracts.errors import ArtifactRejectedError, violations_from_pydantic
from incident_platform.contracts.raw_evidence import bind_raw_evidence
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.b2_durable import DurableB2StateSession
from incident_platform.experiments.dev30_source_observations import (
    Dev30ObservedSources,
    Dev30SourceReadReceipt,
)
from incident_platform.experiments.observed_acceptance_integration import (
    OwnedObservedAcceptance,
    OwnedVerifierSupervisorTimeout,
)
from incident_platform.experiments.observed_call_integration import OwnedObservedCalls
from incident_platform.experiments.observed_native_archive import (
    ObservedExecutionRecord,
    ObservedNativeAttempt,
    ObservedPendingAttempt,
    ObservedToolRecord,
    observed_usage,
)
from incident_platform.experiments.observed_native_records import (
    ObservedB4DiagnosticRun,
    ObservedNativeConfig,
    ObservedNativeRun,
    ObservedRoleConfiguration,
    require_frozen_config,
)
from incident_platform.experiments.observed_planning_diagnostics import (
    planning_parse_rejection,
    planning_rejection,
    stored_planning_rejection,
)
from incident_platform.experiments.observed_requests import (
    reasoning_request,
    source_tool_round_limit,
)
from incident_platform.experiments.observed_runtime_types import (
    ObservedAttemptEnvironment,
    ObservedAttemptIds,
)
from incident_platform.experiments.owned_common_calls import OwnedCommonCalls, PendingCallCapture
from incident_platform.experiments.records import FailureClass
from incident_platform.experiments.runner import (
    _rejected_deliveries,
    _scenario_artifact,
    _utc_text,
    effective_seed,
    seed_support,
)
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext
from incident_platform.output.observed_deadline_diagnostics import verifier_budget
from incident_platform.output.common_model import CommonBasis
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.observed_acceptance import ObservedAcceptanceResult
from incident_platform.experiments.observed_planning_evidence import parse_owned_planning_candidate
from incident_platform.output.observed_model import ObservedStructuredOutput
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observed_records import observed_acceptance_record
from incident_platform.persistence.observed_role_journal import ObservedRoleJournal
from incident_platform.persistence.observed_role_records import (
    ObservedRoleProfile,
    ObservedRoleResponse,
    load_observed_role_response,
    observed_roles,
)
from incident_platform.persistence.observed_terminal_commands import ObservedTerminalStore
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import ReplayConfig
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import DeltaActor, SetRecommendation
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta
from incident_platform.tools.model import CancelledToolExecution, ToolExecution
from incident_platform.tracing.model import ConfigRefV8, TraceRecordV8
from incident_platform.tracing.session import TraceSession

PendingPublisher = Callable[[ObservedPendingAttempt], Awaitable[None]]
TerminalOutcome = Literal["accepted_recommendation", "information_required", "human_handoff", "policy_handoff"]


class _AttemptFailure(Exception):
    def __init__(
        self, code: str, failure_class: FailureClass = "runner_error", *,
        planning_details: dict[str, JsonValue] | None = None,
    ) -> None:
        super().__init__(code)
        self.code, self.failure_class = code, failure_class
        self.planning_details = planning_details


def _decode_named_role_completion(
    text: str, role_id: RoleId, *, request: InferenceRequest | None = None,
    owned_evidence: tuple[EvidenceSourceRef, ...] | None = None,
) -> tuple[ObservedStructuredOutput | None, ObservedRoleResponse | None]:
    """Match the journal's schema dispatch and retain only safe decoder details."""
    named_response = role_id != "planning"
    try:
        if not named_response:
            document = strict_json_loads(text)
            if isinstance(document, dict) and document.get("schema_id") == "structured_output":
                return parse_owned_planning_candidate(document, request=request, owned_evidence=owned_evidence), None
            named_response = True
        return None, load_observed_role_response(text)
    except (ArtifactRejectedError, ValueError, TypeError) as error:
        diagnostic_error = error
        if isinstance(error, ValidationError):
            diagnostic_error = StructuredOutputValidationError(
                tuple(violations_from_pydantic(error, max_violations=1)),
            )
        raise _AttemptFailure(
            "MODEL_ROLE_RESPONSE_INVALID", "invalid_output",
            planning_details=planning_parse_rejection(
                diagnostic_error, named_role_response=named_response,
            ),
        ) from error


def _trace(value: TraceSession) -> TraceRecordV8:
    actual = value.snapshot()
    if not isinstance(actual, TraceRecordV8):
        raise TypeError("original observed trace8 required")
    return actual


class _Attempt:
    def __init__(self, config: ObservedNativeConfig, pending: ObservedPendingAttempt,
                 environment: ObservedAttemptEnvironment, publish: PendingPublisher) -> None:
        require_frozen_config(config)
        self.config, self.pending, self.env, self.publish = config, pending, environment, publish
        reservation = pending.reservation
        if pending.execution_id is None:
            raise ValueError("original attempt requires a reserved execution identity")
        self.ids = ObservedAttemptIds(config.config_id, reservation.run_id, reservation.trace_id,
            pending.incident_id, pending.ingestion_trace_id, pending.execution_id,
            reservation.retry_of_run_id, pending.reference_b3_run_id)
        self.start = environment.monotonic()
        self.stage: Literal["reserved", "ingestion", "reasoning", "verification", "terminal", "publication", "unresolved"] = "reserved"
        self.context = RunContext(run_id=self.ids.run_id, trace_id=self.ids.trace_id,
            incident_id=self.ids.incident_id, state_version=None, role=None)
        self.trace = self._new_trace(self.ids.trace_id)
        self.ingestion_trace = self._new_trace(self.ids.ingestion_trace_id)
        self.installation = environment.sources_for(config, self.ids)
        self.builder: DurableB2StateSession | None = None
        self.sources: Dev30ObservedSources | None = None
        self.calls: OwnedObservedCalls | None = None
        self.prefix: tuple[PendingCallCapture, ...] = ()
        self.receipts: dict[str, Dev30SourceReadReceipt] = {}
        self.inputs: dict[str, bytes] = {}
        self.journals: dict[str, bytes] = {}
        self.terminal_artifacts: dict[str, bytes] = {}
        self.journal: ObservedRoleJournal | None = None
        self.acceptance: OwnedObservedAcceptance | None = None
        self.planning_call_id: str | None = None
        self.role_execution_id: str | None = None
        self.terminal_command_id: str | None = None
        self.current_basis: CommonBasis | None = None

    def _new_trace(self, trace_id: str) -> TraceSession:
        config = self.config
        return TraceSession(TraceRecordV8(schema_id="trace_record", schema_version="8.0.0",
            run_id=self.ids.run_id, trace_id=trace_id, incident_id=self.ids.incident_id,
            config=ConfigRefV8(schema_id="experiment_config", schema_version="8.0.0",
                               config_id=config.config_id, config_hash=config.config_hash),
            retry_of_run_id=self.ids.retry_of_run_id, capture_status="open",
            limits=config.common_factors.trace_limits, events=()),
            new_id=self.env.new_id, clock=self.env.clock, monotonic=self.env.monotonic)

    def _tools(self) -> tuple[ToolExecution | CancelledToolExecution, ...]:
        return self.calls.tools if self.calls is not None else ()

    def _execution(self) -> ObservedExecutionRecord:
        if self.sources is not None:
            self.receipts.update((receipt.receipt_id, receipt) for receipt in self.sources.source_receipts)
        if self.calls is not None:
            self.inputs.update(self.calls.retained_inputs)
        accepted = self.acceptance.observation if self.acceptance is not None else None
        return ObservedExecutionRecord(schema_id="common_execution", schema_version="3.0.0",
            run_id=self.ids.run_id, incident_id=self.ids.incident_id, call_prefix=self.prefix,
            tools=tuple(ObservedToolRecord(action_id=value.action_id, status=value.status,
                result=value.result, error_code=value.error_code, handler_invoked=value.handler_invoked)
                for value in self._tools()), source_receipts=tuple(self.receipts.values()),
            planning_call_id=accepted.planning_call_id if accepted else None,
            verifier_call_id=accepted.verifier_call_id if accepted else None,
            candidate=accepted.candidate if accepted else None,
            acceptance=observed_acceptance_record(accepted.context, accepted.result) if accepted else None)

    async def retain(self) -> None:
        execution = self._execution()
        self.pending = ObservedPendingAttempt.model_validate(self.pending.model_copy(update={
            "stage": self.stage, "execution": execution,
            "action_trace": _trace(self.trace), "ingestion_trace": _trace(self.ingestion_trace),
            "initial_snapshot_id": self.builder.snapshot_id if self.builder is not None else None,
            "current_basis": self.current_basis.state if isinstance(self.current_basis, StateOutputBasis) else None,
            "inputs": {key: value.decode() for key, value in self.inputs.items()},
            "journals": {key: value.decode() for key, value in self.journals.items()},
            "terminal_artifacts": {key: value.decode() for key, value in self.terminal_artifacts.items()},
            "reservation": self.pending.reservation.model_copy(update={"usage": observed_usage(self.prefix, self._tools())}),
        }))
        await self.publish(self.pending)

    async def capture_calls(self, prefix: tuple[PendingCallCapture, ...]) -> None:
        self.prefix = prefix
        await self.retain()

    async def capture_journal(self) -> None:
        if self.journal is not None:
            self.journals = await self.journal.artifacts(self.ids.execution_id)
        await self.retain()

    async def ingest(self) -> None:
        self.stage = "ingestion"
        await self.retain()
        specific = self.config.configuration_specific
        raw = None
        if self.config.configuration == "B1":
            supplied = self.env.raw_for(self.context)
            raw = await supplied if isinstance(supplied, Awaitable) else supplied
            if (raw.selection_key.run_id, raw.selection_key.incident_id) != (self.ids.run_id, self.ids.incident_id):
                raise ValueError("canonical raw owner differs from original reservation")
            sink = raw.sink
        else:
            if self.env.store is None or specific.initial_state_declarations is None:
                raise ValueError("State configuration requires its actual canonical storage/declarations")
            self.builder = DurableB2StateSession(specific.initial_state_declarations.build(
                run_id=self.ids.run_id, incident_id=self.ids.incident_id), store=self.env.store,
                actor=DeltaActor(kind="service", actor_id="b2-state-builder", role=None),
                new_id=self.env.new_id, created_at=lambda: _utc_text(self.env.clock()), trace=self.ingestion_trace)
            await self.builder.initialize()
            self.current_basis = StateOutputBasis(kind="state", state=bind_incident_state(self.builder.current_state))
            sink = self.builder
            await self.retain()
        source = self.pending.scenario
        seed = self.env.catalog.find(source.scenario_id, source.scenario_version)
        if seed is None:
            raise ValueError("original scenario is absent from installed canonical catalog")
        loaded = LoadedScenario(ScenarioRunContext(source.scenario_id, source.scenario_version,
            source.scenario_instance_id, source.evidence_variant, seed.path), source.events)
        ingestion_context = self.context.model_copy(update={"trace_id": self.ids.ingestion_trace_id})
        observed = self.installation.ingestion_sink(ingestion_context, source, sink)
        result = await _run_prepared_scenario(loaded, observed,
            ReplayConfig(datetime.fromisoformat(self.config.common_factors.replay.replay_origin), "unpaced"),
            clock=self.env.clock, monotonic=self.env.monotonic, new_run_id=lambda: self.ids.run_id)
        self.inputs["scenario-run"] = rfc8785.dumps(_scenario_artifact(result))
        if self.builder is not None:
            self.current_basis = StateOutputBasis(kind="state", state=bind_incident_state(self.builder.current_state))
        await self.retain()
        if result.execution_status != "completed" or _rejected_deliveries(result):
            raise _AttemptFailure("SCENARIO_INGESTION_FAILED", "scenario_failed")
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
        actual = OwnedCommonCalls(adapter=self.env.adapter_factory(self.config), limits=resources.limits,
            max_calls=resources.max_calls, trace=self.trace, publish=self.capture_calls,
            clock=self.env.clock, monotonic=self.env.monotonic)
        self.calls = OwnedObservedCalls(resources=resources, calls=actual, sources=self.sources,
                                        trace=self.trace, publish_sources=self.retain)
        if self.env.store is not None and self.config.configuration != "B1":
            roles = specific.roles if isinstance(specific, ObservedRoleConfiguration) else ()
            policy = specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None
            profile = ObservedRoleProfile(schema_id="owned_role_episode_profile", schema_version="5.0.0",
                config_id=self.config.config_id, config_hash=self.config.config_hash.value,
                configuration=self.config.configuration, roles=roles, orchestration=policy,
                max_agent_calls=resources.max_calls, bounds=self.config.common_factors.acceptance.policy)
            self.journal = ObservedRoleJournal(self.env.store, owner_id=self.env.owner_id,
                profile=profile, calls=self.calls, clock=lambda: _utc_text(self.env.clock()))
            assert isinstance(self.current_basis, StateOutputBasis)
            await self.journal.create(self.ids.execution_id, self.current_basis.state, self.ids.trace_id)
            self.role_execution_id = self.ids.execution_id
            await self.capture_journal()

    async def refresh_sources(self) -> None:
        assert self.journal is not None and self.calls is not None and self.sources is not None
        assert self.env.store is not None and isinstance(self.sources.basis, StateOutputBasis)
        state = await self.env.store.current_state(self.ids.run_id, self.ids.incident_id)
        if not isinstance(state, IncidentState):
            raise ValueError("role source refresh requires actual active canonical State")
        after = bind_incident_state(state)
        if after == self.sources.basis.state:
            return
        self._execution()  # Retain the prior owner's exact receipt inventory.
        context = self.context.model_copy(update={"state_version": after.state_version})
        fresh = await self.installation.state_sources(context, self.env.store, new_id=self.env.new_id)

        async def verified(before: StateBinding, current: StateBinding) -> None:
            assert self.journal is not None
            await self.journal.verify_transition(self.ids.execution_id, before, current)

        await self.calls.rebind_sources(sources=fresh, verify_transition=verified)
        self.sources, self.context, self.current_basis = fresh, context, fresh.basis
        await self.retain()

    async def reason(self, role_id: RoleId | None) -> None:
        assert self.calls is not None and self.sources is not None
        if len(self.calls.prefix) >= self.config.common_factors.resources.max_calls:
            raise _AttemptFailure("COMMON_CALL_BOUND", "inference_rejected")
        specific = self.config.configuration_specific
        role = next((item for item in specific.roles if item.role_id == role_id), None) if isinstance(specific, ObservedRoleConfiguration) else None
        if self.journal is not None:
            await self.journal.start_role(self.ids.execution_id, role_id)
            await self.capture_journal()
            await self.refresh_sources()
        bounds = specific.orchestration if isinstance(specific, ObservedRoleConfiguration) else None
        max_rounds = bounds.max_rounds_per_role if bounds else self.config.common_factors.resources.max_calls
        max_tool_rounds = source_tool_round_limit(self.config)
        tool_rounds = 0
        self.stage = "reasoning"
        for round_index in range(max_rounds):
            if len(self.calls.prefix) >= self.config.common_factors.resources.max_calls:
                raise _AttemptFailure("COMMON_CALL_BOUND", "inference_rejected")
            request, scope = await reasoning_request(self.config, sources=self.sources, calls=self.calls,
                call_id=self.env.new_id(), role=role, round_index=round_index, tool_rounds=tool_rounds)
            result = await self.calls.invoke(request, scope=scope)
            self._require_completed(result)
            if result.tool_requests:
                if tool_rounds >= max_tool_rounds:
                    await self.calls.decline_pending_tools(call_id=request.call_id)
                    raise _AttemptFailure("ROLE_TOOL_ROUND_BOUND", "inference_rejected")
                if len(self.calls.tools) >= self.config.source_tool_attempt_limit:
                    await self.calls.decline_pending_tools(call_id=request.call_id)
                    raise _AttemptFailure("COMMON_TOOL_ATTEMPT_BOUND", "inference_rejected")
                tools = await self.calls.consume_tools(call_id=request.call_id)
                tool_rounds += 1
                if any(tool.status != "succeeded" for tool in tools):
                    raise _AttemptFailure("SOURCE_TOOL_FAILED", "inference_rejected")
                continue
            if self.journal is None:
                self.planning_call_id = request.call_id
                return
            # Read ownership outside the model-content rejection boundary.
            active = (await self.sources.verified_state(self.sources.basis.state)
                      if isinstance(self.sources.basis, StateOutputBasis) else None)
            # Only model JSON/schema/content errors become known invalid output.
            # Owner, freshness, publication and commit failures remain unresolved.
            check = ("schema_constraint", ("role_response",))
            try:
                candidate = response = None
                if role_id is None:
                    candidate = self._planning_candidate(
                        result.completion_text or "", failure_code="MODEL_ROLE_RESPONSE_INVALID",
                    )
                else:
                    candidate, response = _decode_named_role_completion(
                        result.completion_text or "", role_id, request=request,
                        owned_evidence=self.sources.evidence_sources,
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
                    assert active is not None and bounds is not None
                    selected = next(item for item in observed_roles() if item.role_id == role_id)
                    if response.role_id != role_id:
                        check = ("role_identity_mismatch", ("role_response", "role_id"))
                        raise ValueError("model role response differs from request scope/bounds")
                    check = ("basis_identity_mismatch", ("role_response", "basis"))
                    if response.basis != bind_incident_state(active):
                        raise ValueError("model role response differs from request scope/bounds")
                    check = ("role_proposal_bound", ("role_response", "proposals"))
                    if len(response.proposals) > bounds.max_proposals_per_response:
                        raise ValueError("model role response differs from request scope/bounds")
                    for proposal in response.proposals:
                        check = ("role_proposal_permission", ("role_response", "proposals"))
                        delta = proposal.delta
                        if delta.actor != role_actor(selected) or any(change.op not in selected.allowed_operations for change in delta.changes) or any(
                            isinstance(change, SetRecommendation) and change.recommendation_verification.verification_status != "uncertain"
                            for change in delta.changes
                        ):
                            raise ValueError("model proposal exceeds role permissions")
                        check = ("role_state_delta_rejected", ("role_response", "proposals"))
                        active = apply_state_delta(active, delta)
            except (ArtifactRejectedError, ValueError, TypeError) as error:
                raise _AttemptFailure(
                    "MODEL_ROLE_RESPONSE_INVALID", "invalid_output",
                    planning_details=planning_rejection(*check),
                ) from error
            actual = await self.journal.consume_response(self.ids.execution_id, role_id, request.call_id,
                                                         calls=self.calls, sources=self.sources)
            await self.capture_journal()
            await self.refresh_sources()
            if actual.complete:
                if actual.candidate is not None:
                    self.planning_call_id = request.call_id
                return
        raise _AttemptFailure("ROLE_ROUND_BOUND", "inference_rejected")

    @staticmethod
    def _require_completed(result: InferenceResult) -> None:
        if result.status == "completed":
            return
        failure: FailureClass = ("timeout" if result.status == "timeout" else
                                "provider_error" if result.status == "provider_error" else
                                "cancelled" if result.status == "cancelled" else "inference_rejected")
        raise _AttemptFailure("ORIGINAL_INFERENCE_" + result.status.upper(), failure)

    def _planning_candidate(
        self, completion_text: str, *,
        failure_code: Literal["MODEL_PLANNING_OUTPUT_INVALID", "MODEL_ROLE_RESPONSE_INVALID"],
        request: InferenceRequest | None = None,
    ) -> ObservedStructuredOutput:
        """Classify invalid single-agent output without relaxing the owned basis."""
        assert self.sources is not None
        try:
            candidate = parse_owned_planning_candidate(
                completion_text, request=request, owned_evidence=self.sources.evidence_sources,
            )
        except (ArtifactRejectedError, ValueError, TypeError) as error:
            raise _AttemptFailure(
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
            raise _AttemptFailure(failure_code, "invalid_output", planning_details=mismatch)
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
            raise _AttemptFailure("ORIGINAL_PLANNING_CALL_UNAVAILABLE", "invalid_output")
        capture = next((item for item in self.calls.prefix if item.request.call_id == self.planning_call_id), None)
        original = capture.result if capture is not None else None
        if capture is None or not isinstance(original, InferenceResult) or original.completion_text is None:
            raise _AttemptFailure("MODEL_PLANNING_CONTENT_MISSING", "invalid_output")
        self._planning_candidate(original.completion_text, failure_code="MODEL_PLANNING_OUTPUT_INVALID", request=capture.request)
        if not self.sources.evaluations or not self.sources.delivered_receipt_ids:
            raise _AttemptFailure("MANDATORY_SOURCE_OBSERVATIONS_MISSING", "invalid_output")
        if len(self.calls.prefix) >= self.config.common_factors.resources.max_calls:
            raise _AttemptFailure("COMMON_CALL_BOUND", "inference_rejected")
        if self.journal is not None and self.config.configuration in ("B3", "B4"):
            await self.journal.start_role(self.ids.execution_id, "verification")
            await self.capture_journal()
        self.stage = "verification"
        self.acceptance = OwnedObservedAcceptance(calls=self.calls, sources=self.sources,
            policy=self.config.common_factors.acceptance, verifier=self.config.common_factors.verifier)
        replan_count = 0
        if isinstance(self.sources.basis, StateOutputBasis):
            replan_count = (await self.sources.verified_state(self.sources.basis.state)).routing_metadata.replan_count

        class Recorder:
            def record(self, result: ObservedAcceptanceResult) -> None:
                # The acceptance owner keeps the immutable original observation;
                # the enclosing publisher persists it after this call returns.
                return None

        result = await self.acceptance.accept(planning_call_id=self.planning_call_id,
            verifier_call_id=self.env.new_id(), replan_count=replan_count, recorder=Recorder())
        if self.journal is not None:
            await self.journal.finish_acceptance(self.ids.execution_id, acceptance=self.acceptance,
                                                  calls=self.calls, sources=self.sources)
            await self.capture_journal()
        await self.retain()
        if result.outcome not in ("accepted_recommendation", "information_required", "human_handoff"):
            raise _AttemptFailure("OBSERVED_ACCEPTANCE_" + result.outcome.upper(), "invalid_output")
        return result

    async def terminal(self, *, policy_stop: bool = False) -> TerminalOutcome:
        self.stage = "terminal"
        outcome = None
        if self.journal is not None:
            assert self.sources is not None
            store = ObservedTerminalStore(self.journal, sources=self.sources,
                clock=lambda: _utc_text(self.env.clock()), deriver=self.env.routing_deriver)
            await self.retain()
            outcome = await store.submit(self.ids.execution_id)
            self.terminal_command_id = outcome.command_id
            self.terminal_artifacts.update(await store.artifacts(self.ids.execution_id))
            await self.retain()
            if policy_stop:
                if outcome.disposition != "committed":
                    raise _AttemptFailure("POLICY_TERMINAL_NOT_COMMITTED")
                return "policy_handoff"
        if self.acceptance is None or self.acceptance.observation is None:
            raise _AttemptFailure("ORIGINAL_ACCEPTANCE_UNAVAILABLE")
        selected = self.acceptance.observation.result.outcome
        if selected not in ("accepted_recommendation", "information_required", "human_handoff"):
            raise _AttemptFailure("ACCEPTANCE_NOT_FINALIZABLE", "invalid_output")
        if self.journal is not None and selected != "information_required" and (outcome is None or outcome.disposition != "committed"):
            raise _AttemptFailure("ASSESSED_TERMINAL_NOT_COMMITTED")
        return selected

    async def run(self) -> TerminalOutcome:
        await self.ingest()
        if self.config.configuration in ("B1", "B2"):
            await self.reason(None)
            await self.verify()
            return await self.terminal()
        if self.config.configuration == "B3":
            roles: tuple[RoleId, ...] = ("situation_assessment", "evidence_checking", "sop_context_retrieval", "planning")
            for role in roles:
                await self.reason(role)
            await self.verify()
            return await self.terminal()
        assert self.journal is not None
        while True:
            route = await self.journal.route(self.ids.execution_id, self.env.routing_deriver, sources=self.sources)
            await self.capture_journal()
            if route.action == "a7":
                return await self.terminal(policy_stop=True)
            if route.action == "a6":
                return await self.terminal()
            if route.action == "a5":
                await self.verify()
            else:
                role_id: RoleId = {"a1": "situation_assessment", "a2": "evidence_checking",
                                   "a3": "sop_context_retrieval", "a4": "planning"}[route.action]
                await self.reason(role_id)

    def finish(self, *, status: Literal["completed", "failed", "timeout", "cancelled", "unresolved"],
               failure: FailureClass | None, code: str | None,
               terminal: TerminalOutcome | None, state_unknown: bool = False,
               planning_details: dict[str, JsonValue] | None = None,
               diagnostic: bool = False) -> ObservedNativeAttempt:
        self._execution()
        last = self.prefix[-1].result if self.prefix else None
        config, source = self.config, self.pending.scenario
        failure_details: dict[str, JsonValue] | None = None
        if failure is not None:
            failure_details = {"stage": self.stage, "code": code}
            if code in {"MODEL_PLANNING_OUTPUT_INVALID", "MODEL_ROLE_RESPONSE_INVALID"} and planning_details is not None:
                retained = stored_planning_rejection(planning_details)
                if retained is not None:
                    failure_details["planning_rejection"] = retained
        schema_id = "observed_b4_diagnostic_run" if diagnostic else "run_record"
        schema_version = "1.0.0" if diagnostic else "8.0.0"
        record_model = ObservedB4DiagnosticRun if diagnostic else ObservedNativeRun
        record = record_model.model_validate(dict(schema_id=schema_id, schema_version=schema_version,
            run_id=self.ids.run_id, config_id=config.config_id, config_hash=config.config_hash,
            shared_factors_fingerprint=config.shared_factors_fingerprint,
            suite_id=config.suite_id, batch_id=config.batch_id, configuration=config.configuration,
            dt_condition=config.dt_condition, scenario_id=source.scenario_id,
            scenario_version=source.scenario_version, scenario_instance_id=source.scenario_instance_id,
            evidence_variant=source.evidence_variant, repetition_index=config.repetition_index,
            trace_id=self.ids.trace_id, ingestion_trace_id=self.ids.ingestion_trace_id,
            incident_id=self.ids.incident_id, retry_of_run_id=self.ids.retry_of_run_id,
            reference_b3_run_id=self.ids.reference_b3_run_id,
            role_execution_id=self.role_execution_id, terminal_command_id=self.terminal_command_id,
            seed=effective_seed(last), seed_support=seed_support(last), started_at=self.pending.started_at,
            finished_at=_utc_text(self.env.clock()), duration_ms=max(0, int((self.env.monotonic() - self.start) * 1000)),
            execution_status=status, failure_class=failure,
            failure_details=failure_details,
            terminal_outcome=terminal,
            state_commit_status=("not_applicable" if config.configuration == "B1" else "unresolved" if state_unknown
                                 else "confirmed_durable" if self.current_basis is not None else "not_started"),
            final_basis=None if state_unknown else self.current_basis,
            acceptance_basis=(self.acceptance.observation.context.basis
                              if self.acceptance is not None and self.acceptance.observation is not None else None),
            usage=observed_usage(self.prefix, self._tools())))
        return ObservedNativeAttempt(record, source, _trace(self.trace), _trace(self.ingestion_trace),
            self.prefix, self._tools(), tuple(self.receipts.values()),
            self.acceptance.observation if self.acceptance is not None else None,
            dict(self.inputs), dict(self.journals), dict(self.terminal_artifacts))


async def run_observed_attempt(config: ObservedNativeConfig, pending: ObservedPendingAttempt,
                               environment: ObservedAttemptEnvironment, *,
                               publish: PendingPublisher) -> ObservedNativeAttempt:
    """Fresh original attempt only; interrupted execution is never restarted here."""
    return await _run_original_owned_attempt(config, pending, environment, publish=publish, diagnostic=False)


async def run_b4_diagnostic_attempt(config: ObservedNativeConfig, pending: ObservedPendingAttempt,
                                    environment: ObservedAttemptEnvironment, *,
                                    publish: PendingPublisher) -> ObservedNativeAttempt:
    """Run original owned B4 only, without claiming a B3 run or archive admission."""
    if config.configuration != "B4" or pending.reference_b3_run_id is not None:
        raise ValueError("independent B4 diagnostic requires a B4 config with no B3 run reference")
    return await _run_original_owned_attempt(config, pending, environment, publish=publish, diagnostic=True)


async def _run_original_owned_attempt(config: ObservedNativeConfig, pending: ObservedPendingAttempt,
                                      environment: ObservedAttemptEnvironment, *, publish: PendingPublisher,
                                      diagnostic: bool) -> ObservedNativeAttempt:
    owner = _Attempt(config, pending, environment, publish)
    try:
        terminal = await owner.run()
        return owner.finish(status="completed", failure=None, code=None, terminal=terminal, diagnostic=diagnostic)
    except asyncio.CancelledError:
        # The caller retains the original pending checkpoint. A process-local
        # supervisor cannot assert whether an interrupted external commit settled.
        raise
    except PersistenceError as error:
        if error.code not in ("COMMIT_OUTCOME_UNKNOWN", "STORAGE_CLEANUP_FAILED"):
            raise
        return owner.finish(status="unresolved", failure="runner_error", code=error.code,
                            terminal=None, state_unknown=config.configuration != "B1", diagnostic=diagnostic)
    except OwnedVerifierSupervisorTimeout as error:
        if error.published_tail is not None:
            code = ("VERIFIER_SUPERVISOR_TIMEOUT_POST_RESULT" if error.published_tail == "post_result"
                    else "VERIFIER_SUPERVISOR_TIMEOUT")
            return owner.finish(status="timeout", failure="timeout", code=code, terminal=None, diagnostic=diagnostic)
        return owner.finish(status="unresolved", failure="runner_error", code="VERIFIER_CANCEL_PUBLICATION_UNRESOLVED",
                            terminal=None, state_unknown=config.configuration != "B1", diagnostic=diagnostic)
    except _AttemptFailure as error:
        if owner.calls is not None and not owner.calls.settled:
            return owner.finish(status="unresolved", failure="runner_error", code=error.code,
                                terminal=None, state_unknown=config.configuration != "B1", diagnostic=diagnostic)
        status: Literal["failed", "timeout", "cancelled"] = (
            "timeout" if error.failure_class == "timeout" else
            "cancelled" if error.failure_class == "cancelled" else "failed")
        return owner.finish(status=status, failure=error.failure_class, code=error.code, terminal=None,
                            planning_details=error.planning_details, diagnostic=diagnostic)
