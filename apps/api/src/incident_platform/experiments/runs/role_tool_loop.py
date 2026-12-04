"""Run a role's tools within the call limit, then check its output."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from typing import Literal

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.experiments.inputs.tool_execution_settings import SingleAgentResources
from incident_platform.experiments.runs.call_history import ModelCallRunner
from incident_platform.experiments.runs.check_tool_output import observe_common_acceptance
from incident_platform.experiments.runs.tool_loop import CommonToolLoop, _ObservedAcceptance
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceRequest,
    InferenceResult,
    ModelIdentity,
    RunContext,
)
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonRecorder,
)
from incident_platform.output.reference_output_context import (
    CommonAcceptancePolicy,
    CommonOutputContext,
    parse_common_output,
)
from incident_platform.output.shared_verifier import (
    VERIFIER_VERSION,
    NeutralVerifierProfile,
    SharedClaimVerifier,
    verifier_identity,
)
from incident_platform.tools.application import ToolApplication, ToolTurn
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    ExecutionBasis,
    InputRef,
    RawEvidenceBasis,
    RoleRef,
)
from incident_platform.tracing.session import TraceSession


class NeutralToolLoop(CommonToolLoop):
    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_call_runner", "_verifier", "_model", "_settings", "_resources", "_policy", "_trace", "_application", "_context"} and hasattr(self, name):
            raise ValueError("actual neutral loop installation changed")
        super().__setattr__(name, value)

    def __init__(self, *, configuration: Literal["B1", "B2"], context: RunContext,
                 resources: SingleAgentResources, model: ModelIdentity, settings: GenerationSettings,
                 acceptance_policy: CommonAcceptancePolicy, timeout_ms: int, adapter: InferenceAdapter,
                 application: ToolApplication, trace: TraceSession, recorder: CommonRecorder,
                 new_id: Callable[[], str], clock: Callable[[], datetime], monotonic: Callable[[], float],
                 call_runner: ModelCallRunner, verifier: NeutralVerifierProfile) -> None:
        super().__init__(configuration=configuration, context=context, resources=resources, model=model,
            settings=settings, acceptance_policy=acceptance_policy, timeout_ms=timeout_ms,
            adapter=adapter, application=application, trace=trace, recorder=recorder, new_id=new_id,
            clock=clock, monotonic=monotonic)
        self._call_runner = call_runner
        self._verifier = NeutralVerifierProfile.model_validate(copy_source_values(verifier))
        if (write_model_json(self._verifier.model) != write_model_json(model) or write_model_json(self._verifier.settings) != write_model_json(settings)
            or write_model_json(self._verifier.limits) != write_model_json(resources.inference_limits)
            or self._verifier.timeout_ms != timeout_ms
            or write_model_json(verifier_identity(self._verifier)) != write_model_json(acceptance_policy.assessor)):
            raise ValueError("neutral verifier differs from actual common reasoning resources")
        self.verifier_request: InferenceRequest | None = None
        self.verifier_result: InferenceResult | None = None

    async def _verify_current(self, original: CommonOutputContext) -> None:
        self._call_runner.require_installation(limits=self._resources.inference_limits,
            max_calls=self._resources.max_calls, provider=self._model.provider, trace=self._trace)
        if write_model_json(original.bundle) != write_model_json(self._policy):
            raise ValueError("actual source context differs from checked common acceptance")
        await super()._verify_current(original)

    async def _invoke_request(self, request: InferenceRequest, scope: InferenceTraceScope,
                              context: CommonOutputContext) -> InferenceResult:
        async def current() -> None:
            await self._verify_current(context)

        try:
            result = await self._call_runner.invoke(request, scope=scope, verify_current=current)
        except (Exception, asyncio.CancelledError):
            prefix = self._call_runner.prefix
            if prefix and prefix[-1].request.call_id == request.call_id and prefix[-1].result is not None:
                self.record(prefix[-1].result)
            raise
        self.record(result)
        return result

    async def _accept_candidate(self, candidate: str, context: CommonOutputContext,
                                turn: ToolTurn, basis: ExecutionBasis,
                                reference: InputRef) -> CommonAcceptanceResult:
        output = parse_common_output(candidate)
        state_version = context.basis.state.state_version if context.basis.kind == "state" else None
        runtime = RunContext(run_id=context.run_id, incident_id=context.incident_id,
            trace_id=self._context.trace_id, state_version=state_version, role=ROLE_VERIFICATION)

        async def current() -> None:
            await self._verify_current(context)

        async def invoke(request: InferenceRequest) -> InferenceResult:
            if self.verifier_request is not None:
                raise ValueError("original neutral verifier cannot be repeated")
            self.verifier_request = InferenceRequest.model_validate(copy_source_values(request))
            from incident_platform.experiments.storage.replay_roles import typed_bytes
            self._inputs[request.call_id + ":inference_request"] = typed_bytes(request)
            input_ref = InputRef(input_id=request.call_id, representation="inference_request")
            verifier_basis = basis.model_copy(update={"input": AvailableInput(status="available", reference=input_ref)}) if isinstance(basis, RawEvidenceBasis) else basis
            verifier_scope = InferenceTraceScope(actor=AgentActor(kind="agent", agent_id="common-verifier",
                role=RoleRef(role_id=ROLE_VERIFICATION, role_version=VERIFIER_VERSION)), basis=verifier_basis,
                request_input=AvailableInput(status="available", reference=InputRef(
                    input_id=request.call_id, representation="inference_request")),
                parent_action_id=None, retry_of_action_id=None)
            try:
                result = await self._call_runner.invoke(request, scope=verifier_scope, verify_current=current)
            except (Exception, asyncio.CancelledError):
                prefix = self._call_runner.prefix
                if prefix and prefix[-1].request.call_id == request.call_id:
                    self.verifier_result = prefix[-1].result
                raise
            self.verifier_result = result
            return result

        assessor = SharedClaimVerifier(profile=self._verifier, call_id=self._new_id(),
            run_context=runtime, candidate=output, context=context, call_installed_verifier=invoke)
        binding = CommonAcceptanceBinding(context.bundle, verifier_identity(self._verifier), assessor,
                                          turn.acceptance.sources)
        installed = replace(turn, acceptance=binding)
        call_runner = self._call_runner

        class SettledAcceptance(_ObservedAcceptance):
            def record(self, result: CommonAcceptanceResult) -> None:
                # If saving a model call is still unconfirmed, keep the attempt
                # open so it can be checked before any assessed result is saved.
                call_runner.require_settled()
                super().record(result)

        self._acceptance = SettledAcceptance(context, self._recorder)
        return await observe_common_acceptance(candidate, context, binding=installed.acceptance,
            recorder=self._acceptance, trace=self._trace, basis=basis, candidate=reference,
            saved_state=installed.saved_state, verify_current=current)
