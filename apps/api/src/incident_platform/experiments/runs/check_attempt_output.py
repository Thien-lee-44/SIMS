"""Check a saved plan against its sources and run independent verification."""

import asyncio
from dataclasses import dataclass
from typing import Literal, Never

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.experiments.runs.model_calls import CaseModelCalls
from incident_platform.experiments.sources.source_reads import CaseSourceReader
from incident_platform.inference.model import (
    CALL_CANCELLED,
    CALL_COMPLETED,
    InferenceRequest,
    InferenceResult,
    RunContext,
)
from incident_platform.output.check_source_claims import (
    ObservedVerifierProfile,
    RunClaimVerifier,
    observed_verifier_identity,
)
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.output.planning_evidence import read_planning_candidate
from incident_platform.output.policy import ExecutionCounts
from incident_platform.output.source_output_checks import (
    ObservedAcceptanceBinding,
    ObservedAcceptanceResult,
    ObservedRecorder,
    assess_observed_output,
)
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    ObservedOutputContext,
)
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    RAW_EVIDENCE_TRACE_BASIS,
    AgentActor,
    AvailableInput,
    InputRef,
    RawEvidenceBasis,
    RoleRef,
    StateBasis,
)

# This is a publication-only grace, not an extension of model inference.
_CANCELLED_VERIFIER_PUBLICATION_GRACE_S = 2.0


class VerifierWaitTimeout(Exception):
    def __init__(self, *, published_tail: Literal["provider_cancelled", "post_result"] | None) -> None:
        super().__init__("original verifier supervisor deadline expired")
        self.published_tail = published_tail


@dataclass(frozen=True)
class ObservedAcceptanceObservation:
    """Original transient observation; not independently portable acceptance authority."""

    planning_call_id: str
    verifier_call_id: str | None
    candidate: ObservedStructuredOutput
    context: ObservedOutputContext
    result: ObservedAcceptanceResult


class CaseOutputCheck:
    """Check a reply against the rules before calling the verifier."""

    def __init__(
        self, *, calls: CaseModelCalls, sources: CaseSourceReader,
        policy: ObservedAcceptancePolicy, verifier: ObservedVerifierProfile,
    ) -> None:
        self._calls, self._sources = calls, sources
        self._policy = ObservedAcceptancePolicy.model_validate(policy)
        self._verifier = ObservedVerifierProfile.model_validate(verifier)
        if self._policy.assessor != observed_verifier_identity(self._verifier):
            raise ValueError("observed verifier differs from checked acceptance policy")
        resources = calls.resources
        if any(getattr(resources, field) != getattr(self._verifier, field)
               for field in ("model", "settings", "limits", "timeout_ms")):
            raise ValueError("observed verifier differs from installed reasoning resources")
        if self._policy.policy.max_agent_calls != resources.max_calls:
            raise ValueError("observed acceptance and installed call reservation limits differ")
        self._started = False
        self.observation: ObservedAcceptanceObservation | None = None

    async def accept(
        self, *, planning_call_id: str, verifier_call_id: str,
        replan_count: int, recorder: ObservedRecorder,
    ) -> ObservedAcceptanceResult:
        if self._started:
            raise ValueError("original observed acceptance cannot be repeated")
        self._started = True
        calls, sources = self._calls, self._sources
        calls.require_current_sources(sources)
        await calls.verify_call_selection(planning_call_id)
        call_record = next((item for item in calls.prefix if item.request.call_id == planning_call_id), None)
        original = call_record.result if call_record is not None else None
        if call_record is None or not isinstance(original, InferenceResult) or original.status != CALL_COMPLETED:
            raise ValueError("observed acceptance requires original completed planning call")
        if original.tool_requests or original.completion_text is None:
            raise ValueError("observed planning call has no final candidate content")
        candidate = read_planning_candidate(
            original.completion_text, request=call_record.request, received_evidence=sources.evidence_sources,
        )
        prefix = calls.prefix
        context = ObservedOutputContext(
            schema_id="source_checked_output_context",
            run_id=sources.context.run_id, incident_id=sources.context.incident_id,
            basis=sources.basis, evidence_sources=sources.evidence_sources,
            sop_evaluations=sources.evaluations, dt_contexts=sources.context_references,
            source_receipt_ids=sources.delivered_receipt_ids,
            counts=ExecutionCounts(
                retrieval_count=sum(tool.handler_invoked for tool in calls.tools),
                replan_count=replan_count,
                agent_call_count=sum(call_record.result.adapter_invoked for call_record in prefix
                                     if call_record.result is not None),
            ),
            bundle=self._policy,
        )
        runtime = RunContext(
            run_id=context.run_id, trace_id=sources.context.trace_id,
            incident_id=context.incident_id,
            state_version=context.basis.state.state_version if context.basis.kind == "state" else None,
            role=ROLE_VERIFICATION,
        )
        verifier_started = False

        async def invoke(request: InferenceRequest) -> InferenceResult:
            nonlocal verifier_started
            if verifier_started:
                raise ValueError("observed verifier cannot dispatch twice")
            verifier_started = True
            if calls.prefix != prefix:
                raise ValueError("original call prefix changed before observed verification")
            reference = AvailableInput(status="available", reference=InputRef(
                input_id=request.call_id, representation="inference_request",
            ))
            basis = (StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=context.basis.state)
                     if context.basis.kind == "state" else
                     RawEvidenceBasis(kind=RAW_EVIDENCE_TRACE_BASIS, state_version=None, input=reference))
            return await calls.invoke(request, scope=InferenceTraceScope(
                actor=AgentActor(kind="agent", agent_id="observed-common-verifier",
                                 role=RoleRef(role_id=ROLE_VERIFICATION, role_version=self._verifier.implementation)),
                basis=basis, request_input=reference,
                parent_action_id=None, retry_of_action_id=None,
            ))

        assessor = RunClaimVerifier(
            profile=self._verifier, call_id=verifier_call_id, run_context=runtime,
            candidate=candidate, context=context, call_installed_verifier=invoke,
        )
        async def classify_timeout(task: asyncio.Future[object]) -> Never:
            # The supervisor has already cancelled this assessor.
            # Stop waiting at the deadline even if the call keeps running.
            if not task.done():
                await asyncio.wait((task,), timeout=_CANCELLED_VERIFIER_PUBLICATION_GRACE_S)
            actual = calls.prefix
            published_tail: Literal["provider_cancelled", "post_result"] | None = None
            if (task.cancelled() and verifier_started and calls.timeout_tail_published(verifier_call_id)
                and len(actual) == len(prefix) + 1 and actual[:-1] == prefix
                and actual[-1].request.call_id == verifier_call_id):
                result = actual[-1].result
                if result is not None and not result.tool_requests:
                    if result.status == CALL_CANCELLED:
                        published_tail = "provider_cancelled"
                    # The provider result was durably published before the
                    # interrupted source age and access check. This is a timeout
                    # record only. It proves neither completed verification nor the ability to reopen the run.
                    elif result.status == CALL_COMPLETED:
                        published_tail = "post_result"
            raise VerifierWaitTimeout(published_tail=published_tail)

        output_check = self

        class SettledRecorder:
            def record(self, result: ObservedAcceptanceResult) -> None:
                calls.require_current_sources(sources)
                actual = calls.prefix
                if actual[:len(prefix)] != prefix or len(actual) != len(prefix) + int(verifier_started):
                    raise ValueError("observed acceptance call prefix changed")
                output_check.observation = ObservedAcceptanceObservation(
                    planning_call_id, verifier_call_id if verifier_started else None,
                    candidate, context, result,
                )
                recorder.record(result)

        return await assess_observed_output(
            candidate, context,
            binding=ObservedAcceptanceBinding(self._policy, observed_verifier_identity(self._verifier),
                                               assessor, sources),
            recorder=SettledRecorder(), on_assessor_timeout=classify_timeout,
        )
