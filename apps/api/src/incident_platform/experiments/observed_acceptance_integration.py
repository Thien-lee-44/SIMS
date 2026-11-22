"""Output4 acceptance tail from actual owned planning and verifier invocations.

This does not convert output3, import accepted results, write terminal State or
produce native run6/manifest5 records. It supplies the common fresh-verifier
boundary for a successor role/terminal owner without changing legacy readers.
"""

import asyncio
from dataclasses import dataclass
from typing import Literal, Never

from incident_platform.experiments.dev30_source_observations import Dev30ObservedSources
from incident_platform.experiments.observed_call_integration import OwnedObservedCalls
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext
from incident_platform.output.full_validator import ExecutionCounts
from incident_platform.output.observed_acceptance import (
    ObservedAcceptanceBinding,
    ObservedAcceptanceResult,
    ObservedRecorder,
    assess_observed_output,
)
from incident_platform.output.observed_context import (
    ObservedAcceptancePolicy,
    ObservedOutputContext,
)
from incident_platform.experiments.observed_planning_evidence import parse_owned_planning_candidate
from incident_platform.output.observed_model import ObservedStructuredOutput
from incident_platform.output.observed_verifier import (
    ObservedVerifierProfile,
    OwnedObservedAssessor,
    observed_verifier_identity,
)
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    InputRef,
    RawEvidenceBasis,
    RoleRef,
    StateBasis,
)


# This is a publication-only grace, not an extension of model inference.
_CANCELLED_VERIFIER_PUBLICATION_GRACE_S = 2.0


class OwnedVerifierSupervisorTimeout(Exception):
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


class OwnedObservedAcceptance:
    """One attempt tail; deterministic rejection dispatches no verifier."""

    def __init__(
        self, *, calls: OwnedObservedCalls, sources: Dev30ObservedSources,
        policy: ObservedAcceptancePolicy, verifier: ObservedVerifierProfile,
    ) -> None:
        self._calls, self._sources = calls, sources
        self._policy = ObservedAcceptancePolicy.model_validate(policy)
        self._verifier = ObservedVerifierProfile.model_validate(verifier)
        if self._policy.assessor != observed_verifier_identity(self._verifier):
            raise ValueError("observed verifier differs from frozen acceptance policy")
        resources = calls.resources
        if any(getattr(resources, field) != getattr(self._verifier, field)
               for field in ("model", "settings", "limits", "timeout_ms")):
            raise ValueError("observed verifier differs from installed reasoning resources")
        if self._policy.policy.max_agent_calls != resources.max_calls:
            raise ValueError("observed acceptance and installed call reservation bounds differ")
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
        calls.require_source_owner(sources)
        await calls.verify_call_selection(planning_call_id)
        capture = next((item for item in calls.prefix if item.request.call_id == planning_call_id), None)
        original = capture.result if capture is not None else None
        if capture is None or not isinstance(original, InferenceResult) or original.status != "completed":
            raise ValueError("observed acceptance requires original completed planning call")
        if original.tool_requests or original.completion_text is None:
            raise ValueError("observed planning call has no final candidate content")
        candidate = parse_owned_planning_candidate(
            original.completion_text, request=capture.request, owned_evidence=sources.evidence_sources,
        )
        prefix = calls.prefix
        context = ObservedOutputContext(
            schema_id="output_acceptance_context", schema_version="2.0.0",
            run_id=sources.context.run_id, incident_id=sources.context.incident_id,
            basis=sources.basis, evidence_sources=sources.evidence_sources,
            sop_evaluations=sources.evaluations, dt_contexts=sources.context_references,
            source_receipt_ids=sources.delivered_receipt_ids,
            counts=ExecutionCounts(
                retrieval_count=sum(tool.handler_invoked for tool in calls.tools),
                replan_count=replan_count,
                agent_call_count=sum(capture.result.adapter_invoked for capture in prefix
                                     if capture.result is not None),
            ),
            bundle=self._policy,
        )
        runtime = RunContext(
            run_id=context.run_id, trace_id=sources.context.trace_id,
            incident_id=context.incident_id,
            state_version=context.basis.state.state_version if context.basis.kind == "state" else None,
            role="verification",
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
            basis = (StateBasis(kind="incident_state", state=context.basis.state)
                     if context.basis.kind == "state" else
                     RawEvidenceBasis(kind="raw_evidence", state_version=None, input=reference))
            return await calls.invoke(request, scope=InferenceTraceScope(
                actor=AgentActor(kind="agent", agent_id="observed-common-verifier",
                                 role=RoleRef(role_id="verification", role_version=self._verifier.implementation)),
                basis=basis, request_input=reference,
                parent_action_id=None, retry_of_action_id=None,
            ))

        assessor = OwnedObservedAssessor(
            profile=self._verifier, call_id=verifier_call_id, run_context=runtime,
            candidate=candidate, context=context, invoke_owned_verifier=invoke,
        )
        async def classify_timeout(task: asyncio.Future[object]) -> Never:
            # The supervisor has already cancelled the exact owned assessor.
            # Do not wait for unbounded cancellation or inspect a late response.
            if not task.done():
                await asyncio.wait((task,), timeout=_CANCELLED_VERIFIER_PUBLICATION_GRACE_S)
            actual = calls.prefix
            published_tail: Literal["provider_cancelled", "post_result"] | None = None
            if (task.cancelled() and verifier_started and calls.timeout_tail_published(verifier_call_id)
                and len(actual) == len(prefix) + 1 and actual[:-1] == prefix
                and actual[-1].request.call_id == verifier_call_id):
                result = actual[-1].result
                if result is not None and not result.tool_requests:
                    if result.status == "cancelled":
                        published_tail = "provider_cancelled"
                    # The provider result was durably published before the
                    # interrupted read-only freshness check. This is a timeout
                    # record only, not successful verification or owner reuse.
                    elif result.status == "completed":
                        published_tail = "post_result"
            raise OwnedVerifierSupervisorTimeout(published_tail=published_tail)

        owner = self

        class SettledRecorder:
            def record(self, result: ObservedAcceptanceResult) -> None:
                calls.require_source_owner(sources)
                actual = calls.prefix
                if actual[:len(prefix)] != prefix or len(actual) != len(prefix) + int(verifier_started):
                    raise ValueError("observed acceptance call prefix changed")
                owner.observation = ObservedAcceptanceObservation(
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
