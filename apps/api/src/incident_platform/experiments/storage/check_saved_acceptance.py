"""Check acceptance again against the original inputs."""

import asyncio

from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.inference.model import InferenceRequest
from incident_platform.inference.port import _abandon
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    AcceptanceResult,
    assess_full_output,
)
from incident_platform.output.acceptance_record import acceptance_record
from incident_platform.output.full_acceptance import (
    FullAcceptanceBinding,
    FullAttemptAcceptance,
    _AttemptSources,
    full_attempt_context,
)
from incident_platform.output.full_validator import VerificationClaim
from incident_platform.output.policy import acceptance_policy_hash
from incident_platform.state.model import IncidentState


class _RunAssessmentAgain:
    def __init__(self, binding: FullAcceptanceBinding) -> None:
        self.binding = binding
        self.results: list[AcceptanceResult] = []

    def record(self, result: AcceptanceResult) -> None:
        self.results.append(result)

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        task = asyncio.ensure_future(self.binding.assessor.assess(claims))
        try:
            async with asyncio.timeout(self.binding.bundle.assessor_timeout_ms / 1000):
                return await asyncio.shield(task)
        finally:
            _abandon(task)


async def check_saved_acceptance_again(
    observed: FullAttemptAcceptance, *, binding: FullAcceptanceBinding,
    request: InferenceRequest, records: tuple[AnyEvidenceRecord, ...],
    state: IncidentState | None, candidate: object,
) -> None:
    """Recompute against replayed inputs without changing original result or usage.

    Caller must independently verify the saved binding and replay the request,
    accepted evidence and State. Failure/cancellation are historical observations,
    not accepted output; the archive's structural verifier checks their lifecycle.
    """
    context = full_attempt_context(binding, request, records, state)
    if (acceptance_policy_hash(observed.bundle) != acceptance_policy_hash(binding.bundle)
        or observed.context != context):
        raise ExportIntegrityError("acceptance differs from saved replayed inputs")
    if observed.result is None or observed.result.outcome in (ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED):
        return
    assessment_check = _RunAssessmentAgain(binding)
    result = await assess_full_output(
        candidate, context, saved_state=state,
        source_reader=_AttemptSources(request.context.run_id, records, binding.source_reader),
        assessor=assessment_check, recorder=assessment_check, context_service=binding.context_service,
        evaluation_reader=binding.evaluation_reader,
    )
    saved = acceptance_record(request.context.run_id, request.context.incident_id, observed)
    checked = acceptance_record(
        request.context.run_id, request.context.incident_id,
        FullAttemptAcceptance(binding.bundle, context, result),
    )
    if saved.model_dump(mode="json") != checked.model_dump(mode="json"):
        raise ExportIntegrityError("the new check does not match the saved result")
