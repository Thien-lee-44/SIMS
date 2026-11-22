"""Executable common acceptance uses fresh independent judgments, never self approval."""

import asyncio
from copy import deepcopy
from dataclasses import replace
from typing import Literal

import pytest
from full_output_fixtures import CurrentEvaluations, fixture
from sop_engine_fixtures import History
from test_full_output_validation import valid_case

from incident_platform.contracts.artifact_references import EvaluationRef
from incident_platform.output import AcceptanceResult, assess_full_output, verify_claims
from incident_platform.output.full_validator import VerificationClaim


class Recorder:
    def __init__(self) -> None:
        self.results: list[AcceptanceResult] = []

    def record(self, result: AcceptanceResult) -> None:
        self.results.append(result)


@pytest.mark.asyncio
async def test_current_candidate_uses_common_acceptance_without_history_promotion() -> None:
    value = fixture()
    owner = CurrentEvaluations(value)
    value.sources.history = History()
    assessor = SyntheticAssessor()
    recorder = Recorder()
    result = await assess_full_output(
        value.output, value.context, retained_state=value.state,
        source_reader=value.sources, evaluation_owner=owner,
        assessor=assessor, recorder=recorder,
    )
    assert result.is_accepted and len(assessor.calls) == 1
    assert recorder.results == [result] and not value.sources.history.evaluations


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_current_owner_failure_cannot_accept_or_leak(cancel: bool) -> None:
    value = fixture()
    assessor = SyntheticAssessor()
    recorder = Recorder()

    class BrokenOwner:
        def load(self, reference: EvaluationRef) -> bytes | None:
            if cancel:
                raise asyncio.CancelledError("PRIVATE owner cancellation")
            raise RuntimeError("PRIVATE owner error")

    async def attempt() -> AcceptanceResult:
        return await assess_full_output(
            value.output, value.context, retained_state=value.state,
            source_reader=value.sources, evaluation_owner=BrokenOwner(),
            assessor=assessor, recorder=recorder,
        )

    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await attempt()
    else:
        assert (await attempt()).outcome == "failed"
    assert not assessor.calls
    assert recorder.results[0].outcome == ("cancelled" if cancel else "failed")
    assert "PRIVATE" not in str(recorder.results)


class SyntheticAssessor:
    """Independent test policy checks synthetic statements/templates against actual bodies.

    This deliberately finite test assessor is not a production domain verifier.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[VerificationClaim, ...]] = []

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        self.calls.append(claims)
        judgments = []
        for claim in claims:
            if claim.claim_id == "assessment-summary":
                status = (
                    "supported"
                    if claim.statement == "NON-OPERATIONAL synthetic evaluation." and claim.evidence
                    else "unsupported"
                )
            elif claim.claim_id == "claim-assessment":
                status = (
                    "supported"
                    if claim.statement == "The synthetic flag is true."
                    and any(
                        record.payload.get("samples")
                        and record.payload["samples"][0]["flag"] is True
                        for record in claim.evidence
                    )
                    else "unsupported"
                )
            else:
                status = (
                    "supported"
                    if any(
                        template.description == claim.statement
                        for sop in claim.sops
                        for step in sop.steps
                        for template in step.action_templates
                    )
                    else "unsupported"
                )
            judgments.append(
                {
                    "claim_id": claim.claim_id,
                    "status": status,
                    "reason": "Independent synthetic source/body comparison.",
                    "evidence_refs": claim.original.evidence_refs,
                    "sop_refs": claim.original.sop_refs,
                    "digital_twin_refs": claim.original.digital_twin_refs,
                }
            )
        return judgments


class ResponseAssessor:
    def __init__(self, response: object) -> None:
        self.response = response

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        return self.response


def judgments(
    claims: tuple[VerificationClaim, ...],
    status: Literal["supported", "unsupported", "uncertain"] = "supported",
) -> list[dict[str, object]]:
    return [
        {
            "claim_id": c.claim_id,
            "status": status,
            "reason": "Explicit test judgment.",
            "evidence_refs": c.original.evidence_refs,
            "sop_refs": c.original.sop_refs,
            "digital_twin_refs": c.original.digital_twin_refs,
        }
        for c in claims
    ]


@pytest.mark.asyncio
async def test_real_sources_and_independent_judgments_accept_final() -> None:
    value = fixture()
    assessor = SyntheticAssessor()
    recorder = Recorder()
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=assessor,
        recorder=recorder,
    )
    assert result.is_accepted and result.output is not None
    assert result.verification is not None and result.verification.all_supported
    assert [c.claim_id for c in assessor.calls[0]] == [
        "claim-assessment",
        "claim-action",
        "assessment-summary",
    ]
    assert assessor.calls[0][0].evidence[0].payload["samples"][0]["flag"] is True
    assert assessor.calls[0][1].sops[0].steps[0].action_templates
    assert recorder.results == [result]


@pytest.mark.asyncio
async def test_existing_citation_cannot_make_unsupported_claim_accepted() -> None:
    value = fixture()
    value.output["assessment"]["claims"][0]["statement"] = "The synthetic flag is false."
    assert value.validate().is_valid  # Existing citations alone do not prove the statement.
    recorder = Recorder()
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=SyntheticAssessor(),
        recorder=recorder,
    )
    assert result.outcome == "human_handoff" and not result.is_accepted and result.output is None
    assert (
        result.verification is not None and result.verification.judgments[0].status == "unsupported"
    )
    assert result.operator_decision_requested == value.context.handoff_decision_requested


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["unsupported", "uncertain"])
async def test_every_material_action_must_be_supported(status: str) -> None:
    value = fixture()
    claims = value.validate().claims
    response = judgments(claims)
    response[1]["status"] = status
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=ResponseAssessor(response),
        recorder=Recorder(),
    )
    assert result.outcome == "human_handoff" and result.output is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,expected",
    [
        ("retained_missing", "information_required"),
        ("handoff_known", "human_handoff"),
        ("raw_evidence", "human_handoff"),
    ],
)
async def test_all_three_terminal_outcomes_and_raw_no_hidden_state(
    name: str, expected: str
) -> None:
    value = valid_case(name)
    claims = value.validate().claims
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=ResponseAssessor(judgments(claims)),
        recorder=Recorder(),
    )
    assert result.outcome == expected and not result.is_accepted
    assert result.output is not None
    if name == "raw_evidence":
        assert value.state is None and result.basis.kind == "raw_evidence"


@pytest.mark.asyncio
async def test_deterministic_rejection_does_not_call_assessor() -> None:
    value = fixture()
    value.output["trusted"] = True
    assessor = SyntheticAssessor()
    recorder = Recorder()
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=assessor,
        recorder=recorder,
    )
    assert result.outcome == "rejected" and result.violations and not assessor.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "duplicate",
        "extra",
        "unsupported_status",
        "non_object",
        "unknown_field",
        "unsupported_ref",
        "duplicate_sop_ref",
        "unsourced_support",
        "broken_metadata",
    ],
)
async def test_verifier_rejects_incomplete_or_fabricated_result(kind: str) -> None:
    value = fixture()
    claims = value.validate().claims
    response: object = judgments(claims)
    assert isinstance(response, list)
    if kind == "missing":
        response.pop()
    elif kind == "duplicate":
        response.append(deepcopy(response[0]))
    elif kind == "extra":
        response.append(deepcopy(response[0]) | {"claim_id": "undelivered"})
    elif kind == "unsupported_status":
        response[0]["status"] = "approved"
    elif kind == "non_object":
        response = "supported"
    elif kind == "unknown_field":
        response[0]["trusted"] = True
    elif kind == "unsupported_ref":
        response[0]["evidence_refs"] = [
            claims[0].original.evidence_refs[0].model_copy(update={"evidence_id": "undelivered"})
        ]
    elif kind == "duplicate_sop_ref":
        response[1]["sop_refs"] *= 2
    elif kind == "unsourced_support":
        response[0].update(evidence_refs=[], sop_refs=[], digital_twin_refs=[])
    elif kind == "broken_metadata":
        from incident_platform.output import ClaimJudgment

        model = ClaimJudgment.model_validate(response[0])
        object.__delattr__(model, "__pydantic_extra__")
        response[0] = model
    result = await verify_claims(claims, assessor=ResponseAssessor(response))
    assert result.violations and not result.all_supported


@pytest.mark.asyncio
async def test_source_preserving_verifier_rejects_nested_unchecked_extra() -> None:
    value = fixture()
    claims = value.validate().claims
    response = judgments(claims)
    response[0]["evidence_refs"] = [
        claims[0].original.evidence_refs[0].model_copy(update={"trusted": True})
    ]
    result = await verify_claims(claims, assessor=ResponseAssessor(response))
    assert result.violations[0].code == "extra_forbidden"


@pytest.mark.asyncio
async def test_duplicate_input_claims_do_not_make_partial_assessment_complete() -> None:
    claims = fixture().validate().claims
    duplicate = replace(claims[1], claim_id=claims[0].claim_id)
    result = await verify_claims(
        (claims[0], duplicate), assessor=ResponseAssessor(judgments(claims[:1]))
    )
    assert result.violations and not result.all_supported
    empty = await verify_claims((), assessor=ResponseAssessor([]))
    assert empty.violations and not empty.all_supported


class FailingAssessor:
    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        raise RuntimeError("PRIVATE injected source content must never appear")


class CancellingAssessor:
    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_provider_failure_is_recorded_sanitized_and_fail_closed() -> None:
    value = fixture()
    recorder = Recorder()
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=FailingAssessor(),
        recorder=recorder,
    )
    assert result.outcome == "failed" and result.output is None and not result.is_accepted
    assert "PRIVATE" not in str(result) and recorder.results == [result]


@pytest.mark.asyncio
async def test_cancellation_records_then_propagates() -> None:
    value = fixture()
    recorder = Recorder()
    with pytest.raises(asyncio.CancelledError):
        await assess_full_output(
            value.output,
            value.context,
            retained_state=value.state,
            source_reader=value.sources,
            assessor=CancellingAssessor(),
            recorder=recorder,
        )
    assert [r.outcome for r in recorder.results] == ["cancelled"]
    assert recorder.results[0].output is None


@pytest.mark.asyncio
async def test_record_failure_never_returns_unretained_acceptance() -> None:
    class BrokenRecorder:
        def record(self, result: AcceptanceResult) -> None:
            raise RuntimeError("retention unavailable")

    value = fixture()
    with pytest.raises(RuntimeError, match="retention unavailable"):
        await assess_full_output(
            value.output,
            value.context,
            retained_state=value.state,
            source_reader=value.sources,
            assessor=SyntheticAssessor(),
            recorder=BrokenRecorder(),
        )


@pytest.mark.asyncio
async def test_imported_supported_field_cannot_authorize_itself() -> None:
    value = fixture()
    value.output["verification"] = {"status": "supported"}
    assessor = SyntheticAssessor()
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=assessor,
        recorder=Recorder(),
    )
    assert result.outcome == "rejected" and not assessor.calls


@pytest.mark.asyncio
async def test_unsupported_summary_cannot_bypass_independent_verification() -> None:
    value = fixture()
    value.output["assessment"]["summary"] = "Invented operational approval."
    result = await assess_full_output(
        value.output,
        value.context,
        retained_state=value.state,
        source_reader=value.sources,
        assessor=SyntheticAssessor(),
        recorder=Recorder(),
    )
    assert result.outcome == "human_handoff" and result.output is None
    assert result.verification is not None
    assert result.verification.judgments[-1].claim_id == "assessment-summary"
    assert result.verification.judgments[-1].status == "unsupported"


def test_reserved_summary_identity_rejects_model_collision() -> None:
    value = fixture()
    value.output["assessment"]["claims"][0]["claim_id"] = "assessment-summary"
    result = value.validate()
    assert not result.is_valid and any(v.code == "RESERVED_CLAIM_ID" for v in result.violations)


def test_summary_material_is_exact_assessment_source_union_excluding_action_only_sources() -> None:
    value = fixture()
    value.output["assessment"]["claims"][0]["evidence_refs"] = []
    result = value.validate()
    summary = result.claims[-1]
    assert not summary.original.evidence_refs and not summary.original.sop_refs
    assert not summary.evidence and not summary.sops
    assert result.claims[1].evidence and result.claims[1].sops

@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "other-cancellation"])
async def test_recording_failure_preserves_original_cancellation(failure: str) -> None:
    value = fixture()
    original = asyncio.CancelledError("caller cancellation")
    recorded: list[AcceptanceResult] = []

    class OriginalCancellingAssessor:
        async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
            raise original

    class BrokenRecorder:
        def record(self, result: AcceptanceResult) -> None:
            recorded.append(result)
            if failure == "exception":
                raise RuntimeError("PRIVATE recorder failure")
            raise asyncio.CancelledError("PRIVATE other cancellation")

    with pytest.raises(asyncio.CancelledError) as caught:
        await assess_full_output(
            value.output, value.context, retained_state=value.state,
            source_reader=value.sources, assessor=OriginalCancellingAssessor(),
            recorder=BrokenRecorder(),
        )
    assert caught.value is original
    assert original.__notes__ == ["acceptance cancellation recording failed"]
    assert recorded[0].outcome == "cancelled" and not recorded[0].is_accepted
    assert "PRIVATE" not in str(recorded) + str(original.__notes__)
