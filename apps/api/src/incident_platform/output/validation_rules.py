"""Rules for output size, run limits and cited sources."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.reply_check_codes import EXECUTION_LIMIT_EXCEEDED
from incident_platform.digital_twin.result_status import MAP_RESOLVED

if TYPE_CHECKING:
    from incident_platform.digital_twin.context_model import DtContext
    from incident_platform.digital_twin.query_model import GraphSelection
    from incident_platform.output.full_model import FullDtCitation
    from incident_platform.output.output_with_source_findings import ObservedSopCitation
    from incident_platform.output.policy import ExecutionCounts, OutputValidationPolicy
    from incident_platform.output.reference_output import CommonDtCitation, CommonSopCitation
    from incident_platform.output.reference_output_context import CommonOutputContext
    from incident_platform.output.source_output_settings import ObservedOutputContext
    from incident_platform.sop.location_models import (
        CaseStepFinding,
        RawCaseSopEvaluation,
        StateCaseSopEvaluation,
    )
    from incident_platform.sop.raw_evaluation import RawSopEvaluation, RawStepFinding


def raw_output_exceeds_limit(candidate: object, limit: int | None) -> bool:
    return limit is not None and isinstance(candidate, str | bytes) and len(candidate) > limit


def count_fields_over_limit(
    counts: ExecutionCounts, policy: OutputValidationPolicy
) -> Iterator[Literal["retrieval_count", "replan_count", "agent_call_count"]]:
    if counts.retrieval_count > policy.max_retrievals:
        yield "retrieval_count"
    if counts.replan_count > policy.max_replans:
        yield "replan_count"
    if counts.agent_call_count > policy.max_agent_calls:
        yield "agent_call_count"


def check_run_counts(
    _output: object, context: CommonOutputContext | ObservedOutputContext
) -> tuple[ContractViolation, ...]:
    if next(count_fields_over_limit(context.counts, context.bundle.policy), None) is None:
        return ()
    return (
        ContractViolation(EXECUTION_LIMIT_EXCEEDED, (), "run exceeds a limit in its settings"),
    )


def find_evaluated_step(
    evaluation: RawSopEvaluation | RawCaseSopEvaluation | StateCaseSopEvaluation | None,
    citation: CommonSopCitation | ObservedSopCitation,
) -> RawStepFinding | CaseStepFinding | None:
    if evaluation is None:
        return None
    reference = citation.step_ref
    step = next((step for step in evaluation.steps if step.step_id == reference.step_id), None)
    if step is None:
        return None
    sop = evaluation.selection.sop
    if (reference.sop_id, reference.step_set) != (sop.sop_id, sop.step_set):
        return None
    return step


def context_contains_cited_ids(
    context: DtContext | GraphSelection, citation: FullDtCitation | CommonDtCitation
) -> bool:
    return set(citation.entity_ids).issubset(item.entity_id for item in context.entities) and set(
        citation.relation_ids
    ).issubset(item.relation_id for item in context.relations)


def action_has_resolved_context(
    context: DtContext | GraphSelection, citation: FullDtCitation | CommonDtCitation
) -> bool:
    return context.resolution_status == MAP_RESOLVED and bool(
        citation.entity_ids or citation.relation_ids
    )
