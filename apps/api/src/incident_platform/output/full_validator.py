"""Check output against the sources before asking whether they support its claims."""

from dataclasses import asdict, dataclass
from typing import Annotated

from pydantic import AfterValidator, ValidationError

from incident_platform.common.validation import build_rule_pipeline
from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    EvaluationRef,
    SopSourceRef,
)
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.map_check_codes import (
    DT_BASIS_MISMATCH,
    DT_REFERENCE_OUTSIDE_SCOPE,
)
from incident_platform.contracts.procedure_applicability import SOP_APPLIES
from incident_platform.contracts.procedure_check_codes import SOP_SOURCE_MISMATCH
from incident_platform.contracts.reply_check_codes import (
    DT_ACTION_NOT_RESOLVED,
    EVIDENCE_SCOPE_MISMATCH,
    EXECUTION_LIMIT_EXCEEDED,
    MANDATORY_INFORMATION_SCOPE_MISMATCH,
    OUTPUT_BASIS_MISMATCH,
    RAW_BASIS_MISMATCH,
    REPLY_TOO_LARGE,
    SOP_ACTION_NOT_PERMITTED,
    UNDELIVERED_EVIDENCE_REFERENCE,
    UNRESOLVED_CONFLICT_SCOPE_MISMATCH,
    UNVERIFIED_DT_REFERENCE,
    UNVERIFIED_SOP_REFERENCE,
)
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.evidence.loader import EvidenceValidationError, load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.output.full_io import load_full_output_json, parse_full_output
from incident_platform.output.full_model import (
    ASSESSMENT_SUMMARY_CLAIM_ID,
    FullAction,
    FullClaim,
    FullConflict,
    FullMissingInformation,
    FullRecord,
    FullStructuredOutput,
    OutputBasis,
    StateOutputBasis,
)
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.policy import ExecutionCounts, OutputValidationPolicy
from incident_platform.output.validation_rules import (
    action_has_resolved_context,
    context_contains_cited_ids,
    count_fields_over_limit,
    raw_output_exceeds_limit,
)
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import SopValidationError, load_sop_definition_json
from incident_platform.sop.definition_model import SopDefinition
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    hash_sop_evaluation,
    load_sop_evaluation_json,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import SOP_TRUTH_TRUE, EvidenceSourceRef
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.source_interfaces import (
    SopEvaluationReader,
    SopSourceReader,
    read_source,
)
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import CONFLICT_OPEN, IncidentState


class FullOutputContext(FullRecord):
    run_id: StableId
    incident_id: StableId
    basis: OutputBasis
    evidence_sources: Annotated[tuple[EvidenceSourceRef, ...], AfterValidator(reject_duplicates)]
    sop_evaluations: Annotated[tuple[EvaluationRef, ...], AfterValidator(reject_duplicates)]
    dt_contexts: Annotated[tuple[DtContextArtifactRef, ...], AfterValidator(reject_duplicates)]
    counts: ExecutionCounts
    policy: OutputValidationPolicy
    handoff_decision_requested: NonBlankText


class InvalidFullOutputContextError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__("invalid full-output application context")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"violations": [v.to_dict() for v in self.violations]}


@dataclass(frozen=True)
class VerificationClaim:
    claim_id: str
    statement: str
    original: FullClaim | FullAction
    evidence: tuple[AnyEvidenceRecord, ...]
    sops: tuple[SopDefinition, ...]
    contexts: tuple[DtContext, ...]


@dataclass(frozen=True)
class FullOutputValidationResult:
    output: FullStructuredOutput | None
    violations: tuple[ContractViolation, ...]
    claims: tuple[VerificationClaim, ...]

    def __post_init__(self) -> None:
        if (self.output is None) != bool(self.violations) or (self.output is None and self.claims):
            raise ValueError(
                "Only a reply that passes the output rules can include an output and facts to verify."
            )

    @property
    def is_valid(self) -> bool:
        return self.output is not None


def _violation(code: str, loc: tuple[str | int, ...], message: str) -> ContractViolation:
    return ContractViolation(code, loc, message)


def _invalid(errors: tuple[ContractViolation, ...]) -> FullOutputValidationResult:
    return FullOutputValidationResult(None, errors, ())


def _check_run_identity(
    output: FullStructuredOutput, context: FullOutputContext
) -> tuple[ContractViolation, ...]:
    if (output.run_id, output.incident_id) == (context.run_id, context.incident_id):
        return ()
    return (
        _violation(
            "OUTPUT_IDENTITY_MISMATCH", (), "output differs from the application run/incident"
        ),
    )


def _check_output_basis(
    output: FullStructuredOutput, context: FullOutputContext
) -> tuple[ContractViolation, ...]:
    if output.basis == context.basis:
        return ()
    return (
        _violation(
            OUTPUT_BASIS_MISMATCH,
            ("basis",),
            "output differs from the exact application evaluation basis",
        ),
    )


def _check_run_counts(
    _output: FullStructuredOutput, context: FullOutputContext
) -> tuple[ContractViolation, ...]:
    return tuple(
        _violation(
            EXECUTION_LIMIT_EXCEEDED,
            ("context", "counts", name),
            "A call count exceeds its approved limit.",
        )
        for name in count_fields_over_limit(context.counts, context.policy)
    )


_check_full_output = build_rule_pipeline(
    _check_run_identity, _check_output_basis, _check_run_counts, stop_on_error=False
)


def validate_full_output(
    candidate: object,
    context: FullOutputContext,
    *,
    saved_state: object | None,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
    evaluation_reader: SopEvaluationReader | None = None,
) -> FullOutputValidationResult:
    """Check the app context and saved sources again before checking the output.

    Unexpected application-provider failures propagate. The common acceptance
    driver records those failures without accepting or exposing exception text.
    """
    try:
        trusted = FullOutputContext.model_validate(copy_source_values(context))
    except SourceCopyError as exc:
        raise InvalidFullOutputContextError(exc.violations) from exc
    except AttributeError as exc:
        raise InvalidFullOutputContextError(
            (_violation(INVALID_JSON_VALUE, (), "application context metadata is unreadable"),)
        ) from exc
    except ValidationError as exc:
        raise InvalidFullOutputContextError(tuple(violations_from_pydantic(exc))) from exc
    if raw_output_exceeds_limit(candidate, trusted.policy.max_raw_output_chars):
        return _invalid(
            (_violation(REPLY_TOO_LARGE, (), "The raw reply is larger than the configured size limit."),)
        )
    try:
        output = (
            load_full_output_json(candidate)
            if isinstance(candidate, (str, bytes))
            else parse_full_output(candidate)
        )
    except InvalidJsonError as exc:
        return _invalid((_violation(exc.code, (), exc.message),))
    except StructuredOutputValidationError as exc:
        return _invalid(exc.violations)
    errors = _check_full_output(output, trusted)
    if errors:
        return _invalid(errors)
    try:
        material, source_errors = _source_checks(
            output, trusted, saved_state, source_reader, context_service, evaluation_reader
        )
    except InvalidJsonError as exc:
        return _invalid((_violation(exc.code, ("sources",), exc.message),))
    except EnvelopeError as exc:
        return _invalid(
            (_violation(exc.code.value, ("sources",), "saved source envelope is invalid"),)
        )
    except (
        SopEvaluationValidationError,
        SopValidationError,
        EvidenceValidationError,
        DtContextValidationError,
        IncidentStateValidationError,
    ) as exc:
        return _invalid(
            tuple(_violation(v.code, ("sources", *v.loc), v.message) for v in exc.violations)
        )
    return (
        _invalid(source_errors)
        if source_errors
        else FullOutputValidationResult(output, (), material)
    )


def _source_checks(
    output: FullStructuredOutput,
    ctx: FullOutputContext,
    saved_state: object | None,
    reader: SopSourceReader,
    dt_service: ContextService | None,
    evaluation_reader: SopEvaluationReader | None,
) -> tuple[tuple[VerificationClaim, ...], tuple[ContractViolation, ...]]:
    errors: list[ContractViolation] = []
    expected_basis = ctx.basis.state if isinstance(ctx.basis, StateOutputBasis) else ctx.basis
    if (expected_basis.run_id, expected_basis.incident_id) != (ctx.run_id, ctx.incident_id):
        return (), (
            _violation(
                "CONTEXT_BASIS_MISMATCH",
                ("context", "basis"),
                "application basis belongs to another run/incident",
            ),
        )
    identities = {(r.run_id, r.evidence_id) for r in ctx.evidence_sources}
    if len(identities) != len(ctx.evidence_sources) or any(
        r.run_id != ctx.run_id for r in ctx.evidence_sources
    ):
        return (), (
            _violation(
                EVIDENCE_SCOPE_MISMATCH,
                ("context", "evidence_sources"),
                "evidence identities must be unique and scoped to this run",
            ),
        )
    state: IncidentState | None = None
    if isinstance(ctx.basis, StateOutputBasis):
        # Copy source values before reading the State so invalid fields are still visible.
        try:
            original_state = copy_source_values(saved_state)
        except SourceCopyError as exc:
            raise IncidentStateValidationError(exc.violations) from exc
        except AttributeError as exc:
            raise IncidentStateValidationError(
                (_violation(INVALID_JSON_VALUE, (), "State metadata is unreadable"),)
            ) from exc
        state = parse_incident_state(original_state)
        verify_state_binding(ctx.basis.state, state)
        if identities != {(r.run_id, r.evidence_id) for r in state.evidence_refs}:
            errors.append(
                _violation(
                    EVIDENCE_SCOPE_MISMATCH,
                    ("context", "evidence_sources"),
                    "catalogue is not the complete saved State evidence scope",
                )
            )
        if (ctx.counts.retrieval_count, ctx.counts.replan_count) != (
            state.routing_metadata.retrieval_count,
            state.routing_metadata.replan_count,
        ):
            errors.append(
                _violation(
                    "EXECUTION_COUNTER_MISMATCH",
                    ("context", "counts"),
                    "counts differ from saved State routing metadata",
                )
            )
    elif tuple(ctx.evidence_sources) != ctx.basis.evidence_sources or saved_state is not None:
        errors.append(
            _violation(
                RAW_BASIS_MISMATCH,
                ("context", "basis"),
                "raw basis requires its exact ordered scope and no hidden State",
            )
        )
    if len({r.evaluation_id for r in ctx.sop_evaluations}) != len(ctx.sop_evaluations) or len(
        {r.context_id for r in ctx.dt_contexts}
    ) != len(ctx.dt_contexts):
        errors.append(
            _violation(
                "DUPLICATE_SOURCE_IDENTITY",
                ("context",),
                "source catalogue identities must be unique",
            )
        )
    if errors:
        return (), tuple(errors)
    evidence: dict[EvidenceSourceRef, AnyEvidenceRecord] = {}
    for index, ref in enumerate(ctx.evidence_sources):
        record = read_source(
            reader.evidence_json(ref), load_evidence_json, ("evidence_sources", index)
        )
        if (record.schema_id, record.evidence_id) != (
            ref.schema_id,
            ref.evidence_id,
        ):
            errors.append(
                _violation(
                    "EVIDENCE_SOURCE_MISMATCH",
                    ("context", "evidence_sources", index),
                    "The saved evidence ID or kind differs from the requested record.",
                )
            )
        evidence[ref] = record
    evaluations: dict[EvaluationRef, SopEvaluation] = {}
    contexts: dict[DtContextArtifactRef, DtContext] = {}
    if state is None and (
        ctx.sop_evaluations
        or ctx.dt_contexts
        or output.proposed_actions
        or output.mandatory_missing_information
        or output.unresolved_conflicts
    ):
        errors.append(
            _violation(
                "RAW_SOURCE_GATE_UNAVAILABLE",
                ("basis",),
                "Install the raw evidence check for procedure, Digital Twin, missing information and conflict claims.",
            )
        )
    if state is not None:
        assert isinstance(ctx.basis, StateOutputBasis)
        # A candidate for this state belongs to the next history entry.
        # When the app supplies a reader, use only that reader to look it up.
        evaluation_json = (
            evaluation_reader.load
            if evaluation_reader is not None
            else reader.history_for(ctx.basis.state).evaluation_json
        )
        for index, evaluation_ref in enumerate(ctx.sop_evaluations):
            saved_evaluation = read_source(
                evaluation_json(evaluation_ref),
                load_sop_evaluation_json,
                ("sop_evaluations", index),
            )
            if (
                saved_evaluation.evaluation_id != evaluation_ref.evaluation_id
                or hash_sop_evaluation(saved_evaluation) != evaluation_ref.artifact_hash
                or saved_evaluation.input.state != ctx.basis.state
            ):
                errors.append(
                    _violation(
                        SOP_SOURCE_MISMATCH,
                        ("context", "sop_evaluations", index),
                        "SOP artifact differs from exact reference or current basis",
                    )
                )
                continue
            evaluations[evaluation_ref] = recompute_sop_evaluation(
                saved_evaluation, saved_state=state, source_reader=reader, context_service=dt_service
            )
        for index, context_ref in enumerate(ctx.dt_contexts):
            if dt_service is None:
                errors.append(
                    _violation(
                        "DT_SOURCE_UNAVAILABLE",
                        ("context", "dt_contexts", index),
                        "The service for checking Digital Twin results is unavailable.",
                    )
                )
                continue
            verified = dt_service.check_saved_context(context_ref)
            if verified.query.state != ctx.basis.state:
                errors.append(
                    _violation(
                        DT_BASIS_MISMATCH,
                        ("context", "dt_contexts", index),
                        "The context belongs to a different incident state.",
                    )
                )
            contexts[context_ref] = verified
        errors.extend(_unresolved(output, state, tuple(evaluations.values())))
    definitions: dict[tuple[str, str], SopDefinition] = {}
    claims: list[VerificationClaim] = []
    components_by_kind: tuple[tuple[str, tuple[FullClaim | FullAction, ...]], ...] = (
        ("assessment", output.assessment.claims),
        ("proposed_actions", output.proposed_actions),
    )
    for name, components in components_by_kind:
        for index, component in enumerate(components):
            loc = (name, index)
            actual_evidence = []
            actual_sops = []
            actual_contexts = []
            for ref in component.evidence_refs:
                if ref not in evidence:
                    errors.append(
                        _violation(
                            UNDELIVERED_EVIDENCE_REFERENCE,
                            (*loc, "evidence_refs"),
                            "claim cites evidence outside the exact saved catalogue",
                        )
                    )
                else:
                    actual_evidence.append(evidence[ref])
            for citation in component.sop_refs:
                evaluation = evaluations.get(citation.evaluation)
                step = (
                    next(
                        (r for r in evaluation.step_results if r.step_ref == citation.step_ref),
                        None,
                    )
                    if evaluation is not None
                    else None
                )
                if step is None or evaluation is None:
                    errors.append(
                        _violation(
                            UNVERIFIED_SOP_REFERENCE,
                            (*loc, "sop_refs"),
                            "citation has no independently recomputed targeted step",
                        )
                    )
                    continue
                if isinstance(component, FullAction) and (
                    step.applicability != SOP_APPLIES
                    or any(a.result != SOP_TRUTH_TRUE for a in step.authority_results)
                ):
                    errors.append(
                        _violation(
                            SOP_ACTION_NOT_PERMITTED,
                            (*loc, "sop_refs"),
                            "action step is not applicable with satisfied authority",
                        )
                    )
                pair = (step.step_ref.sop_id, step.step_ref.step_set)
                if pair not in definitions:
                    source = next(
                        r
                        for r in evaluation.input.sop_sources
                        if (r.sop_id, r.step_set) == pair
                    )
                    # Copy the lookup fields so the reader cannot change the
                    # source reference from the checked evaluation.
                    expected_source = SopSourceRef.model_validate(copy_source_values(source))
                    selector = SopSourceRef.model_validate(copy_source_values(expected_source))
                    definition = read_source(
                        reader.sop_json(selector), load_sop_definition_json, ("sop_sources",)
                    )
                    if (definition.sop_id, definition.step_set) != pair or asdict(
                        hash_sop_definition(definition)
                    ) != expected_source.artifact_hash.model_dump():
                        errors.append(
                            _violation(
                                SOP_SOURCE_MISMATCH,
                                loc,
                                "saved SOP changed during source material retrieval",
                            )
                        )
                    definitions[pair] = definition
                actual_sops.append(definitions[pair])
            for dt_citation in component.digital_twin_refs:
                context = contexts.get(dt_citation.context)
                if context is None:
                    errors.append(
                        _violation(
                            UNVERIFIED_DT_REFERENCE,
                            (*loc, "digital_twin_refs"),
                            "citation has no independently reverified context",
                        )
                    )
                    continue
                if not context_contains_cited_ids(context, dt_citation):
                    errors.append(
                        _violation(
                            DT_REFERENCE_OUTSIDE_SCOPE,
                            (*loc, "digital_twin_refs"),
                            "citation selects IDs outside verified visible context",
                        )
                    )
                if isinstance(component, FullAction) and not action_has_resolved_context(
                    context, dt_citation
                ):
                    errors.append(
                        _violation(
                            DT_ACTION_NOT_RESOLVED,
                            (*loc, "digital_twin_refs"),
                            "action requires a resolved nonempty context reference",
                        )
                    )
                actual_contexts.append(context)
            claims.append(
                VerificationClaim(
                    component.claim_id,
                    component.statement
                    if isinstance(component, FullClaim)
                    else component.description,
                    component,
                    tuple(actual_evidence),
                    tuple(actual_sops),
                    tuple(actual_contexts),
                )
            )
    unresolved_components: tuple[
        tuple[str, tuple[FullConflict | FullMissingInformation, ...]], ...
    ] = (
        ("unresolved_conflicts", output.unresolved_conflicts),
        ("mandatory_missing_information", output.mandatory_missing_information),
    )
    for item_kind, items in unresolved_components:
        for index, item in enumerate(items):
            if any(reference not in evidence for reference in item.evidence_refs):
                errors.append(
                    _violation(
                        UNDELIVERED_EVIDENCE_REFERENCE,
                        (item_kind, index, "evidence_refs"),
                        "unresolved item cites evidence outside saved scope",
                    )
                )
    claims.append(_summary_claim(output, tuple(claims[: len(output.assessment.claims)])))
    return tuple(claims), tuple(errors)


def _summary_claim(
    output: FullStructuredOutput, assessment: tuple[VerificationClaim, ...]
) -> VerificationClaim:
    """Summary prose is material too; its sources are exactly the assessment union."""
    original = FullClaim(
        claim_id=ASSESSMENT_SUMMARY_CLAIM_ID,
        statement=output.assessment.summary,
        evidence_refs=tuple(dict.fromkeys(r for c in assessment for r in c.original.evidence_refs)),
        sop_refs=tuple(dict.fromkeys(r for c in assessment for r in c.original.sop_refs)),
        digital_twin_refs=tuple(
            dict.fromkeys(r for c in assessment for r in c.original.digital_twin_refs)
        ),
    )
    return VerificationClaim(
        original.claim_id,
        original.statement,
        original,
        tuple(
            {(e.schema_id, e.evidence_id): e for c in assessment for e in c.evidence}.values()
        ),
        tuple({(s.sop_id, s.step_set): s for c in assessment for s in c.sops}.values()),
        tuple({d.context_id: d for c in assessment for d in c.contexts}.values()),
    )


def _unresolved(
    output: FullStructuredOutput, state: IncidentState, evaluations: tuple[SopEvaluation, ...]
) -> tuple[ContractViolation, ...]:
    errors = []
    conflicts = {c.conflict_id: c for c in state.conflicts if c.status == CONFLICT_OPEN}
    actual_conflicts = {c.conflict_id: c for c in output.unresolved_conflicts}
    if conflicts.keys() != actual_conflicts.keys():
        errors.append(
            _violation(
                UNRESOLVED_CONFLICT_SCOPE_MISMATCH,
                ("unresolved_conflicts",),
                "The reply must list exactly the conflicts that are still open.",
            )
        )
    for identity in conflicts.keys() & actual_conflicts.keys():
        expected, supplied = conflicts[identity], actual_conflicts[identity]
        if set(expected.propositions) != set(supplied.propositions) or {
            (r.run_id, r.evidence_id) for r in expected.evidence_refs
        } != {(r.run_id, r.evidence_id) for r in supplied.evidence_refs}:
            errors.append(
                _violation(
                    "UNRESOLVED_CONFLICT_MISMATCH",
                    ("unresolved_conflicts",),
                    "output changes the saved conflict content",
                )
            )
    needs = {
        m.missing_information_id: (m.question, m.required_by)
        for m in state.mandatory_missing_information
    }
    for evaluation in evaluations:
        for proposal in evaluation.missing_item_proposals:
            needs[proposal.missing_information_id] = (proposal.question, proposal.required_by)
    actual_needs = {
        m.missing_information_id: (m.question, m.required_by)
        for m in output.mandatory_missing_information
    }
    if needs != actual_needs:
        errors.append(
            _violation(
                MANDATORY_INFORMATION_SCOPE_MISMATCH,
                ("mandatory_missing_information",),
                "The reply must list exactly the required information from the state and the new checks.",
            )
        )
    if output.recommended_decision == "recommend_action" and (conflicts or needs):
        errors.append(
            _violation(
                "FINAL_WITH_OPEN_STATE_ITEMS",
                ("outcome",),
                "saved unresolved information prevents final recommendation",
            )
        )
    return tuple(errors)
