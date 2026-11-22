"""Source-recomputed deterministic output2 gate; existence is not semantic support."""

from dataclasses import asdict, dataclass
from typing import Annotated

from pydantic import AfterValidator, Field, ValidationError

from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    EvaluationRef,
    SopSourceRef,
)
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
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
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    hash_sop_evaluation,
    load_sop_evaluation_json,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.evaluator import recompute_sop_evaluation
from incident_platform.sop.loader import SopValidationError, load_sop_definition_json
from incident_platform.sop.model import SopDefinition
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader, read_source
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import IncidentState

FULL_OUTPUT_VALIDATOR_VERSION = "full-output-validator-r1"


class ExecutionCounts(FullRecord):
    retrieval_count: StateVersion
    replan_count: StateVersion
    agent_call_count: StateVersion


class OutputValidationPolicy(FullRecord):
    policy_id: StableId
    policy_version: StableId
    max_retrievals: StateVersion
    max_replans: StateVersion
    max_agent_calls: StateVersion
    max_raw_output_chars: Annotated[int, Field(strict=True, ge=1)]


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
                "only a deterministic-valid result carries output and verification material"
            )

    @property
    def is_valid(self) -> bool:
        return self.output is not None


def _violation(code: str, loc: tuple[str | int, ...], message: str) -> ContractViolation:
    return ContractViolation(code, loc, message)


def _invalid(errors: tuple[ContractViolation, ...]) -> FullOutputValidationResult:
    return FullOutputValidationResult(None, errors, ())


def validate_full_output(
    candidate: object,
    context: FullOutputContext,
    *,
    retained_state: object | None,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
    evaluation_owner: EvaluationOwner | None = None,
) -> FullOutputValidationResult:
    """Revalidate application context and all retained sources, then judge the output.

    Unexpected application-provider failures propagate. The common acceptance
    driver records those failures without accepting or exposing exception text.
    """
    try:
        trusted = FullOutputContext.model_validate(source_snapshot(context))
    except SourceSnapshotError as exc:
        raise InvalidFullOutputContextError(exc.violations) from exc
    except AttributeError as exc:
        raise InvalidFullOutputContextError(
            (_violation("INVALID_JSON_VALUE", (), "application context metadata is unreadable"),)
        ) from exc
    except ValidationError as exc:
        raise InvalidFullOutputContextError(tuple(violations_from_pydantic(exc))) from exc
    if isinstance(candidate, (str, bytes)) and len(candidate) > trusted.policy.max_raw_output_chars:
        return _invalid(
            (_violation("OUTPUT_TOO_LARGE", (), "raw output exceeds the explicit admission bound"),)
        )
    try:
        output = (
            load_full_output_json(candidate)
            if isinstance(candidate, (str, bytes))
            else parse_full_output(candidate)
        )
    except InvalidJsonError as exc:
        return _invalid((_violation(exc.code, (), exc.message),))
    except EnvelopeError as exc:
        return _invalid(
            (_violation(exc.code.value, (), "unsupported or invalid full output envelope"),)
        )
    except StructuredOutputValidationError as exc:
        return _invalid(exc.violations)
    errors = []
    if (output.run_id, output.incident_id) != (trusted.run_id, trusted.incident_id):
        errors.append(
            _violation(
                "OUTPUT_IDENTITY_MISMATCH", (), "output differs from the application run/incident"
            )
        )
    if output.basis != trusted.basis:
        errors.append(
            _violation(
                "OUTPUT_BASIS_MISMATCH",
                ("basis",),
                "output differs from the exact application evaluation basis",
            )
        )
    for name, count, bound in [
        ("retrieval_count", trusted.counts.retrieval_count, trusted.policy.max_retrievals),
        ("replan_count", trusted.counts.replan_count, trusted.policy.max_replans),
        ("agent_call_count", trusted.counts.agent_call_count, trusted.policy.max_agent_calls),
    ]:
        if count > bound:
            errors.append(
                _violation(
                    "EXECUTION_BOUND_EXCEEDED",
                    ("context", "counts", name),
                    "execution count exceeds its approved bound",
                )
            )
    if errors:
        return _invalid(tuple(errors))
    try:
        material, source_errors = _source_checks(
            output, trusted, retained_state, source_reader, context_service, evaluation_owner
        )
    except InvalidJsonError as exc:
        return _invalid((_violation(exc.code, ("sources",), exc.message),))
    except EnvelopeError as exc:
        return _invalid(
            (_violation(exc.code.value, ("sources",), "retained source envelope is invalid"),)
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
    retained_state: object | None,
    reader: SopSourceReader,
    dt_service: ContextService | None,
    evaluation_owner: EvaluationOwner | None,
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
                "EVIDENCE_SCOPE_MISMATCH",
                ("context", "evidence_sources"),
                "evidence identities must be unique and scoped to this run",
            ),
        )
    state: IncidentState | None = None
    if isinstance(ctx.basis, StateOutputBasis):
        # Preserve original attributes before the legacy State reader sees them.
        try:
            original_state = source_snapshot(retained_state)
        except SourceSnapshotError as exc:
            raise IncidentStateValidationError(exc.violations) from exc
        except AttributeError as exc:
            raise IncidentStateValidationError(
                (_violation("INVALID_JSON_VALUE", (), "State metadata is unreadable"),)
            ) from exc
        state = parse_incident_state(original_state)
        verify_state_binding(ctx.basis.state, state)
        if identities != {(r.run_id, r.evidence_id) for r in state.evidence_refs}:
            errors.append(
                _violation(
                    "EVIDENCE_SCOPE_MISMATCH",
                    ("context", "evidence_sources"),
                    "catalogue is not the complete retained State evidence scope",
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
                    "counts differ from retained State routing metadata",
                )
            )
    elif tuple(ctx.evidence_sources) != ctx.basis.evidence_sources or retained_state is not None:
        errors.append(
            _violation(
                "RAW_BASIS_MISMATCH",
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
        if (record.schema_id, record.schema_version, record.evidence_id) != (
            ref.schema_id,
            ref.schema_version,
            ref.evidence_id,
        ):
            errors.append(
                _violation(
                    "EVIDENCE_SOURCE_MISMATCH",
                    ("context", "evidence_sources", index),
                    "retained evidence does not match exact reference/version",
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
                "raw SOP/DT/mandatory-need/conflict validation requires an installed genuine raw-basis gate",
            )
        )
    if state is not None:
        assert isinstance(ctx.basis, StateOutputBasis)
        # A candidate for State n is accepted into history at n+1, not n.
        # An installed owner is authoritative for lookup only: never fall back
        # to another store if its selected candidate is absent or invalid.
        evaluation_json = (
            evaluation_owner.load
            if evaluation_owner is not None
            else reader.history_for(ctx.basis.state).evaluation_json
        )
        for index, evaluation_ref in enumerate(ctx.sop_evaluations):
            retained = read_source(
                evaluation_json(evaluation_ref),
                load_sop_evaluation_json,
                ("sop_evaluations", index),
            )
            if (
                retained.evaluation_id != evaluation_ref.evaluation_id
                or hash_sop_evaluation(retained) != evaluation_ref.artifact_hash
                or retained.input.state != ctx.basis.state
            ):
                errors.append(
                    _violation(
                        "SOP_SOURCE_MISMATCH",
                        ("context", "sop_evaluations", index),
                        "SOP artifact differs from exact reference or current basis",
                    )
                )
                continue
            evaluations[evaluation_ref] = recompute_sop_evaluation(
                retained, retained_state=state, source_reader=reader, context_service=dt_service
            )
        for index, context_ref in enumerate(ctx.dt_contexts):
            if dt_service is None:
                errors.append(
                    _violation(
                        "DT_SOURCE_UNAVAILABLE",
                        ("context", "dt_contexts", index),
                        "independent DT context service is unavailable",
                    )
                )
                continue
            verified = dt_service.verify_retained(context_ref)
            if verified.query.state != ctx.basis.state:
                errors.append(
                    _violation(
                        "DT_BASIS_MISMATCH",
                        ("context", "dt_contexts", index),
                        "context is bound to another State",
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
                            "UNDELIVERED_EVIDENCE_REFERENCE",
                            (*loc, "evidence_refs"),
                            "claim cites evidence outside the exact retained catalogue",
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
                            "UNVERIFIED_SOP_REFERENCE",
                            (*loc, "sop_refs"),
                            "citation has no independently recomputed targeted step",
                        )
                    )
                    continue
                if isinstance(component, FullAction) and (
                    step.applicability != "applicable"
                    or any(a.result != "true" for a in step.authority_results)
                ):
                    errors.append(
                        _violation(
                            "SOP_ACTION_NOT_PERMITTED",
                            (*loc, "sop_refs"),
                            "action step is not applicable with satisfied authority",
                        )
                    )
                pair = (step.step_ref.sop_id, step.step_ref.sop_data_version)
                if pair not in definitions:
                    source = next(
                        r
                        for r in evaluation.input.sop_sources
                        if (r.sop_id, r.sop_data_version) == pair
                    )
                    # The verified evaluation owns the expectation. A source callback
                    # receives only a detached selector, never that expectation.
                    expected_source = SopSourceRef.model_validate(source_snapshot(source))
                    selector = SopSourceRef.model_validate(source_snapshot(expected_source))
                    definition = read_source(
                        reader.sop_json(selector), load_sop_definition_json, ("sop_sources",)
                    )
                    if (definition.sop_id, definition.sop_data_version) != pair or asdict(
                        hash_sop_definition(definition)
                    ) != expected_source.artifact_hash.model_dump():
                        errors.append(
                            _violation(
                                "SOP_SOURCE_MISMATCH",
                                loc,
                                "retained SOP changed during source material retrieval",
                            )
                        )
                    definitions[pair] = definition
                actual_sops.append(definitions[pair])
            for dt_citation in component.digital_twin_refs:
                context = contexts.get(dt_citation.context)
                if context is None:
                    errors.append(
                        _violation(
                            "UNVERIFIED_DT_REFERENCE",
                            (*loc, "digital_twin_refs"),
                            "citation has no independently reverified context",
                        )
                    )
                    continue
                if not set(dt_citation.entity_ids).issubset(
                    e.entity_id for e in context.entities
                ) or not set(dt_citation.relation_ids).issubset(
                    r.relation_id for r in context.relations
                ):
                    errors.append(
                        _violation(
                            "DT_REFERENCE_OUTSIDE_SCOPE",
                            (*loc, "digital_twin_refs"),
                            "citation selects IDs outside verified visible context",
                        )
                    )
                if isinstance(component, FullAction) and (
                    context.resolution_status != "resolved"
                    or not (dt_citation.entity_ids or dt_citation.relation_ids)
                ):
                    errors.append(
                        _violation(
                            "DT_ACTION_NOT_RESOLVED",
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
                        "UNDELIVERED_EVIDENCE_REFERENCE",
                        (item_kind, index, "evidence_refs"),
                        "unresolved item cites evidence outside retained scope",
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
            {(e.schema_version, e.evidence_id): e for c in assessment for e in c.evidence}.values()
        ),
        tuple({(s.sop_id, s.sop_data_version): s for c in assessment for s in c.sops}.values()),
        tuple({d.context_id: d for c in assessment for d in c.contexts}.values()),
    )


def _unresolved(
    output: FullStructuredOutput, state: IncidentState, evaluations: tuple[SopEvaluation, ...]
) -> tuple[ContractViolation, ...]:
    errors = []
    conflicts = {c.conflict_id: c for c in state.conflicts if c.status == "unresolved"}
    actual_conflicts = {c.conflict_id: c for c in output.unresolved_conflicts}
    if conflicts.keys() != actual_conflicts.keys():
        errors.append(
            _violation(
                "UNRESOLVED_CONFLICT_SCOPE_MISMATCH",
                ("unresolved_conflicts",),
                "output must retain exactly all current unresolved conflicts",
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
                    "output changes the retained conflict content",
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
                "MANDATORY_INFORMATION_SCOPE_MISMATCH",
                ("mandatory_missing_information",),
                "output must retain exact current and newly evaluated mandatory needs",
            )
        )
    if output.recommended_decision == "recommend_action" and (conflicts or needs):
        errors.append(
            _violation(
                "FINAL_WITH_RETAINED_UNRESOLVED",
                ("terminal",),
                "retained unresolved information prevents final recommendation",
            )
        )
    return tuple(errors)
