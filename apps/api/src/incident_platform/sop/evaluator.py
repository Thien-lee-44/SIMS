"""Check which SOP steps apply using evidence and Digital Twin sources.

The result keeps its source links. The state engine decides whether to save a change."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from typing import Literal

from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import (
    INPUT_IDENTITY_MISMATCH,
    INVALID_JSON_VALUE,
    violations_from_pydantic,
)
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import (
    CONDITION_RESULT,
    EVALUATION_RESULT_MISMATCH,
    EVALUATION_SCOPE_MISMATCH,
    INVALID_REQUIREMENT_REFERENCE,
    MANDATORY_UNKNOWN,
    PREDICATE_UNKNOWN,
    SOP_CHECK_APPLICABLE,
    SOP_NOT_PERMITTED,
    SOURCE_POLICY_UNAVAILABLE,
    UNTRUSTED_SOURCE_CONTEXT,
)
from incident_platform.contracts.reply_check_codes import INVALID_SOP_REFERENCE, STEP_NOT_PERMITTED
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import find_json_value_problem
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import (
    RequirementRef,
    SopDefinition,
    SopRequirement,
    SopStep,
)
from incident_platform.sop.dt_facts import DtFactIndex
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    hash_sop_evaluation,
    parse_sop_evaluation,
    sop_evaluation_json_bytes,
)
from incident_platform.sop.evaluation_checks import all_truth
from incident_platform.sop.evaluation_model import (
    AuthorityResult,
    MissingProposal,
    RequirementResult,
    SopEvaluation,
    StepResult,
    TransitionResult,
)
from incident_platform.sop.evaluation_sources import (
    SOP_TRUTH_FALSE,
    SOP_TRUTH_TRUE,
    SOP_TRUTH_UNKNOWN,
    SOURCE_FACT_UNKNOWN,
    EvaluationInput,
    ExistingItemBinding,
    FactBinding,
    RequirementTarget,
    StepTarget,
    Truth,
    UnknownFactBinding,
)
from incident_platform.sop.evidence_facts import resolve_evidence_fact
from incident_platform.sop.item_links import check_item_bindings
from incident_platform.sop.predicates import predicate_results
from incident_platform.sop.source_interfaces import SopSourceReader, read_source, reject
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import IncidentState, SopStepReference


def evaluate_sop(
    evaluation_id: str,
    input: EvaluationInput,
    *,
    saved_state: object,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
) -> SopEvaluation:
    """Check the procedure steps against the state and sources selected by the app.

    A saved result describes the check. Before using it again, check the result
    against the original sources and the installed rules.
    """
    inp, state = _validated_input(input, saved_state)
    if (inp.resolver_id, inp.source_rules) != (
        source_reader.resolver_id,
        source_reader.source_rules,
    ):
        reject(
            UNTRUSTED_SOURCE_CONTEXT,
            ("input",),
            "resolver identity differs from the application source adapter",
        )
    if inp.operator_sources or (context_service is None and (inp.map_refs or inp.dt_contexts)):
        reject(
            UNTRUSTED_SOURCE_CONTEXT,
            ("input",),
            "This check reads evidence. Use the source checks for Digital Twin data or operator decisions.",
        )
    requirements, steps = _declarations(inp, source_reader)
    records = _evidence(inp, state, source_reader)
    dt_facts = DtFactIndex(inp, context_service) if context_service is not None else None
    history = source_reader.history_for(inp.state)
    if history is None:
        reject(
            UNTRUSTED_SOURCE_CONTEXT,
            ("history",),
            "The app must supply the complete incident history.",
        )
    saved_evaluation_hash = check_item_bindings(inp, state, requirements, history, evaluation_id)
    results = []
    for ref, declaration in requirements.items():
        binding: FactBinding
        if declaration.kind == "evidence":
            binding = resolve_evidence_fact(declaration, state, records)
        elif declaration.kind == "context" and dt_facts is not None:
            binding = dt_facts.resolve(declaration)
        else:
            binding = UnknownFactBinding(
                status=SOURCE_FACT_UNKNOWN,
                reason_code=SOURCE_POLICY_UNAVAILABLE,
                source_refs=(),
                conflict_refs=(),
                reason="No approved adapter independently verifies this context or authority source.",
            )
        results.append(RequirementResult(requirement_ref=ref, binding=binding))
    bindings = {result.requirement_ref: result.binding for result in results}
    by_step: dict[tuple[str, str, str], dict[str, tuple[RequirementRef, FactBinding]]] = (
        defaultdict(dict)
    )
    for ref, binding in bindings.items():
        by_step[(ref.sop_id, ref.step_set, ref.step_id)][ref.requirement_id] = (
            ref,
            binding,
        )
    step_results = tuple(
        _step(ref, step, requirements, by_step[(ref.sop_id, ref.step_set, ref.step_id)])
        for ref, step in steps
    )
    links = tuple(
        b
        for b in inp.item_bindings
        if bindings[b.requirement_ref].status != "known" or isinstance(b, ExistingItemBinding)
    )
    proposals = tuple(
        MissingProposal(
            requirement_ref=b.requirement_ref,
            missing_information_id=b.missing_information_id,
            question=requirements[b.requirement_ref].question,
            required_by=requirements[b.requirement_ref].required_by,
            candidate_source_or_tool_ids=requirements[
                b.requirement_ref
            ].candidate_source_or_tool_ids,
        )
        for b in links
        if not isinstance(b, ExistingItemBinding)
    )
    try:
        result = SopEvaluation(
            schema_id="sop_evaluation",
            evaluation_id=evaluation_id,
            input=inp,
            requirement_results=tuple(results),
            step_results=step_results,
            missing_item_links=links,
            missing_item_proposals=proposals,
        )
    except ValidationError as exc:
        raise SopEvaluationValidationError(tuple(violations_from_pydantic(exc))) from exc
    if saved_evaluation_hash is not None and saved_evaluation_hash != hash_sop_evaluation(result):
        reject(
            INPUT_IDENTITY_MISMATCH,
            ("history",),
            "current evaluation identity already has different saved content",
        )
    return result


def recompute_sop_evaluation(
    candidate: object,
    *,
    saved_state: object,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
) -> SopEvaluation:
    """Run the procedure check again and compare it with the saved result."""
    parsed = parse_sop_evaluation(candidate)
    expected = evaluate_sop(
        parsed.evaluation_id,
        parsed.input,
        saved_state=saved_state,
        source_reader=source_reader,
        context_service=context_service,
    )
    if sop_evaluation_json_bytes(parsed) != sop_evaluation_json_bytes(expected):
        reject(
            EVALUATION_RESULT_MISMATCH,
            (),
            "imported evaluation differs from saved-source recomputation",
        )
    return expected


def _copy_source_values(value: object, loc: tuple[str, ...]) -> object:
    try:
        return copy_source_values(value)
    except AttributeError:
        # Incomplete unchecked model internals must not leak an extraction error;
        # keep this catch outside all application source-provider calls.
        reject(INVALID_JSON_VALUE, loc, "source model metadata is incomplete or unreadable")


def _validated_input(
    input: EvaluationInput, saved_state: object
) -> tuple[EvaluationInput, IncidentState]:
    try:
        document = _copy_source_values(input, ("input",))
        problem = find_json_value_problem(document)
        if problem is not None:
            reject(INVALID_JSON_VALUE, ("input",), problem)
        inp = EvaluationInput.model_validate(document)
        state = parse_incident_state(_copy_source_values(saved_state, ("input", "state")))
        verify_state_binding(inp.state, state)
        return inp, state
    except SourceCopyError as exc:
        raise SopEvaluationValidationError(exc.violations) from exc
    except ValidationError as exc:
        raise SopEvaluationValidationError(tuple(violations_from_pydantic(exc))) from exc
    except IncidentStateValidationError as exc:
        raise SopEvaluationValidationError(exc.violations) from exc
    except EnvelopeError as exc:
        reject(
            exc.code.value,
            ("input", "state"),
            "State binding/saved State has an invalid exact envelope",
        )


def _declarations(
    inp: EvaluationInput, reader: SopSourceReader
) -> tuple[dict[RequirementRef, SopRequirement], list[tuple[SopStepReference, SopStep]]]:
    step_keys = {
        (t.step_ref.sop_id, t.step_ref.step_set, t.step_ref.step_id)
        for t in inp.targets
        if isinstance(t, StepTarget)
    }
    requirement_targets = [
        t.requirement_ref for t in inp.targets if isinstance(t, RequirementTarget)
    ]
    if any((r.sop_id, r.step_set, r.step_id) in step_keys for r in requirement_targets):
        reject(
            EVALUATION_SCOPE_MISMATCH,
            ("input", "targets"),
            "step and requirement targets overlap",
        )
    pairs = {key[:2] for key in step_keys} | {
        (r.sop_id, r.step_set) for r in requirement_targets
    }
    if {(r.sop_id, r.step_set) for r in inp.sop_sources} != pairs or len(
        inp.sop_sources
    ) != len(pairs):
        reject(
            EVALUATION_SCOPE_MISMATCH,
            ("input", "sop_sources"),
            "SOP sources must match distinct targeted versions exactly",
        )
    definitions: dict[tuple[str, str], SopDefinition] = {}
    for index, reference in enumerate(inp.sop_sources):
        definition = read_source(
            reader.sop_json(reference), load_sop_definition_json, ("sop_sources", index)
        )
        if (definition.sop_id, definition.step_set) != (
            reference.sop_id,
            reference.step_set,
        ) or asdict(hash_sop_definition(definition)) != reference.artifact_hash.model_dump():
            reject(
                INPUT_IDENTITY_MISMATCH,
                ("input", "sop_sources", index),
                "SOP identity/hash differs from saved source",
            )
        definitions[(definition.sop_id, definition.step_set)] = definition
    step_index = {
        (d.sop_id, d.step_set, step.step_id): step
        for d in definitions.values()
        for step in d.steps
    }
    requirements = {}
    selected_steps = []
    for target in inp.targets:
        ref = target.step_ref if isinstance(target, StepTarget) else target.requirement_ref
        step = step_index.get((ref.sop_id, ref.step_set, ref.step_id))
        if step is None:
            reject(
                INVALID_SOP_REFERENCE,
                ("input", "targets"),
                "The saved step set has no step with this ID.",
            )
        selected = step.requirements
        if isinstance(target, RequirementTarget):
            selected = tuple(
                r for r in selected if r.requirement_id == target.requirement_ref.requirement_id
            )
            if not selected:
                reject(
                    INVALID_REQUIREMENT_REFERENCE,
                    ("input", "targets"),
                    "target requirement does not exist in saved step",
                )
        else:
            selected_steps.append((target.step_ref, step))
        for declaration in selected:
            requirement_ref = RequirementRef(
                kind="sop_requirement",
                sop_id=ref.sop_id,
                step_set=ref.step_set,
                step_id=ref.step_id,
                requirement_id=declaration.requirement_id,
            )
            requirements[requirement_ref] = declaration
    return requirements, selected_steps


def _evidence(
    inp: EvaluationInput, state: IncidentState, reader: SopSourceReader
) -> dict[str, tuple[AnyEvidenceRecord, ...]]:
    expected = {(r.run_id, r.evidence_id) for r in state.evidence_refs}
    supplied = {(r.run_id, r.evidence_id) for r in inp.evidence_sources}
    if supplied != expected or len(supplied) != len(inp.evidence_sources):
        reject(
            EVALUATION_SCOPE_MISMATCH,
            ("input", "evidence_sources"),
            "catalogue must enumerate the complete saved State evidence scope exactly",
        )
    grouped: dict[str, list[AnyEvidenceRecord]] = defaultdict(list)
    for index, reference in enumerate(inp.evidence_sources):
        record = read_source(
            reader.evidence_json(reference), load_evidence_json, ("evidence_sources", index)
        )
        if (
            record.evidence_id != reference.evidence_id
            or record.schema_id != reference.schema_id
        ):
            reject(
                INPUT_IDENTITY_MISMATCH,
                ("input", "evidence_sources", index),
                "The saved evidence ID or kind differs from the requested record.",
            )
        grouped[record.source_id].append(record)
    return {source: tuple(records) for source, records in grouped.items()}


def _step(
    ref: SopStepReference,
    step: SopStep,
    declarations: Mapping[RequirementRef, SopRequirement],
    step_facts: Mapping[str, tuple[RequirementRef, FactBinding]],
) -> StepResult:
    nodes = predicate_results(step.applicability, step_facts)
    guard = tuple(
        r
        for r, binding in step_facts.values()
        if declarations[r].mandatory and binding.status != "known"
    )
    authorities = tuple(
        AuthorityResult(requirement_ref=r, result=SOP_TRUTH_UNKNOWN)
        for r, _ in step_facts.values()
        if declarations[r].kind == "authority"
    )
    combined = all_truth([nodes[0].result, *(a.result for a in authorities)])
    truth: Truth = SOP_TRUTH_UNKNOWN if guard else combined
    reason: Literal["MANDATORY_UNKNOWN", "APPLICABLE", "NOT_PERMITTED", "PREDICATE_UNKNOWN"] = (
        MANDATORY_UNKNOWN
        if guard
        else SOP_CHECK_APPLICABLE
        if truth == SOP_TRUTH_TRUE
        else SOP_NOT_PERMITTED
        if truth == SOP_TRUTH_FALSE
        else PREDICATE_UNKNOWN
    )
    applicability: Literal["applicable", "not_applicable", "unknown"] = (
        SOP_APPLIES if truth == SOP_TRUTH_TRUE else SOP_DOES_NOT_APPLY if truth == SOP_TRUTH_FALSE else SOP_APPLICABILITY_UNKNOWN
    )
    transitions = []
    for transition in step.transitions:
        checks = predicate_results(transition.condition, step_facts)
        result: Truth = (
            SOP_TRUTH_UNKNOWN
            if guard
            else all_truth([truth, checks[0].result, *(a.result for a in authorities)])
        )
        transitions.append(
            TransitionResult(
                transition_id=transition.transition_id,
                predicate_results=checks,
                predicate_result=checks[0].result,
                result=result,
                reason_code=MANDATORY_UNKNOWN
                if guard
                else STEP_NOT_PERMITTED
                if truth == SOP_TRUTH_FALSE
                else CONDITION_RESULT,
                reason="The mandatory guard and current step permission constrain this transition.",
            )
        )
    return StepResult(
        step_ref=ref,
        predicate_results=nodes,
        predicate_result=nodes[0].result,
        authority_results=authorities,
        mandatory_guard=guard,
        applicability=applicability,
        reason_code=reason,
        reason="Applicability is computed from all authored predicates, authority requirements and the mandatory guard.",
        transition_results=tuple(transitions),
    )
