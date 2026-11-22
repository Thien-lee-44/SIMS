"""Source-backed SOP evaluation and explicit imported-result recomputation.

No State mutation, source-authentication token, operator adapter or actuation
is supplied here. DT sources require an explicitly installed context service.
Application-owned ports establish retained-source provenance.
"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from typing import Literal

from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import find_json_value_problem
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.dt_facts import DtFactIndex
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    canonical_sop_evaluation_bytes,
    hash_sop_evaluation,
    parse_sop_evaluation,
)
from incident_platform.sop.evaluation_invariants import all_truth
from incident_platform.sop.evaluation_model import (
    AuthorityResult,
    MissingProposal,
    RequirementResult,
    SopEvaluation,
    StepResult,
    TransitionResult,
)
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    ExistingItemBinding,
    FactBinding,
    RequirementTarget,
    StepTarget,
    Truth,
    UnknownFactBinding,
)
from incident_platform.sop.evidence_facts import resolve_evidence_fact
from incident_platform.sop.item_linkage import check_item_bindings
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.model import RequirementRef, SopDefinition, SopRequirement, SopStep
from incident_platform.sop.predicates import predicate_results
from incident_platform.sop.source_context import SopSourceReader, read_source, reject
from incident_platform.state.binding import verify_state_binding
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import IncidentState, SopStepReference


def evaluate_sop(
    evaluation_id: str,
    input: EvaluationInput,
    *,
    retained_state: object,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
) -> SopEvaluation:
    """Recompute facts, declarations, full ASTs and links from application sources.

    A returned artifact records this calculation; its type/hash is never an
    authorization capability. Future consumption gates must recompute with the
    independently selected application sources and policy again.
    """
    inp, state = _validated_input(input, retained_state)
    if (inp.resolver_id, inp.resolver_rules_version) != (
        source_reader.resolver_id,
        source_reader.resolver_rules_version,
    ):
        reject(
            "UNTRUSTED_SOURCE_CONTEXT",
            ("input",),
            "resolver identity differs from the application source adapter",
        )
    if inp.operator_sources or (context_service is None and (inp.dt_snapshots or inp.dt_contexts)):
        reject(
            "UNTRUSTED_SOURCE_CONTEXT",
            ("input",),
            "this evidence-only evaluator has no verified DT/operator source adapter",
        )
    requirements, steps = _declarations(inp, source_reader)
    records = _evidence(inp, state, source_reader)
    dt_facts = DtFactIndex(inp, context_service) if context_service is not None else None
    history = source_reader.history_for(inp.state)
    if history is None:
        reject(
            "UNTRUSTED_SOURCE_CONTEXT",
            ("history",),
            "a complete application-owned history view is required",
        )
    retained_current_hash = check_item_bindings(inp, state, requirements, history, evaluation_id)
    results = []
    for ref, declaration in requirements.items():
        binding: FactBinding
        if declaration.kind == "evidence":
            binding = resolve_evidence_fact(declaration, state, records)
        elif declaration.kind == "context" and dt_facts is not None:
            binding = dt_facts.resolve(declaration)
        else:
            binding = UnknownFactBinding(
                status="unknown",
                reason_code="SOURCE_POLICY_UNAVAILABLE",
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
        by_step[(ref.sop_id, ref.sop_data_version, ref.step_id)][ref.requirement_id] = (
            ref,
            binding,
        )
    step_results = tuple(
        _step(ref, step, requirements, by_step[(ref.sop_id, ref.sop_data_version, ref.step_id)])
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
            schema_version="1.0.0",
            evaluation_id=evaluation_id,
            evaluator_rules_version="sop-applicability-r1",
            input=inp,
            requirement_results=tuple(results),
            step_results=step_results,
            missing_item_links=links,
            missing_item_proposals=proposals,
        )
    except ValidationError as exc:
        raise SopEvaluationValidationError(tuple(violations_from_pydantic(exc))) from exc
    if retained_current_hash is not None and retained_current_hash != hash_sop_evaluation(result):
        reject(
            "INPUT_IDENTITY_MISMATCH",
            ("history",),
            "current evaluation identity already has different retained content",
        )
    return result


def recompute_sop_evaluation(
    candidate: object,
    *,
    retained_state: object,
    source_reader: SopSourceReader,
    context_service: ContextService | None = None,
) -> SopEvaluation:
    """Compare the complete imported artifact with independently recomputed output."""
    parsed = parse_sop_evaluation(candidate)
    expected = evaluate_sop(
        parsed.evaluation_id,
        parsed.input,
        retained_state=retained_state,
        source_reader=source_reader,
        context_service=context_service,
    )
    if canonical_sop_evaluation_bytes(parsed) != canonical_sop_evaluation_bytes(expected):
        reject(
            "EVALUATION_RESULT_MISMATCH",
            (),
            "imported evaluation differs from retained-source recomputation",
        )
    return expected


def _source_snapshot(value: object, loc: tuple[str, ...]) -> object:
    try:
        return source_snapshot(value)
    except AttributeError:
        # Incomplete unchecked model internals must not leak an extraction error;
        # keep this catch outside all application source-provider calls.
        reject("INVALID_JSON_VALUE", loc, "source model metadata is incomplete or unreadable")


def _validated_input(
    input: EvaluationInput, retained_state: object
) -> tuple[EvaluationInput, IncidentState]:
    try:
        document = _source_snapshot(input, ("input",))
        problem = find_json_value_problem(document)
        if problem is not None:
            reject("INVALID_JSON_VALUE", ("input",), problem)
        inp = EvaluationInput.model_validate(document)
        state = parse_incident_state(_source_snapshot(retained_state, ("input", "state")))
        verify_state_binding(inp.state, state)
        return inp, state
    except SourceSnapshotError as exc:
        raise SopEvaluationValidationError(exc.violations) from exc
    except ValidationError as exc:
        raise SopEvaluationValidationError(tuple(violations_from_pydantic(exc))) from exc
    except IncidentStateValidationError as exc:
        raise SopEvaluationValidationError(exc.violations) from exc
    except EnvelopeError as exc:
        reject(
            exc.code.value,
            ("input", "state"),
            "State binding/retained State has an invalid exact envelope",
        )


def _declarations(
    inp: EvaluationInput, reader: SopSourceReader
) -> tuple[dict[RequirementRef, SopRequirement], list[tuple[SopStepReference, SopStep]]]:
    step_keys = {
        (t.step_ref.sop_id, t.step_ref.sop_data_version, t.step_ref.step_id)
        for t in inp.targets
        if isinstance(t, StepTarget)
    }
    requirement_targets = [
        t.requirement_ref for t in inp.targets if isinstance(t, RequirementTarget)
    ]
    if any((r.sop_id, r.sop_data_version, r.step_id) in step_keys for r in requirement_targets):
        reject(
            "EVALUATION_SCOPE_MISMATCH",
            ("input", "targets"),
            "step and requirement targets overlap",
        )
    pairs = {key[:2] for key in step_keys} | {
        (r.sop_id, r.sop_data_version) for r in requirement_targets
    }
    if {(r.sop_id, r.sop_data_version) for r in inp.sop_sources} != pairs or len(
        inp.sop_sources
    ) != len(pairs):
        reject(
            "EVALUATION_SCOPE_MISMATCH",
            ("input", "sop_sources"),
            "SOP sources must match distinct targeted versions exactly",
        )
    definitions: dict[tuple[str, str], SopDefinition] = {}
    for index, reference in enumerate(inp.sop_sources):
        definition = read_source(
            reader.sop_json(reference), load_sop_definition_json, ("sop_sources", index)
        )
        if (definition.sop_id, definition.sop_data_version) != (
            reference.sop_id,
            reference.sop_data_version,
        ) or asdict(hash_sop_definition(definition)) != reference.artifact_hash.model_dump():
            reject(
                "INPUT_IDENTITY_MISMATCH",
                ("input", "sop_sources", index),
                "SOP identity/hash differs from retained source",
            )
        definitions[(definition.sop_id, definition.sop_data_version)] = definition
    step_index = {
        (d.sop_id, d.sop_data_version, step.step_id): step
        for d in definitions.values()
        for step in d.steps
    }
    requirements = {}
    selected_steps = []
    for target in inp.targets:
        ref = target.step_ref if isinstance(target, StepTarget) else target.requirement_ref
        step = step_index.get((ref.sop_id, ref.sop_data_version, ref.step_id))
        if step is None:
            reject(
                "INVALID_SOP_REFERENCE",
                ("input", "targets"),
                "target step does not exist in retained SOP version",
            )
        selected = step.requirements
        if isinstance(target, RequirementTarget):
            selected = tuple(
                r for r in selected if r.requirement_id == target.requirement_ref.requirement_id
            )
            if not selected:
                reject(
                    "INVALID_REQUIREMENT_REFERENCE",
                    ("input", "targets"),
                    "target requirement does not exist in retained step",
                )
        else:
            selected_steps.append((target.step_ref, step))
        for declaration in selected:
            requirement_ref = RequirementRef(
                kind="sop_requirement",
                sop_id=ref.sop_id,
                sop_data_version=ref.sop_data_version,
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
            "EVALUATION_SCOPE_MISMATCH",
            ("input", "evidence_sources"),
            "catalogue must enumerate the complete retained State evidence scope exactly",
        )
    grouped: dict[str, list[AnyEvidenceRecord]] = defaultdict(list)
    for index, reference in enumerate(inp.evidence_sources):
        record = read_source(
            reader.evidence_json(reference), load_evidence_json, ("evidence_sources", index)
        )
        if (
            record.evidence_id != reference.evidence_id
            or record.schema_version != reference.schema_version
        ):
            reject(
                "INPUT_IDENTITY_MISMATCH",
                ("input", "evidence_sources", index),
                "canonical evidence identity/version differs from its catalogue",
            )
        grouped[record.source_id].append(record)
    return {source: tuple(records) for source, records in grouped.items()}


def _step(
    ref: SopStepReference,
    step: SopStep,
    declarations: Mapping[RequirementRef, SopRequirement],
    local: Mapping[str, tuple[RequirementRef, FactBinding]],
) -> StepResult:
    nodes = predicate_results(step.applicability, local)
    guard = tuple(
        r
        for r, binding in local.values()
        if declarations[r].mandatory and binding.status != "known"
    )
    authorities = tuple(
        AuthorityResult(requirement_ref=r, result="unknown")
        for r, _ in local.values()
        if declarations[r].kind == "authority"
    )
    combined = all_truth([nodes[0].result, *(a.result for a in authorities)])
    truth: Truth = "unknown" if guard else combined
    reason: Literal["MANDATORY_UNKNOWN", "APPLICABLE", "NOT_PERMITTED", "PREDICATE_UNKNOWN"] = (
        "MANDATORY_UNKNOWN"
        if guard
        else "APPLICABLE"
        if truth == "true"
        else "NOT_PERMITTED"
        if truth == "false"
        else "PREDICATE_UNKNOWN"
    )
    applicability: Literal["applicable", "not_applicable", "unknown"] = (
        "applicable" if truth == "true" else "not_applicable" if truth == "false" else "unknown"
    )
    transitions = []
    for transition in step.transitions:
        diagnostics = predicate_results(transition.condition, local)
        result: Truth = (
            "unknown"
            if guard
            else all_truth([truth, diagnostics[0].result, *(a.result for a in authorities)])
        )
        transitions.append(
            TransitionResult(
                transition_id=transition.transition_id,
                predicate_results=diagnostics,
                predicate_result=diagnostics[0].result,
                result=result,
                reason_code="MANDATORY_UNKNOWN"
                if guard
                else "STEP_NOT_PERMITTED"
                if truth == "false"
                else "CONDITION_RESULT",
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
