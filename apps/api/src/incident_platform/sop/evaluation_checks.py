"""Check that the fields of a procedure result agree with each other."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from incident_platform.contracts.errors import INPUT_IDENTITY_MISMATCH, ContractViolation
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import (
    ALL_RESULT,
    ANY_RESULT,
    CONDITION_RESULT,
    CONFLICTED_FACT,
    EVALUATION_RESULT_MISMATCH,
    EVALUATION_SCOPE_MISMATCH,
    INVALID_MISSING_ITEM_LINK,
    INVALID_SOURCE_SPEC,
    KNOWN_EQUAL,
    KNOWN_NOT_EQUAL,
    LITERAL_VALUE,
    MANDATORY_UNKNOWN,
    MISSING_FACT,
    NOT_RESULT,
    PREDICATE_UNKNOWN,
    SOP_CHECK_APPLICABLE,
    SOP_NOT_PERMITTED,
    UNKNOWN_FACT,
)
from incident_platform.contracts.reply_check_codes import DUPLICATE_COMPONENT_ID, STEP_NOT_PERMITTED
from incident_platform.sop.definition_model import RequirementRef
from incident_platform.sop.evaluation_sources import (
    SOP_TRUTH_FALSE,
    SOP_TRUTH_TRUE,
    SOP_TRUTH_UNKNOWN,
    SOURCE_FACT_UNKNOWN,
    DtAttributeRef,
    DtContextArtifactRef,
    EvidenceFieldRef,
    ExistingItemBinding,
    FactBinding,
    KnownFactBinding,
    OperatorGrantRef,
    RequirementTarget,
    SourceRef,
    StepTarget,
    Truth,
)
from incident_platform.state.model import (
    SopStepReference as StepRef,
)

if TYPE_CHECKING:
    from incident_platform.sop.evaluation_model import PredicateResult, SopEvaluation, StepResult

Loc = tuple[str | int, ...]
RequirementKey = tuple[str, str, str, str]
StepKey = tuple[str, str, str]


@dataclass(frozen=True)
class _SourceCatalogue:
    evidence: frozenset[tuple[str, str]]
    contexts: frozenset[DtContextArtifactRef]
    operators: frozenset[tuple[str, str, str, str]]


def step_key(ref: StepRef | RequirementRef) -> StepKey:
    return ref.sop_id, ref.step_set, ref.step_id


def requirement_key(ref: RequirementRef) -> RequirementKey:
    return (*step_key(ref), ref.requirement_id)


def duplicate_keys(keys: Iterable[tuple[str, ...]], loc: Loc) -> list[ContractViolation]:
    seen: set[tuple[str, ...]] = set()
    errors: list[ContractViolation] = []
    for index, key in enumerate(keys):
        if key in seen:
            errors.append(
                ContractViolation(
                    DUPLICATE_COMPONENT_ID, loc + (index,), "duplicate scoped identity"
                )
            )
        seen.add(key)
    return errors


def all_truth(values: Iterable[Truth]) -> Truth:
    items = tuple(values)
    if SOP_TRUTH_FALSE in items:
        return SOP_TRUTH_FALSE
    return SOP_TRUTH_UNKNOWN if SOP_TRUTH_UNKNOWN in items else SOP_TRUTH_TRUE


def _any_truth(values: Iterable[Truth]) -> Truth:
    items = tuple(values)
    if SOP_TRUTH_TRUE in items:
        return SOP_TRUTH_TRUE
    return SOP_TRUTH_UNKNOWN if SOP_TRUTH_UNKNOWN in items else SOP_TRUTH_FALSE


def _mismatch(loc: Loc, message: str) -> ContractViolation:
    return ContractViolation(EVALUATION_RESULT_MISMATCH, loc, message)


def inspection_violations(evaluation: "SopEvaluation") -> list[ContractViolation]:
    inp = evaluation.input
    errors: list[ContractViolation] = []
    step_targets = {step_key(t.step_ref) for t in inp.targets if isinstance(t, StepTarget)}
    req_targets = {
        requirement_key(t.requirement_ref) for t in inp.targets if isinstance(t, RequirementTarget)
    }
    if any(key[:3] in step_targets for key in req_targets):
        errors.append(
            ContractViolation(
                EVALUATION_SCOPE_MISMATCH,
                ("input", "targets"),
                "overlapping step and requirement targets",
            )
        )
    sop_pairs = {key[:2] for key in step_targets} | {key[:2] for key in req_targets}
    supplied_pairs = {(ref.sop_id, ref.step_set) for ref in inp.sop_sources}
    if sop_pairs != supplied_pairs:
        errors.append(
            ContractViolation(
                EVALUATION_SCOPE_MISMATCH,
                ("input", "sop_sources"),
                "SOP catalogue must match the target versions exactly",
            )
        )
    errors.extend(
        duplicate_keys(
            ((r.sop_id, r.step_set) for r in inp.sop_sources), ("input", "sop_sources")
        )
    )
    errors.extend(
        duplicate_keys(
            ((r.run_id, r.evidence_id) for r in inp.evidence_sources), ("input", "evidence_sources")
        )
    )
    errors.extend(
        duplicate_keys(((r.context_id,) for r in inp.dt_contexts), ("input", "dt_contexts"))
    )
    errors.extend(
        duplicate_keys(
            (
                (r.operator_decision_id, r.authority_id, r.policy_id, r.policy_version)
                for r in inp.operator_sources
            ),
            ("input", "operator_sources"),
        )
    )
    for index, ref in enumerate(inp.evidence_sources):
        if ref.run_id != inp.state.run_id:
            errors.append(
                ContractViolation(
                    INPUT_IDENTITY_MISMATCH,
                    ("input", "evidence_sources", index, "run_id"),
                    "evidence catalogue crosses the input run",
                )
            )
    if inp.dt_contexts and not inp.map_refs:
        errors.append(
            ContractViolation(
                EVALUATION_SCOPE_MISMATCH,
                ("input", "dt_contexts"),
                "Digital Twin results need a reference to the selected map.",
            )
        )

    catalogue = _SourceCatalogue(
        frozenset((r.run_id, r.evidence_id) for r in inp.evidence_sources),
        frozenset(inp.dt_contexts),
        frozenset(
            (r.operator_decision_id, r.authority_id, r.policy_id, r.policy_version)
            for r in inp.operator_sources
        ),
    )
    results = {requirement_key(r.requirement_ref): r for r in evaluation.requirement_results}
    bindings_by_key = {key: result.binding for key, result in results.items()}
    errors.extend(
        duplicate_keys(
            (requirement_key(r.requirement_ref) for r in evaluation.requirement_results),
            ("requirement_results",),
        )
    )
    for index, result in enumerate(evaluation.requirement_results):
        key = requirement_key(result.requirement_ref)
        if key not in req_targets and key[:3] not in step_targets:
            errors.append(
                ContractViolation(
                    EVALUATION_SCOPE_MISMATCH,
                    ("requirement_results", index),
                    "requirement result lies outside explicit targets",
                )
            )
        kinds = {ref.kind for ref in result.binding.source_refs}
        if len(kinds) > 1:
            errors.append(
                ContractViolation(
                    INVALID_SOURCE_SPEC,
                    ("requirement_results", index, "binding", "source_refs"),
                    "one requirement cannot mix declaration source kinds",
                )
            )
        if result.binding.conflict_refs:
            identities = {
                (r.run_id, r.evidence_id)
                for r in result.binding.source_refs
                if isinstance(r, EvidenceFieldRef)
            }
            if len(identities) < 2:
                errors.append(
                    _mismatch(
                        ("requirement_results", index, "binding", "conflict_refs"),
                        "State audit links require two distinct evidence witness identities",
                    )
                )
        for source_index, source_ref in enumerate(result.binding.source_refs):
            errors.extend(
                _source_scope(
                    source_ref,
                    catalogue,
                    ("requirement_results", index, "binding", "source_refs", source_index),
                )
            )
    if not req_targets.issubset(results):
        errors.append(
            ContractViolation(
                EVALUATION_SCOPE_MISMATCH,
                ("requirement_results",),
                "every requirement target needs its result",
            )
        )

    errors.extend(
        duplicate_keys((step_key(r.step_ref) for r in evaluation.step_results), ("step_results",))
    )
    if {step_key(r.step_ref) for r in evaluation.step_results} != step_targets:
        errors.append(
            ContractViolation(
                EVALUATION_SCOPE_MISMATCH,
                ("step_results",),
                "step results must match step targets exactly",
            )
        )
    for index, step in enumerate(evaluation.step_results):
        errors.extend(_step_claims(step, bindings_by_key, index))

    errors.extend(
        duplicate_keys(
            (requirement_key(b.requirement_ref) for b in inp.item_bindings),
            ("input", "item_bindings"),
        )
    )
    errors.extend(
        duplicate_keys(
            ((b.missing_information_id,) for b in inp.item_bindings), ("input", "item_bindings")
        )
    )
    bindings = {requirement_key(b.requirement_ref): b for b in inp.item_bindings}
    for index, binding in enumerate(inp.item_bindings):
        if (
            isinstance(binding, ExistingItemBinding)
            and binding.prior_evaluation.evaluation_id == evaluation.evaluation_id
        ):
            errors.append(
                ContractViolation(
                    INVALID_MISSING_ITEM_LINK,
                    ("input", "item_bindings", index),
                    "an existing item cannot cite the current evaluation as its prior",
                )
            )
        if requirement_key(binding.requirement_ref) not in results:
            errors.append(
                ContractViolation(
                    INVALID_MISSING_ITEM_LINK,
                    ("input", "item_bindings", index),
                    "This link needs a check result for the same requirement and target.",
                )
            )
    expected_links = {
        key: b
        for key, b in bindings.items()
        if key in results
        and (results[key].binding.status != "known" or isinstance(b, ExistingItemBinding))
    }
    errors.extend(
        duplicate_keys(
            (requirement_key(b.requirement_ref) for b in evaluation.missing_item_links),
            ("missing_item_links",),
        )
    )
    actual_links = {requirement_key(b.requirement_ref): b for b in evaluation.missing_item_links}
    if actual_links != expected_links:
        errors.append(
            ContractViolation(
                INVALID_MISSING_ITEM_LINK,
                ("missing_item_links",),
                "Missing links must match the eligible input records.",
            )
        )
    expected_proposals = {
        key: b for key, b in expected_links.items() if not isinstance(b, ExistingItemBinding)
    }
    errors.extend(
        duplicate_keys(
            (requirement_key(b.requirement_ref) for b in evaluation.missing_item_proposals),
            ("missing_item_proposals",),
        )
    )
    proposals = {requirement_key(b.requirement_ref): b for b in evaluation.missing_item_proposals}
    if proposals.keys() != expected_proposals.keys() or any(
        proposals[key].missing_information_id != expected_proposals[key].missing_information_id
        for key in proposals.keys() & expected_proposals.keys()
    ):
        errors.append(
            ContractViolation(
                INVALID_MISSING_ITEM_LINK,
                ("missing_item_proposals",),
                "proposals must match proposed non-known item links",
            )
        )
    for index, step in enumerate(evaluation.step_results):
        expected_guard = {
            key
            for key in bindings
            if key[:3] == step_key(step.step_ref)
            and key in results
            and results[key].binding.status != "known"
        }
        if {requirement_key(ref) for ref in step.mandatory_guard} != expected_guard:
            errors.append(
                _mismatch(
                    ("step_results", index, "mandatory_guard"),
                    "guard must match non-known input mandatory-item bindings",
                )
            )
        if any(requirement_key(ref) not in bindings for ref in step.mandatory_guard):
            errors.append(
                ContractViolation(
                    INVALID_MISSING_ITEM_LINK,
                    ("step_results", index, "mandatory_guard"),
                    "mandatory guard needs explicit item bindings",
                )
            )
    return errors


def _source_scope(ref: SourceRef, catalogue: _SourceCatalogue, loc: Loc) -> list[ContractViolation]:
    valid = False
    if isinstance(ref, EvidenceFieldRef):
        valid = (ref.run_id, ref.evidence_id) in catalogue.evidence
    elif isinstance(ref, DtAttributeRef):
        valid = ref.context in catalogue.contexts
    elif isinstance(ref, OperatorGrantRef):
        valid = (
            ref.operator_decision_id,
            ref.authority_id,
            ref.policy_id,
            ref.policy_version,
        ) in catalogue.operators
    if valid:
        return []
    return [
        ContractViolation(
            EVALUATION_SCOPE_MISMATCH,
            loc,
            "source claim does not match the explicit input catalogue",
        )
    ]


def _step_claims(
    step: "StepResult", requirements: dict[RequirementKey, FactBinding], index: int
) -> list[ContractViolation]:
    loc: Loc = ("step_results", index)
    errors = _predicate_claims(
        step.predicate_results, requirements, step.step_ref, loc + ("predicate_results",)
    )
    if step.predicate_result != step.predicate_results[0].result:
        errors.append(
            _mismatch(loc + ("predicate_result",), "step summary must match its root predicate")
        )
    errors.extend(
        duplicate_keys(
            (requirement_key(a.requirement_ref) for a in step.authority_results),
            loc + ("authority_results",),
        )
    )
    for authority in step.authority_results:
        key = requirement_key(authority.requirement_ref)
        binding = requirements.get(key)
        if key[:3] != step_key(step.step_ref) or binding is None:
            errors.append(
                _mismatch(
                    loc + ("authority_results",),
                    "The authority claim must reference a requirement in this procedure step.",
                )
            )
            continue
        expected: Truth = SOP_TRUTH_UNKNOWN
        if isinstance(binding, KnownFactBinding):
            if not isinstance(binding.value, bool):
                errors.append(
                    _mismatch(loc + ("authority_results",), "authority value must be boolean")
                )
            else:
                expected = SOP_TRUTH_TRUE if binding.value else SOP_TRUTH_FALSE
        if authority.result != expected:
            errors.append(
                _mismatch(
                    loc + ("authority_results",), "authority truth does not match its binding claim"
                )
            )
        if binding.status != "known" and authority.requirement_ref not in step.mandatory_guard:
            errors.append(
                _mismatch(loc + ("mandatory_guard",), "non-known authority is a mandatory guard")
            )
    for ref in step.mandatory_guard:
        binding = requirements.get(requirement_key(ref))
        if step_key(ref) != step_key(step.step_ref) or binding is None or binding.status == "known":
            errors.append(
                _mismatch(
                    loc + ("mandatory_guard",), "The condition must name requirements in this step with unknown values."
                )
            )
    combined = all_truth([step.predicate_result, *(a.result for a in step.authority_results)])
    final: Truth = SOP_TRUTH_UNKNOWN if step.mandatory_guard else combined
    expected_status = {
        SOP_TRUTH_TRUE: SOP_APPLIES,
        SOP_TRUTH_FALSE: SOP_DOES_NOT_APPLY,
        SOP_TRUTH_UNKNOWN: SOP_APPLICABILITY_UNKNOWN,
    }[final]
    expected_reason = (
        MANDATORY_UNKNOWN
        if step.mandatory_guard
        else {
            SOP_TRUTH_TRUE: SOP_CHECK_APPLICABLE,
            SOP_TRUTH_FALSE: SOP_NOT_PERMITTED,
            SOP_TRUTH_UNKNOWN: PREDICATE_UNKNOWN,
        }[combined]
    )
    if step.applicability != expected_status or step.reason_code != expected_reason:
        errors.append(
            _mismatch(loc, "step status/reason contradicts claimed predicate, authority or guard")
        )
    errors.extend(
        duplicate_keys(
            ((t.transition_id,) for t in step.transition_results), loc + ("transition_results",)
        )
    )
    for ti, transition in enumerate(step.transition_results):
        tl = loc + ("transition_results", ti)
        errors.extend(
            _predicate_claims(
                transition.predicate_results,
                requirements,
                step.step_ref,
                tl + ("predicate_results",),
            )
        )
        if transition.predicate_result != transition.predicate_results[0].result:
            errors.append(_mismatch(tl, "transition summary must match its root predicate"))
        expected_truth: Truth = (
            SOP_TRUTH_UNKNOWN
            if step.mandatory_guard
            else all_truth(
                [final, transition.predicate_result, *(a.result for a in step.authority_results)]
            )
        )
        reason = (
            MANDATORY_UNKNOWN
            if step.mandatory_guard
            else (STEP_NOT_PERMITTED if final == SOP_TRUTH_FALSE else CONDITION_RESULT)
        )
        if transition.result != expected_truth or transition.reason_code != reason:
            errors.append(
                _mismatch(tl, "transition status/reason contradicts the claimed guard and step")
            )
    return errors


def _predicate_claims(
    nodes: tuple["PredicateResult", ...],
    requirements: dict[RequirementKey, FactBinding],
    step: StepRef,
    loc: Loc,
) -> list[ContractViolation]:
    errors: list[ContractViolation] = []
    paths = [node.node_path for node in nodes]
    if paths[0] != () or len(set(paths)) != len(paths) or paths != sorted(paths):
        return [_mismatch(loc, "predicate nodes must have unique preorder paths beginning at root")]
    by_path = {node.node_path: node for node in nodes}
    children_by_parent: dict[tuple[int, ...], list[PredicateResult]] = {}
    for child in nodes:
        if child.node_path:
            children_by_parent.setdefault(child.node_path[:-1], []).append(child)
    negation: dict[Truth, Truth] = {SOP_TRUTH_TRUE: SOP_TRUTH_FALSE, SOP_TRUTH_FALSE: SOP_TRUTH_TRUE, SOP_TRUTH_UNKNOWN: SOP_TRUTH_UNKNOWN}
    for index, node in enumerate(nodes):
        nl = loc + (index,)
        if node.node_path and node.node_path[:-1] not in by_path:
            errors.append(_mismatch(nl, "predicate node has no parent"))
        children = children_by_parent.get(node.node_path, [])
        branch = node.reason_code in (ALL_RESULT, ANY_RESULT, NOT_RESULT)
        if branch:
            if not children or [n.node_path[-1] for n in children] != list(range(len(children))):
                errors.append(_mismatch(nl, "branch needs contiguous child paths"))
            if node.reason_code == NOT_RESULT and len(children) != 1:
                errors.append(_mismatch(nl, "not needs exactly one child"))
            refs = {r for child in children for r in child.requirement_refs}
            sources = {r for child in children for r in child.source_refs}
            if set(node.requirement_refs) != refs or set(node.source_refs) != sources:
                errors.append(
                    _mismatch(nl, "branch references must equal the union of child claims")
                )
            if children:
                if node.reason_code == ALL_RESULT:
                    expected = all_truth(n.result for n in children)
                elif node.reason_code == ANY_RESULT:
                    expected = _any_truth(n.result for n in children)
                else:
                    expected = negation[children[0].result]
                if node.result != expected:
                    errors.append(_mismatch(nl, "branch truth contradicts child claims"))
        elif children:
            errors.append(_mismatch(nl, "leaf cannot have children"))
        if node.reason_code == LITERAL_VALUE:
            if node.result == SOP_TRUTH_UNKNOWN or node.requirement_refs or node.source_refs:
                errors.append(_mismatch(nl, "literal must be a reference-free boolean truth"))
        elif not branch:
            if len(node.requirement_refs) != 1:
                errors.append(_mismatch(nl, "equality check needs exactly one requirement"))
                continue
            ref = node.requirement_refs[0]
            binding = requirements.get(requirement_key(ref))
            if step_key(ref) != step_key(step) or binding is None:
                errors.append(_mismatch(nl, "The requirement is from a different procedure step."))
                continue
            if set(node.source_refs) != set(binding.source_refs):
                errors.append(_mismatch(nl, "leaf sources must match its binding claim"))
            expected_code = {
                SOURCE_FACT_UNKNOWN: UNKNOWN_FACT,
                "missing": MISSING_FACT,
                "conflicted": CONFLICTED_FACT,
            }.get(binding.status)
            if expected_code is None:
                if node.reason_code not in (KNOWN_EQUAL, KNOWN_NOT_EQUAL) or node.result != (
                    SOP_TRUTH_TRUE if node.reason_code == KNOWN_EQUAL else SOP_TRUTH_FALSE
                ):
                    errors.append(_mismatch(nl, "known equality reason/truth is inconsistent"))
            elif node.reason_code != expected_code or node.result != SOP_TRUTH_UNKNOWN:
                errors.append(_mismatch(nl, "non-known equality reason/truth must stay unknown"))
    return errors
