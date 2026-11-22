"""Complete authored finite-AST evaluation, independent of model reasoning."""

from collections.abc import Iterable, Mapping
from typing import Literal

from incident_platform.sop.evaluation_invariants import all_truth
from incident_platform.sop.evaluation_model import PredicateResult
from incident_platform.sop.evaluation_sources import FactBinding, SourceRef, Truth
from incident_platform.sop.model import (
    CompoundPredicate,
    EqualsPredicate,
    LiteralPredicate,
    Predicate,
    RequirementRef,
)


def equality_truth(value: bool | str, expected: bool | str) -> Truth:
    """Shared strict fact comparison for State and genuine raw-source consumers."""
    return "true" if type(value) is type(expected) and value == expected else "false"


def compound_truth(operator: Literal["all", "any", "not"], values: Iterable[Truth]) -> Truth:
    """Pure strong-Kleene AST operation; no State, sources or acceptance behavior."""
    items = tuple(values)
    if operator == "all":
        return all_truth(items)
    if operator == "any":
        return "true" if "true" in items else "unknown" if "unknown" in items else "false"
    if len(items) != 1:
        raise ValueError("negation requires exactly one operand")
    negated: dict[Truth, Truth] = {"true": "false", "false": "true", "unknown": "unknown"}
    return negated[items[0]]


def predicate_results(
    predicate: Predicate,
    bindings: Mapping[str, tuple[RequirementRef, FactBinding]],
    path: tuple[int, ...] = (),
) -> tuple[PredicateResult, ...]:
    """Record every node in authored preorder; reference arrays remain semantic sets."""
    code: Literal[
        "KNOWN_EQUAL",
        "KNOWN_NOT_EQUAL",
        "UNKNOWN_FACT",
        "MISSING_FACT",
        "CONFLICTED_FACT",
        "ALL_RESULT",
        "ANY_RESULT",
        "NOT_RESULT",
    ]
    if isinstance(predicate, LiteralPredicate):
        return (
            PredicateResult(
                node_path=path,
                result="true" if predicate.value else "false",
                requirement_refs=(),
                source_refs=(),
                reason_code="LITERAL_VALUE",
                reason="The authored boolean literal determines this node.",
            ),
        )
    if isinstance(predicate, EqualsPredicate):
        ref, binding = bindings[predicate.requirement_id]
        truth: Truth = "unknown"
        if binding.status == "known":
            truth = equality_truth(binding.value, predicate.expected)
            code = "KNOWN_EQUAL" if truth == "true" else "KNOWN_NOT_EQUAL"
        else:
            code = (
                "UNKNOWN_FACT"
                if binding.status == "unknown"
                else "MISSING_FACT"
                if binding.status == "missing"
                else "CONFLICTED_FACT"
            )
        return (
            PredicateResult(
                node_path=path,
                result=truth,
                requirement_refs=(ref,),
                source_refs=binding.source_refs,
                reason_code=code,
                reason="Strict equality uses the resolved binding, preserving non-known facts.",
            ),
        )
    if isinstance(predicate, CompoundPredicate):
        branches = [
            predicate_results(child, bindings, path + (i,))
            for i, child in enumerate(predicate.operands)
        ]
        roots = [branch[0] for branch in branches]
        result = compound_truth(predicate.op, (root.result for root in roots))
        code = "ALL_RESULT" if predicate.op == "all" else "ANY_RESULT"
    else:
        branches = [predicate_results(predicate.operand, bindings, path + (0,))]
        roots = [branches[0][0]]
        result = compound_truth("not", (roots[0].result,))
        code = "NOT_RESULT"
    requirements = tuple(dict.fromkeys(ref for root in roots for ref in root.requirement_refs))
    sources: tuple[SourceRef, ...] = tuple(
        dict.fromkeys(ref for root in roots for ref in root.source_refs)
    )
    root = PredicateResult(
        node_path=path,
        result=result,
        requirement_refs=requirements,
        source_refs=sources,
        reason_code=code,
        reason="Strong-Kleene logic includes every authored child diagnostic.",
    )
    return (root, *(node for branch in branches for node in branch))
