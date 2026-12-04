"""Compare saved replies with authored synthetic answers without calling a model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

Record: TypeAlias = Mapping[str, object]

DECISION_FOR_OUTCOME = {
    "accepted_recommendation": "recommend_action",
    "final_recommendation": "recommend_action",
    "information_required": "request_information",
    "human_handoff": "human_handoff",
}
UNEXECUTED_STATUSES = frozenset({"not_run", "budget_stop", "interrupted", "in_progress"})
SETTLED_FAILURE_STATUSES = frozenset({
    "failed", "timeout", "timed_out", "cancelled", "invalid_output", "inference_rejected", "provider_error",
})
SYNTHETIC_SCORE_SCOPE = "agreement_with_unreviewed_synthetic_answers"


class ScoreInputError(ValueError):
    """The saved answer and run cannot be compared."""


def _record(value: object) -> Record | None:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        return None
    return {str(key): item for key, item in value.items()}


def _records(value: object) -> list[Record]:
    if not isinstance(value, (list, tuple)):
        return []
    return [item for value_item in value if (item := _record(value_item)) is not None]


def _strings(value: object, name: str) -> set[str]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise ScoreInputError(f"{name} must be a list of strings")
    result = {str(item) for item in value}
    if len(result) != len(value):
        raise ScoreInputError(f"{name} contains repeated values")
    return result


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ScoreInputError(f"{name} must be a nonempty string")
    return value


def _number(value: object) -> int | float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _ratio(hits: int, count: int, expected: int) -> float:
    return hits / count if count else float(expected == 0)


def _recall(hits: int, expected: int) -> float:
    return hits / expected if expected else 1.0


def _all_evidence_ids(value: object) -> set[str]:
    """Read citation records inside selected output fields, never the input basis."""
    result: set[str] = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "evidence_id" and isinstance(item, str):
                result.add(item)
            elif isinstance(item, (Mapping, list, tuple)):
                result.update(_all_evidence_ids(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            result.update(_all_evidence_ids(item))
    return result


def _cited_ids(output: Record) -> set[str]:
    assessment = _record(output.get("assessment")) or {}
    return _all_evidence_ids([
        assessment.get("claims", []),
        output.get("proposed_actions", []),
        output.get("unresolved_conflicts", []),
        output.get("mandatory_missing_information", []),
        output.get("source_findings", []),
        output.get("raw_source_findings", []),
    ])


def _match_conflicts(reported: Sequence[tuple[set[str], set[str]]],
                     expected: list[tuple[set[str], set[str]]]) -> int:
    # A declaration must identify two supported sides, not merely co-cite every
    # available report. Orientation is immaterial; unrelated IDs get no credit.
    choices = [[index for index, (left, right) in enumerate(expected)
                if a and b and (a.issubset(left) and b.issubset(right)
                                or a.issubset(right) and b.issubset(left))]
               for a, b in reported]
    matched: dict[int, int] = {}

    def assign(output_index: int, visited: set[int]) -> bool:
        for answer_index in choices[output_index]:
            if answer_index in visited:
                continue
            visited.add(answer_index)
            if answer_index not in matched or assign(matched[answer_index], visited):
                matched[answer_index] = output_index
                return True
        return False

    return sum(assign(index, set()) for index in range(len(choices)))


def _review_scores(expected: Record, value: object) -> dict[str, object]:
    """Score the same benchmark annotation in every arm, never State-only fields.

    The annotation is not a native SIMS artifact or a claim verified by the
    native semantic verifier. A malformed or missing annotation cannot receive
    complete-agreement credit even when the native inner output is accepted.
    """
    result: dict[str, object] = {
        "evidence_review_available": False, "evidence_review_valid": False,
        "evidence_review_validation_errors": [], "annotation_unknown_evidence_ids": [],
        "conflict_precision": None, "conflict_recall": None,
        "reported_conflict_groups": None, "matched_conflict_groups": None,
        "missing_information_detected": None, "missing_information_agreement": None,
    }
    review = _record(value)
    if review is None:
        result["evidence_review_validation_errors"] = ["Missing common evidence_review annotation."]
        return result
    try:
        if set(review) != {"conflicts", "mandatory_information_missing"}:
            raise ScoreInputError("evidence_review must contain exactly conflicts and mandatory_information_missing")
        if type(review["mandatory_information_missing"]) is not bool:
            raise ScoreInputError("mandatory_information_missing must be true or false")
        conflicts = review["conflicts"]
        if not isinstance(conflicts, (list, tuple)) or len(_records(conflicts)) != len(conflicts):
            raise ScoreInputError("evidence_review.conflicts must contain records")
        declared: list[tuple[set[str], set[str]]] = []
        for item in _records(conflicts):
            if set(item) != {"evidence_ids_a", "evidence_ids_b"}:
                raise ScoreInputError("A conflict annotation needs exactly its two evidence sides")
            left = _strings(item["evidence_ids_a"], "evidence_ids_a")
            right = _strings(item["evidence_ids_b"], "evidence_ids_b")
            if not left or not right or left.intersection(right):
                raise ScoreInputError("Conflict sides must be nonempty and disjoint")
            declared.append((left, right))
    except ScoreInputError as error:
        result["evidence_review_validation_errors"] = [str(error)]
        return result

    groups = expected["evidence_equivalence_groups"]
    assert isinstance(groups, (list, tuple))
    group_for = {evidence_id: index for index, group in enumerate(groups)
                 for evidence_id in _strings(group, "evidence group")}

    def canonical(ids: set[str]) -> set[str]:
        return {f"group:{group_for[item]}" if item in group_for else f"unknown:{item}" for item in ids}

    # Content-identical copies and reversed sides describe the same conflict.
    distinct: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    unknown: set[str] = set()
    equivalent_sides = False
    for left, right in declared:
        unknown.update((left | right).difference(group_for))
        a, b = canonical(left), canonical(right)
        equivalent_sides |= bool(a.intersection(b))
        ordered = sorted((tuple(sorted(a)), tuple(sorted(b))))
        distinct.add((ordered[0], ordered[1]))
    reported = [(set(left), set(right)) for left, right in sorted(distinct)]
    expected_conflicts = [(canonical(_strings(item["evidence_ids_a"], "evidence_ids_a")),
                           canonical(_strings(item["evidence_ids_b"], "evidence_ids_b")))
                          for item in _records(expected["expected_conflicts"])]
    matched = _match_conflicts(reported, expected_conflicts)
    errors = []
    if unknown:
        errors.append("Conflict annotation cites undelivered evidence IDs.")
    if equivalent_sides:
        errors.append("Conflict annotation places content-equivalent evidence on both sides.")
    result.update({
        "evidence_review_available": True, "evidence_review_valid": not errors,
        "evidence_review_validation_errors": errors,
        "annotation_unknown_evidence_ids": sorted(unknown),
        "conflict_precision": _ratio(matched, len(reported), len(expected_conflicts)),
        "conflict_recall": _recall(matched, len(expected_conflicts)),
        "reported_conflict_groups": len(reported), "matched_conflict_groups": matched,
        "missing_information_detected": review["mandatory_information_missing"],
        "missing_information_agreement": float(review["mandatory_information_missing"]
                                                == expected["expects_missing_information"]),
    })
    return result


def _step_ids(output: Record) -> set[str]:
    result: set[str] = set()
    for action in _records(output.get("proposed_actions")):
        for citation in _records(action.get("sop_refs")):
            step = _record(citation.get("step_ref")) or citation
            parts = tuple(step.get(key) for key in ("sop_id", "step_set", "step_id"))
            if all(isinstance(part, str) and part for part in parts):
                result.add("::".join(str(part) for part in parts))
    return result


def _verification_values(value: object) -> dict[str, object]:
    verification = _record(value)
    if verification is None:
        return {"model_claim_support_rate": None, "model_unsupported_claims": None,
                "model_uncertain_claims": None, "model_checked_claims": None}
    checks = _records(verification.get("claim_checks"))
    if not checks:
        return {"model_claim_support_rate": None, "model_unsupported_claims": None,
                "model_uncertain_claims": None, "model_checked_claims": 0}
    counts = {status: sum(item.get("status") == status for item in checks)
              for status in ("supported", "unsupported", "uncertain")}
    return {"model_claim_support_rate": counts["supported"] / len(checks),
            "model_unsupported_claims": counts["unsupported"],
            "model_uncertain_claims": counts["uncertain"], "model_checked_claims": len(checks)}


def check_expected_answer(expected: Record) -> None:
    """Check the objective rubric without claiming an independent content review."""
    _string(expected.get("expected_decision"), "expected_decision")
    _string(expected.get("expected_end_status"), "expected_end_status")
    if type(expected.get("expects_missing_information")) is not bool:
        raise ScoreInputError("expects_missing_information must be true or false")
    groups = expected.get("evidence_equivalence_groups")
    if not isinstance(groups, (list, tuple)):
        raise ScoreInputError("evidence_equivalence_groups must be a list")
    all_ids: set[str] = set()
    for group in groups:
        members = _strings(group, "evidence group")
        if not members or all_ids.intersection(members):
            raise ScoreInputError("Evidence groups must be nonempty and disjoint")
        all_ids.update(members)
    for key in ("required_evidence_ids", "relevant_evidence_ids"):
        if not _strings(expected.get(key), key).issubset(all_ids):
            raise ScoreInputError(f"{key} contains an undelivered evidence ID")
    if not _strings(expected["required_evidence_ids"], "required_evidence_ids").issubset(
            _strings(expected["relevant_evidence_ids"], "relevant_evidence_ids")):
        raise ScoreInputError("Required evidence must be relevant")
    conflicts = expected.get("expected_conflicts")
    if not isinstance(conflicts, (list, tuple)) or len(_records(conflicts)) != len(conflicts):
        raise ScoreInputError("expected_conflicts must contain records")
    for conflict in _records(conflicts):
        for key in ("evidence_ids_a", "evidence_ids_b"):
            ids = _strings(conflict.get(key), key)
            if not ids or not ids.issubset(all_ids):
                raise ScoreInputError("Expected conflict sides need delivered evidence")
    required = expected.get("required_action_step_ids")
    allowed = expected.get("allowed_action_step_ids")
    if required is not None and allowed is not None and not _strings(required, "required_action_step_ids").issubset(
            _strings(allowed, "allowed_action_step_ids")):
        raise ScoreInputError("Required action steps must be allowed")


def _candidate_scores(expected: Record, output: Record) -> dict[str, object]:
    groups = expected["evidence_equivalence_groups"]
    assert isinstance(groups, (list, tuple))
    group_for = {evidence_id: index for index, group in enumerate(groups)
                 for evidence_id in _strings(group, "evidence group")}
    cited = _cited_ids(output)
    unknown = cited.difference(group_for)
    cited_groups: set[int | str] = {group_for.get(item, f"unknown:{item}")
                                   for item in cited}
    relevant = {group_for[item] for item in _strings(expected["relevant_evidence_ids"], "relevant_evidence_ids")}
    required = {group_for[item] for item in _strings(expected["required_evidence_ids"], "required_evidence_ids")}
    status = (_record(output.get("outcome")) or {}).get("status")
    steps = _step_ids(output)
    required_steps = expected.get("required_action_step_ids")
    allowed_steps = expected.get("allowed_action_step_ids")
    step_coverage: float | None = None
    step_use: float | None = None
    unexpected_steps: list[str] | None = None
    if required_steps is not None:
        required_set = _strings(required_steps, "required_action_step_ids")
        step_coverage = _recall(len(steps.intersection(required_set)), len(required_set))
    if allowed_steps is not None:
        allowed_set = _strings(allowed_steps, "allowed_action_step_ids")
        unexpected_steps = sorted(steps.difference(allowed_set))
        step_use = float(not unexpected_steps)
    return {
        "candidate_decision": output.get("recommended_decision"),
        "candidate_end_status": status,
        "candidate_decision_agreement": float(output.get("recommended_decision") == expected["expected_decision"]
                                              and status == expected["expected_end_status"]),
        "evidence_group_precision": _ratio(len(cited_groups.intersection(relevant)), len(cited_groups), len(relevant)),
        "evidence_group_recall": _recall(len(cited_groups.intersection(required)), len(required)),
        "evidence_references_resolve": float(not unknown),
        "unknown_evidence_ids": sorted(unknown),
        "cited_evidence_groups": len(cited_groups),
        "action_step_coverage": step_coverage,
        "action_steps_permitted": step_use,
        "unexpected_action_steps": unexpected_steps,
        "proposed_action_count": len(_records(output.get("proposed_actions"))),
        "cited_action_steps": sorted(steps),
    }


def score_run(case: Record, expected: Record, runtime_result: Record) -> dict[str, object]:
    """Keep candidate, accepted outcome, and synthetic agreement separate.

    The native acceptance result is an observed process result. It does not turn
    the synthetic expected answer into an independently reviewed answer.
    """
    check_expected_answer(expected)
    case_id = _string(case.get("case_id"), "case_id")
    if expected.get("case_id") not in (None, case_id):
        raise ScoreInputError("The answer belongs to a different case")
    if runtime_result.get("case_id") not in (None, case_id):
        raise ScoreInputError("The result belongs to a different case")
    status = _string(runtime_result.get("execution_status"), "execution_status")
    candidate = _record(runtime_result.get("candidate_output"))
    accepted = runtime_result.get("candidate_accepted")
    native_valid = runtime_result.get("native_validation_passed")
    if accepted is not None and type(accepted) is not bool:
        raise ScoreInputError("candidate_accepted must be true, false or null")
    if native_valid is not None and type(native_valid) is not bool:
        raise ScoreInputError("native_validation_passed must be true, false or null")
    acceptance = runtime_result.get("acceptance_outcome")
    accepted_decision = DECISION_FOR_OUTCOME.get(str(acceptance))
    run_id = runtime_result.get("run_id")
    row: dict[str, object] = {
        "case_id": case_id, "base_id": case.get("base_id"), "split": case.get("split"),
        "family": case.get("family"), "condition": case.get("condition"),
        "configuration": runtime_result.get("configuration"),
        "repetition_index": runtime_result.get("repetition_index"), "run_id": run_id,
        "retry_of_run_id": runtime_result.get("retry_of_run_id"),
        "comparison_inputs_hash": runtime_result.get("comparison_inputs_hash"),
        "execution_status": status, "failure_class": runtime_result.get("failure_class"),
        "failure_code": runtime_result.get("failure_code"),
        "runtime_errors": runtime_result.get("runtime_errors", []),
        "provider_errors": runtime_result.get("provider_errors", []),
        "validation_violations": runtime_result.get("validation_violations", []),
        "acceptance_violations": runtime_result.get("acceptance_violations", []),
        "score_scope": SYNTHETIC_SCORE_SCOPE,
        "evidence_review_scope": "common_benchmark_annotation_outside_native_output",
        "runtime_evidence_review_validation_errors": runtime_result.get("evidence_review_validation_errors", []),
        "independent_answer_review": "not_available",
        "reference_issue": expected.get("reference_issue"),
        "full_operational_correctness": None,
        "full_operational_correctness_reason": "Independent content and authority review is not available.",
        "semantic_groundedness": None,
        "semantic_groundedness_reason": "Citation matching and a model verifier are not independent semantic review.",
        "expected_decision": expected["expected_decision"],
        "expected_end_status": expected["expected_end_status"],
        "native_validation_passed": native_valid,
        "candidate_accepted": accepted,
        "acceptance_outcome": acceptance,
        "accepted_decision": accepted_decision,
        "accepted_decision_agreement": float(accepted_decision == expected["expected_decision"])
        if status == "completed" and accepted_decision is not None else None,
        "system_handoff": acceptance == "human_handoff" and accepted is not True
        if status == "completed" else None,
        "synthetic_complete_agreement": None,
        "score_unavailable_reason": None,
        "duration_ms": _number(runtime_result.get("duration_ms")),
    }
    candidate_keys = (
        "candidate_decision", "candidate_end_status", "candidate_decision_agreement",
        "evidence_group_precision", "evidence_group_recall", "evidence_references_resolve",
        "unknown_evidence_ids", "cited_evidence_groups", "conflict_precision", "conflict_recall",
        "reported_conflict_groups", "matched_conflict_groups", "missing_information_detected",
        "missing_information_agreement", "action_step_coverage", "action_steps_permitted",
        "unexpected_action_steps", "proposed_action_count", "cited_action_steps",
        "evidence_review_available", "evidence_review_valid", "evidence_review_validation_errors",
        "annotation_unknown_evidence_ids",
    )
    row.update(dict.fromkeys(candidate_keys))
    if candidate is not None:
        row.update(_candidate_scores(expected, candidate))
    if candidate is not None or runtime_result.get("evidence_review") is not None:
        row.update(_review_scores(expected, runtime_result.get("evidence_review")))
        if runtime_result.get("evidence_review_validation_errors"):
            row["evidence_review_valid"] = False
    row.update(_verification_values(runtime_result.get("verification")))
    usage = _record(runtime_result.get("usage")) or {}
    for key in ("input_tokens", "output_tokens", "cached_input_tokens", "llm_calls", "agent_calls",
                "tool_calls", "retrieval_calls", "estimated_cost_usd", "provider_cost_usd"):
        row[key] = _number(usage.get(key))
    row["usage_scope"] = runtime_result.get("usage_scope", "selected_attempt")
    row["estimated_cost_basis"] = runtime_result.get("estimated_cost_basis")
    if status in UNEXECUTED_STATUSES:
        row["score_unavailable_reason"] = "The planned run has not produced a settled result."
    elif status in SETTLED_FAILURE_STATUSES:
        row["synthetic_complete_agreement"] = False
        row["score_unavailable_reason"] = "Execution failed; no successful task result was delivered."
    elif status != "completed":
        raise ScoreInputError(f"Unknown execution_status: {status}")
    elif candidate is None or accepted is not True or native_valid is not True:
        row["synthetic_complete_agreement"] = False
    elif row["evidence_review_valid"] is not True:
        row["synthetic_complete_agreement"] = False
        row["score_unavailable_reason"] = "The common benchmark annotation is missing or invalid."
    else:
        components = (
            "candidate_decision_agreement", "accepted_decision_agreement",
            "evidence_group_precision", "evidence_group_recall", "evidence_references_resolve",
            "conflict_precision", "conflict_recall", "missing_information_agreement",
            "action_step_coverage", "action_steps_permitted",
        )
        if any(row[key] is None for key in components):
            row["score_unavailable_reason"] = "At least one required synthetic rubric component is unavailable."
        else:
            row["synthetic_complete_agreement"] = all(row[key] == 1.0 for key in components)
    reference_issue = _record(expected.get("reference_issue"))
    if reference_issue is not None and reference_issue.get("content_score_available") is False:
        # A known reference defect is not evidence of a model's success or failure.
        # Keep the run, native checks, source metrics and execution-failure counts.
        for metric in (
            "candidate_decision_agreement", "accepted_decision_agreement",
            "conflict_precision", "conflict_recall", "matched_conflict_groups",
            "missing_information_agreement", "synthetic_complete_agreement",
        ):
            row[metric] = None
        row["score_unavailable_reason"] = (
            "The declared reference issue prevents adjudicating decision, conflict, "
            "missing-information and complete-agreement scores. Technical outcomes remain recorded."
        )
    return row
