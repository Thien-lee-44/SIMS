"""Show supported findings and open questions from completed handoffs."""

from collections.abc import Iterable, Mapping

from incident_platform.contracts.baselines import B2, B4
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.contracts.procedure_check_codes import KNOWN_VALUE
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_ON
from incident_platform.experiments.runs.check_attempt_output import ObservedAcceptanceObservation
from incident_platform.experiments.storage.archive import ObservedNativeAttempt
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.sop.evaluation_sources import (
    SOURCE_FACT_UNKNOWN,
    EvidenceFieldRef,
    EvidenceSourceRef,
)
from incident_platform.sop.location_evaluation_io import case_evaluation_reference
from incident_platform.sop.location_models import (
    CaseFactFinding,
    RawCaseSopEvaluation,
    StateCaseSopEvaluation,
)

_MODEL_REASON = "The verified model output calls for a human decision."
_FALLBACK_REASON = "Not all material claims were independently verified; a human decision is required."


# These are fixed review labels for the sample procedures, not artifact
# prose. Multiple location requirements collapse into one location category.
_LOCATION_REQUIREMENTS = frozenset({
    "req-location-ahu-3-airflow-sensor", "req-location-ahu-3-controller",
    "req-location-bldg-a.fl-2.corridor-east", "req-location-bldg-a.fl-2.rm-201",
    "req-location-bldg-a.fl-2.rm-202", "req-location-bldg-a.fl-3.ahu-3",
    "req-location-bldg-a.fl-3.rm-301", "req-location-bldg-a.fl-5.ahu-5",
    "req-location-bldg-a.fl-5.rm-501", "req-location-bldg-a.fl-5.rm-502",
    "req-location-cam-2f-03", "req-location-sensor_with_two_locations", "req-location-hd-201",
    "req-location-power-panel-3", "req-location-sd-201", "req-location-ts-301",
    "req-location-ups-3",
})
_REVIEW_PRIORITY = (
    ("req-authority", "Responsible operator authority"),
    ("location", "Incident-related location"),
    ("req-hazard_reported", "Hazard report"),
    ("req-smoke_reported", "Smoke report"),
    ("req-occupancy_unknown", "Occupancy"),
    ("req-route_info_requested", "Route information"),
    ("req-responder_review_needed", "Responder review"),
    ("req_emergency_notice_still_needed", "Notification status"),
    ("req-impact_unknown", "Equipment or utility impact"),
    ("req-fault_reported", "Equipment fault report"),
)
_REVIEW_LABELS = dict(_REVIEW_PRIORITY)
_STATUS_PRIORITY = {SOURCE_FACT_UNKNOWN: 1, "missing": 2, "conflicted": 3}
_REPORTED_FACTS = {
    "req-smoke_reported": "Current scoped evidence contains a smoke report.",
    "req-hazard_reported": "Current scoped evidence contains a hazard report.",
    "req-fault_reported": "Current scoped evidence contains an equipment fault report.",
}
_B4_OPEN_CHECKS = {
    "req-authority": "Who is authorized to make the next decision?",
    "location": "Which reported location has been independently verified?",
    "req-hazard_reported": "What hazard, if any, has been independently confirmed?",
    "req-smoke_reported": "What has been independently verified about the smoke reports?",
    "req-occupancy_unknown": "Is occupancy at the reported location known?",
    "req-route_info_requested": "Has the responsible operator recorded the route status?",
    "req-responder_review_needed": "Has the designated responder reviewed the reports?",
    "req_emergency_notice_still_needed": "Who, if anyone, has already been notified?",
    "req-impact_unknown": "Which service, load, or operational function is affected?",
    "req-fault_reported": "What equipment fault, if any, has been independently confirmed?",
}
# Review order, not a severity or authority decision: verify conflicting
# incident evidence before ancillary handoff bookkeeping.
_B4_REVIEW_TIERS = (
    ("location", "req-hazard_reported", "req-occupancy_unknown",
     "req-impact_unknown", "req-fault_reported", "req-smoke_reported"),
    ("req-route_info_requested", "req-responder_review_needed", "req_emergency_notice_still_needed"),
)
_B4_DECISION_FOCUS = {
    "location": "Determine which reported location can be used for review.",
    "req-hazard_reported": "Determine what hazard information can be relied on.",
    "req-occupancy_unknown": "Determine whether occupancy is known.",
    "req-impact_unknown": "Determine what equipment or service is affected.",
    "req-fault_reported": "Determine what fault is supported by the reports.",
    "req-smoke_reported": "Determine what the smoke reports establish.",
    "req-route_info_requested": "Determine whether route status is documented.",
    "req-responder_review_needed": "Determine whether responder review is recorded.",
    "req_emergency_notice_still_needed": "Determine whether prior notification is recorded.",
}


def _rank_b4_operator_handoff(statuses: Mapping[str, str]) -> dict[str, object]:
    """Show one action to check using the saved evidence."""
    ranked = [
        key for tier in _B4_REVIEW_TIERS
        for key in sorted(tier, key=lambda key: statuses.get(key) != "conflicted")
        if key in statuses
    ]
    next_check: list[dict[str, object]] = []
    decision: dict[str, object] = {
        "authority_granted": False,
        "authority_status": statuses.get("req-authority", "not_established_by_this_review"),
        "decision_focus": None,
        "additional_open_check_count": max(0, len(ranked) - 1),
    }
    if "req-authority" in statuses:
        decision["authority_check"] = _B4_OPEN_CHECKS["req-authority"]
    if ranked:
        key = ranked[0]
        label = _REVIEW_LABELS[key]
        decision["decision_focus"] = _B4_DECISION_FOCUS[key]
        next_check.append({
            "source": "current_verified_sop_requirements",
            "label": label,
            "status": statuses[key],
            "question": (
                f"Which conflicting reports about {label.lower()} can another source check?"
                if statuses[key] == "conflicted" else _B4_OPEN_CHECKS[key]
            ),
        })
    return {"operator_decision": decision, "operator_follow_up": next_check}
_IMPACT_CHECK_QUESTIONS = {
    "req-impact_unknown": "Which service, load, or operational function is affected?",
    "req-dependency_review_requested": "Has dependency review been requested?",
    "req-restoration_requested": "Has restoration been requested?",
}


def render_human_handoff(attempt: ObservedNativeAttempt) -> dict[str, object] | None:
    """Summarize only a settled original attempt; perform no new source or model calls."""
    if attempt.record.final_outcome != HUMAN_HANDOFF:
        return None
    observation = attempt.acceptance
    if observation is None or observation.result.outcome != HUMAN_HANDOFF:
        return None

    result = observation.result
    output = result.output
    verification = result.verification
    findings = _supported_findings(attempt, observation)
    return {
        "kind": "human_handoff_summary",
        "source": "accepted_model_output" if output is not None else "application_fallback",
        "reason": _MODEL_REASON if output is not None else _FALLBACK_REASON,
        "findings": findings,
        "no_verified_findings": not findings,
        **(_scoped_state_review(attempt, observation, observation.candidate)
           if output is None and verification is not None
           and not result.violations and not verification.violations else {}),
    }


def _matches_saved_state(
    attempt: ObservedNativeAttempt, observation: ObservedAcceptanceObservation,
    candidate: ObservedStructuredOutput,
) -> bool:
    context, record = observation.context, attempt.record
    return (
        context.basis.kind == "state"
        and (context.run_id, context.incident_id, context.basis)
        == (record.run_id, record.incident_id, record.final_basis)
        and candidate.basis == context.basis
    )


def _supported_findings(
    attempt: ObservedNativeAttempt, observation: ObservedAcceptanceObservation,
) -> list[dict[str, object]]:
    result = observation.result
    verification = result.verification
    findings: list[dict[str, object]] = []
    seen_findings: set[tuple[str, str, tuple[object, ...]]] = set()
    if verification is None or result.violations or verification.violations:
        return findings
    candidate = result.output if result.output is not None else observation.candidate
    delivered = set(observation.context.evidence_sources)
    claims = {claim.claim_id: claim for claim in candidate.assessment.claims}
    for claim_check in verification.claim_checks:
        claim = claims.get(claim_check.claim_id)
        if claim is None or claim_check.status != CLAIM_SUPPORTED:
            continue
        key: tuple[str, str, tuple[object, ...]]
        if (attempt.record.configuration == B4 and getattr(attempt.record, "dt_condition", None) == DIGITAL_TWIN_ON
                and claim_check.digital_twin_refs):
            if (
                not set(claim_check.digital_twin_refs).issubset(claim.digital_twin_refs)
                or not {ref.context for ref in claim_check.digital_twin_refs}.issubset(observation.context.dt_contexts)
                or not _matches_saved_state(attempt, observation, candidate)
                or (claim_check.evidence_refs
                    and not set(claim_check.evidence_refs).issubset(delivered.intersection(claim.evidence_refs)))
                or (claim_check.sop_refs and (
                    not set(claim_check.sop_refs).issubset(claim.sop_refs)
                    or not {ref.evaluation for ref in claim_check.sop_refs}.issubset(observation.context.sop_evaluations)
                ))
            ):
                continue
            # Keep every reference group the verifier used for this finding.
            groups = {
                family: refs for family, refs in (
                    ("evidence_refs", claim_check.evidence_refs),
                    ("sop_refs", claim_check.sop_refs),
                    ("digital_twin_refs", claim_check.digital_twin_refs),
                ) if refs
            }
            source = {family: [ref.model_dump(mode="json") for ref in refs]
                      for family, refs in groups.items()}
            key = (claim.statement, "dt_scoped", tuple(groups.items()))
        elif claim_check.evidence_refs:
            if not set(claim_check.evidence_refs).issubset(delivered.intersection(claim.evidence_refs)):
                continue
            family = "evidence_refs"
            evidence_refs = claim_check.evidence_refs
            source = {family: [ref.model_dump(mode="json") for ref in evidence_refs]}
            key = (claim.statement, family, evidence_refs)
        elif (
            claim_check.sop_refs
            and set(claim_check.sop_refs).issubset(claim.sop_refs)
            and {ref.evaluation for ref in claim_check.sop_refs}.issubset(observation.context.sop_evaluations)
        ):
            family = "sop_refs"
            sop_refs = claim_check.sop_refs
            source = {family: [ref.model_dump(mode="json") for ref in sop_refs]}
            key = (claim.statement, family, sop_refs)
        else:
            continue
        if key in seen_findings:
            continue
        seen_findings.add(key)
        findings.append({"statement": claim.statement, **source})
        if result.output is not None and len(findings) == 3:
            break  # Keep the existing accepted-model summary format.
    return findings


def _scoped_state_review(
    attempt: ObservedNativeAttempt, observation: ObservedAcceptanceObservation, candidate: ObservedStructuredOutput,
) -> dict[str, object]:
    """Use only exact State data already independently compared by validation."""
    record = attempt.record
    context = observation.context
    if (getattr(record, "execution_status", None) != RUN_COMPLETED
        or not _matches_saved_state(attempt, observation, candidate)):
        return {}
    delivered = {(ref.run_id, ref.evidence_id): ref for ref in context.evidence_sources}
    conflicts = [
        {
            "status": "unresolved",
            "reported_propositions": list(item.propositions),
            # The incident state lists the evidence for the conflict as a group. Do not
            # pair individual propositions with citations by position.
            "group_evidence_refs": [
                delivered[key].model_dump(mode="json") for ref in item.evidence_refs
                if (key := (ref.run_id, ref.evidence_id)) in delivered
            ],
        }
        for item in candidate.unresolved_conflicts
    ]
    review: dict[str, object] = {}
    if conflicts:
        review["unresolved_conflicts"] = conflicts
    # B2 does not run the state roles. The text of these questions and their
    # purpose was checked against current State, not inferred from candidate prose.
    if record.configuration == B2 and candidate.mandatory_missing_information:
        review["operator_follow_up"] = [
            {"question": item.question, "required_by": item.required_by,
             "source": "current_verified_state"}
            for item in candidate.mandatory_missing_information
        ]
    return review


def _find_report_facts(
    facts: Iterable[CaseFactFinding], sources: tuple[EvidenceSourceRef, ...],
) -> list[dict[str, object]]:
    """Conservative positive report facts, not physical incident confirmation."""
    scope = {(ref.run_id, ref.evidence_id) for ref in sources}
    reports: dict[str, set[tuple[str, str]]] = {}
    disputed: set[str] = set()
    for fact in facts:
        key = fact.requirement_id
        if key not in _REPORTED_FACTS:
            continue
        if fact.status == "conflicted" or (fact.status == "known" and fact.value is not True):
            disputed.add(key)
            continue
        if fact.status != "known" or fact.reason_code != KNOWN_VALUE or fact.conflict_refs:
            continue
        if not fact.source_refs or not all(
            isinstance(ref, EvidenceFieldRef) and (ref.run_id, ref.evidence_id) in scope
            for ref in fact.source_refs
        ):
            continue
        reports.setdefault(key, set()).update(
            (ref.run_id, ref.evidence_id) for ref in fact.source_refs
            if isinstance(ref, EvidenceFieldRef)
        )
    return [
        {
            "source": "current_verified_sop",
            "statement": statement,
            "source_record_count": len(reports[key]),
            "physical_occurrence_confirmed": False,
        }
        for key, statement in _REPORTED_FACTS.items() if key in reports and key not in disputed
    ]


def render_handoff_for_review(attempt: ObservedNativeAttempt) -> dict[str, object] | None:
    """Build a handoff summary from checked source observations."""
    accepted = attempt.acceptance
    record = attempt.record
    if (record.execution_status != RUN_COMPLETED or record.final_outcome != HUMAN_HANDOFF
            or accepted is None or accepted.result.outcome != HUMAN_HANDOFF
            or accepted.result.output is not None):
        return None
    context = accepted.context
    if ((context.run_id, context.incident_id, context.basis)
            != (record.run_id, record.incident_id, record.final_basis)):
        return None
    expected_evaluations = set(context.sop_evaluations)
    expected_receipts = set(context.source_receipt_ids)
    if not expected_evaluations or not expected_receipts:
        return None
    seen_receipts: set[str] = set()
    evaluations: list[RawCaseSopEvaluation | StateCaseSopEvaluation] = []
    for receipt in attempt.source_receipts:
        if receipt.receipt_id not in expected_receipts:
            continue  # An earlier State basis is not current acceptance material.
        if (receipt.receipt_id in seen_receipts or receipt.basis != context.basis
                or (receipt.context.run_id, receipt.context.incident_id) != (
                    context.run_id, context.incident_id)
                or receipt.case_id != record.scenario_instance_id
                or receipt.dt_mode != record.dt_condition):
            return None
        seen_receipts.add(receipt.receipt_id)
        artifact = receipt.observation.artifact
        if isinstance(artifact, RawCaseSopEvaluation | StateCaseSopEvaluation):
            reference = case_evaluation_reference(artifact)
            if reference not in expected_evaluations:
                return None
            expected_evaluations.remove(reference)
            evaluations.append(artifact)
    if expected_evaluations or seen_receipts != expected_receipts:
        return None
    b4_fallback = getattr(record, "configuration", None) == B4
    independent_findings = _find_report_facts(
        (item for evaluation in evaluations for step in evaluation.steps for item in step.requirements),
        context.evidence_sources,
    ) if b4_fallback else []
    mandatory_unresolved = conflicted = 0
    review_status: dict[str, str] = {}
    impact_checks: dict[str, str] = {}
    conflict_observations: list[dict[str, object]] = []
    seen_conflict_observations: set[tuple[object, ...]] = set()
    for evaluation in evaluations:
        for step in evaluation.steps:
            for item in step.requirements:
                mandatory = item.requirement_id in step.mandatory_unknown and item.status != "known"
                mandatory_unresolved += mandatory
                conflicted += item.status == "conflicted"
                if not mandatory and item.status != "conflicted":
                    continue
                requirement = item.requirement_id
                if (requirement in _IMPACT_CHECK_QUESTIONS
                        and _STATUS_PRIORITY[item.status] > _STATUS_PRIORITY.get(impact_checks.get(requirement, ""), 0)):
                    impact_checks[requirement] = item.status
                key = "location" if item.requirement_id in _LOCATION_REQUIREMENTS else item.requirement_id
                if key not in _REVIEW_LABELS:
                    continue
                if _STATUS_PRIORITY[item.status] > _STATUS_PRIORITY.get(review_status.get(key, ""), 0):
                    review_status[key] = item.status
                if item.status == "conflicted":
                    identity = (key, item.source_refs, item.conflict_refs)
                    if identity not in seen_conflict_observations:
                        seen_conflict_observations.add(identity)
                        conflict_observations.append({
                            "label": _REVIEW_LABELS[key],
                            "status": "conflicted",
                            "reported_source_refs": [ref.model_dump(mode="json") for ref in item.source_refs],
                        })
    impact_follow_up = [
        {"source": "current_verified_sop_requirements", "requirement_id": requirement,
         "status": impact_checks[requirement], "question": question}
        for requirement, question in _IMPACT_CHECK_QUESTIONS.items()
        if requirement in impact_checks
    ]
    return {
        "kind": "checked_handoff_sources",
        "reason": "No model output was accepted. These counts describe only the current verified source records.",
        "evidence_record_count": len(context.evidence_sources),
        "sop_evaluation_count": len(evaluations),
        "mandatory_unresolved_occurrences": mandatory_unresolved,
        "conflicted_occurrences": conflicted,
        "unresolved_items": [
            {"label": label, "status": review_status[key]}
            for key, label in _REVIEW_PRIORITY if key in review_status
        ],
        "conflict_observations": conflict_observations,
        **({
            "independent_source_findings": independent_findings,
            "independent_source_note": (
                "These are attributed report facts from current scoped sources, not model-verified findings "
                "or confirmation of the incident, location, or cause."
            ),
        } if b4_fallback else {}),
        **(_rank_b4_operator_handoff(review_status) if b4_fallback else {
            "operator_follow_up": [
                {
                    "source": "current_verified_sop_requirements",
                    "status": review_status[key],
                    "question": (
                        f"Which reports about {label.lower()} can the operator check?"
                        if review_status[key] == "conflicted"
                        else f"What can the responsible operator verify about {label.lower()}?"
                    ),
                }
                for key, label in _REVIEW_PRIORITY if key in review_status and key not in impact_checks
            ] + impact_follow_up,
        }),
        "unresolved_status_note": "Missing or unknown does not mean denied or absent in the incident.",
    }
