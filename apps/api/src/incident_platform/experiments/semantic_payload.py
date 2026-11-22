"""Exact model-owned semantics; deterministic metadata binding is not acceptance."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictStr, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.experiments.raw_conflict_projection import project_raw_conflicts
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_model import (
    CommonSopCitation,
    CommonStructuredOutput,
    RawUnresolvedFinding,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.model import RecommendedDecision, TerminalOutcome

PAYLOAD_ADAPTER_VERSION = "semantic-payload-output3-r1"
Ids = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class PayloadSopCitation(FullRecord):
    evaluation_id: StableId
    step_id: StableId


class PayloadDtCitation(FullRecord):
    context_id: StableId
    entity_ids: Ids
    relation_ids: Ids


class PayloadClaim(FullRecord):
    claim_id: StableId
    statement: NonBlankText
    evidence_ids: Ids
    sop_refs: tuple[PayloadSopCitation, ...]
    digital_twin_refs: tuple[PayloadDtCitation, ...]


class PayloadAssessment(FullRecord):
    summary: NonBlankText
    claims: Annotated[tuple[PayloadClaim, ...], Field(min_length=1)]


class PayloadAction(FullRecord):
    action_id: StableId
    claim_id: StableId
    description: NonBlankText
    evidence_ids: Ids
    sop_refs: Annotated[tuple[PayloadSopCitation, ...], Field(min_length=1)]
    digital_twin_refs: tuple[PayloadDtCitation, ...]


class PayloadConflict(FullRecord):
    conflict_id: StableId
    propositions: Annotated[tuple[NonBlankText, ...], Field(min_length=2), AfterValidator(reject_duplicates)]
    evidence_ids: Ids


class PayloadMissingInformation(FullRecord):
    missing_information_id: StableId
    question: NonBlankText
    required_by: NonBlankText
    evidence_ids: Ids


class PayloadRawFinding(FullRecord):
    evaluation_id: StableId
    step_id: StableId
    requirement_id: StableId


class SemanticPayload(FullRecord):
    schema_id: Literal["incident_semantic_payload"]
    schema_version: Literal["1.0.0"]
    assessment: PayloadAssessment
    recommended_decision: RecommendedDecision
    proposed_actions: tuple[PayloadAction, ...]
    unresolved_conflicts: tuple[PayloadConflict, ...]
    mandatory_missing_information: tuple[PayloadMissingInformation, ...]
    raw_source_findings: tuple[PayloadRawFinding, ...]
    terminal: TerminalOutcome


class PayloadScope(FullRecord):
    """Detached pre-call expansion catalogue, never an independent authority grant."""

    schema_id: Literal["semantic_payload_scope"]
    schema_version: Literal["1.0.0"]
    context: CommonOutputContext
    sop_steps: tuple[CommonSopCitation, ...]
    raw_findings: tuple[RawUnresolvedFinding, ...]


def parse_semantic_payload(value: object) -> SemanticPayload:
    if isinstance(value, str | bytes):
        value = strict_json_loads(value)
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected semantic payload object")
    check_envelope(document, "incident_semantic_payload", frozenset({"1.0.0"}))
    return SemanticPayload.model_validate(document)


def bind_semantic_payload(value: object, scope: PayloadScope) -> CommonStructuredOutput:
    """Expand only selected native IDs. Invalid payloads are not repaired or defaulted."""
    payload = parse_semantic_payload(value)
    selected = PayloadScope.model_validate(source_snapshot(scope))
    ctx = selected.context
    evidence = {r.evidence_id: r for r in ctx.evidence_sources}
    if len(evidence) != len(ctx.evidence_sources):
        raise ValueError("ambiguous evidence ID in pre-call scope")
    steps = {(r.evaluation.evaluation_id, r.step_ref.step_id): r for r in selected.sop_steps}
    findings = {(r.evaluation.evaluation_id, r.step_id, r.finding.requirement_id): r
                for r in selected.raw_findings}
    contexts = {r.context_id: r for r in ctx.dt_contexts}
    if len(steps) != len(selected.sop_steps) or len(findings) != len(selected.raw_findings):
        raise ValueError("ambiguous source selector in pre-call scope")
    scoped: tuple[CommonSopCitation | RawUnresolvedFinding, ...] = (*selected.sop_steps, *selected.raw_findings)
    if any(r.evaluation not in ctx.sop_evaluations for r in scoped):
        raise ValueError("expansion catalogue contains an unavailable evaluation")
    document = payload.model_dump(mode="json")
    if ctx.basis.kind == "raw_evidence" and document["unresolved_conflicts"]:
        # B1 has no IncidentState conflict namespace. Do not promote model
        # conflict IDs or propositions into one. Require an exact independently
        # selected SOURCE_CONFLICT and retain that raw finding as the sole
        # accepted conflict signal; the original payload remains in the
        # adaptation journal. Unknown/ambiguous conflicts still fail closed.
        document["unresolved_conflicts"] = project_raw_conflicts(
            model_conflicts=document["unresolved_conflicts"],
            model_raw_findings=document["raw_source_findings"],
            selected_raw_findings=[item.model_dump(mode="json") for item in selected.raw_findings],
            run_id=ctx.run_id,
        )
    document.update(schema_id="structured_output", schema_version="3.0.0",
                    run_id=ctx.run_id, incident_id=ctx.incident_id,
                    basis=ctx.basis.model_dump(mode="json"))
    components = (*document["assessment"]["claims"], *document["proposed_actions"])
    try:
        for component in (*components, *document["unresolved_conflicts"],
                          *document["mandatory_missing_information"]):
            component["evidence_refs"] = [evidence[key].model_dump(mode="json")
                                           for key in component.pop("evidence_ids")]
        for component in components:
            component["sop_refs"] = [steps[(r["evaluation_id"], r["step_id"])].model_dump(mode="json")
                                     for r in component["sop_refs"]]
            component["digital_twin_refs"] = [
                {"context": contexts[r["context_id"]].model_dump(mode="json"),
                 "entity_ids": r["entity_ids"], "relation_ids": r["relation_ids"]}
                for r in component["digital_twin_refs"]
            ]
        document["raw_source_findings"] = [findings[(r["evaluation_id"], r["step_id"], r["requirement_id"])].model_dump(mode="json")
                                           for r in document["raw_source_findings"]]
    except KeyError as exc:
        raise ValueError("semantic payload selects an unavailable source identity") from exc
    return CommonStructuredOutput.model_validate(document)


class PayloadAdaptation(FullRecord):
    schema_id: Literal["semantic_payload_adaptation"]
    schema_version: Literal["1.0.0"]
    adapter_version: Literal["semantic-payload-output3-r1"]
    scope: PayloadScope
    raw_payload: StrictStr | None
    output: CommonStructuredOutput | None
    error: Literal["invalid-semantic-payload", "stale-precall-basis"] | None

    @model_validator(mode="after")
    def _mapping(self) -> Self:
        if (self.output is None) != (self.error is not None):
            raise ValueError("adaptation must retain either formed output or explicit failure")
        if self.output is not None:
            if self.raw_payload is None:
                raise ValueError("formed output requires original model payload")
            formed = bind_semantic_payload(self.raw_payload, self.scope)
            if formed.model_dump_json() != self.output.model_dump_json():
                raise ValueError("retained output differs from exact original payload mapping")
        return self
