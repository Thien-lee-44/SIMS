"""Build model requests from the case sources and accepted state."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import JsonValue, ValidationError

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.agents.role_settings import SavedRoleDefinition
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.raw_evidence import RAW_EVIDENCE_PROMPT_FIELD
from incident_platform.contracts.run_names import (
    SELECTED_B4_PREFIX,
    SPLIT_CLAIMS,
    SPLIT_CLAIMS_SUFFIX,
)
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_OFF
from incident_platform.experiments.inputs.settings import (
    B1_B2_EVIDENCE_SUITE_PREFIX,
    B1_RAW_SOP_REFERENCE_GUIDANCE,
    B1_RAW_SOP_REFERENCE_SUITE_PREFIX,
    B1_WIRE_GUIDANCE,
    B1_WIRE_GUIDANCE_VERSION,
    B1_WIRE_SUITE_SUFFIX,
    B2_STATE_EVIDENCE_SUITE_PREFIX,
    IMPACT_QUESTION_GUIDANCE,
    IMPACT_QUESTION_GUIDANCE_VERSION,
    NESTED_CITATION_INPUT,
    NESTED_CITATION_SUITE_SUFFIX,
    OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT,
    ObservedNativeConfig,
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    has_impact_question_guidance,
    role_source_usage_guidance,
)
from incident_platform.experiments.inputs.transport_settings import (
    RESPONSES_REQUIRED_SOP_POLICY,
    ObservedResponsesTransport,
)
from incident_platform.experiments.runs import b4_wait_for_context as b4_deferred_sop
from incident_platform.experiments.runs.b4_claim_parts import b4_claim_instructions
from incident_platform.experiments.runs.check_reported_locations import (
    REPORTED_LOCATION_COVERAGE_FIELD,
    build_reported_location_coverage,
    reported_location_coverage_enabled,
)
from incident_platform.experiments.runs.check_role_state_reply import b4_role_basis_echo
from incident_platform.experiments.runs.model_calls import CaseModelCalls
from incident_platform.experiments.runs.plan_summary import b4_report_facts
from incident_platform.experiments.sources.source_reads import CaseSourceReader
from incident_platform.inference.model import InferenceRequest, Message, SourceToolKind
from incident_platform.output.operator_response import operator_response_instructions
from incident_platform.output.output_with_source_findings import (
    ObservedStructuredOutput,
    ObservedUnresolvedFinding,
)
from incident_platform.output.planning_evidence import (
    PLANNING_EVIDENCE_HANDLES_FIELD,
    build_planning_evidence_labels,
    planning_evidence_handles_enabled,
)
from incident_platform.output.raw_finding_labels import (
    RAW_FINDING_HANDLES_MARKER,
    RAW_FINDING_HANDLES_MATERIAL,
    raw_finding_handle,
)
from incident_platform.output.reference_output import (
    RAW_EVIDENCE_SCOPE_BASIS,
    RawEvidenceScopeBasis,
)
from incident_platform.output.sop_reply_labels import (
    B3_SOP_HANDLES_SUFFIX,
    FINDING_HANDLES_MARKER,
    FINDING_HANDLES_MATERIAL,
    SOP_HANDLES_MATERIAL,
    sop_step_handle,
    source_finding_handle,
)
from incident_platform.persistence.roles.source_role_records import (
    PLANNING_CITATION_ARRAYS_PROMPT,
    PLANNING_COPY_FINDINGS_PROMPT,
    PLANNING_FINISH_PROMPT,
    PLANNING_LOCATION_CITATION_PROMPT,
    PLANNING_STRICT_REPLY_PROMPT,
    ROLE_STATE_REPLY_PROMPT,
    SOP_RESOURCE_ID_PROMPT,
    ObservedRoleResponse,
)
from incident_platform.sop.location_evaluation_io import case_evaluation_reference
from incident_platform.sop.location_models import (
    RawCaseEvaluationRef,
    RawCaseSopEvaluation,
    StateCaseEvaluationRef,
    StateCaseSopEvaluation,
)
from incident_platform.state.binding import StateBinding
from incident_platform.state.loader import dump_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.source_contracts import CaseSourceToolObservation
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    RAW_EVIDENCE_TRACE_BASIS,
    AgentActor,
    AvailableInput,
    InputRef,
    RawEvidenceBasis,
    RoleRef,
    StateBasis,
)
from incident_platform.tracing.source_counts import (
    count_reasoning_sources,
    log_source_context,
    source_context_enabled,
    source_presence,
)

MODEL_SOURCE_INPUT_KIND = "model_source_inputs"


def _b4_claim_instructions(
    config: ObservedNativeConfig, role: SavedRoleDefinition,
) -> dict[str, JsonValue] | None:
    suite = getattr(config, "suite_id", "")
    if (config.configuration != B4 or role.role_id != ROLE_PLANNING
            or not suite.startswith(SELECTED_B4_PREFIX)
            or not suite.endswith(SPLIT_CLAIMS_SUFFIX)):
        return None
    return {
        "kind": SPLIT_CLAIMS,
        "guidance": (
            "Use one factual proposition per assessment.claims item, with the exact delivered citation "
            "that supports that proposition. Split a mixed claim if its propositions rely on different "
            "evidence or have different certainty. Distinguish reported facts, verified facts, and "
            "unverified conditions; a reported observation or topology alone is not operational proof. "
            "Keep independently meaningful delivered facts, including a verified Digital Twin link that is relevant "
            "to the incident, as separate claims with exact citations. Do not duplicate a fact just to add a citation "
            "or infer a new relationship. If documenting what a source marks unknown, cite that specific "
            "finding and do not assert the underlying fact or its negation. "
            "Put unfinished SOP checks, missing measurements, and operator questions in outcome.reason "
            "or outcome.operator_decision_requested as appropriate, not a bundled factual assertion. "
            "Copy every source_findings item as given, including items that still need checking. "
            "Keep assessment.summary neutral and short: restate only the same backed propositions from "
            "assessment.claims, keeping their certainty and scope. Do not include unresolved checklist "
            "items, operator requests, or new assertions in the summary, and do not imply resolution or authorization. "
            "Do not add unsupported claims, infer permission, or change which decision the evidence supports."
        ),
    }


def _atomic_b1_b3_claim_shape(
    config: ObservedNativeConfig, role: SavedRoleDefinition | None,
) -> dict[str, JsonValue] | None:
    suite = getattr(config, "suite_id", "").removesuffix(B3_SOP_HANDLES_SUFFIX)
    if not suite.endswith((SPLIT_CLAIMS_SUFFIX, SPLIT_CLAIMS_SUFFIX + NESTED_CITATION_SUITE_SUFFIX)):
        return None
    if not ((role is None and config.configuration in (B1, B2))
            or (role is not None and role.role_id == ROLE_PLANNING and config.configuration == B3)):
        return None
    return {
        "kind": SPLIT_CLAIMS,
        "guidance": (
            "Put one factual proposition in each assessment.claims item and cite the exact delivered "
            "evidence for that proposition. Separate propositions with different support or certainty. "
            "Distinguish reported observations, verified observations, and unresolved conditions. "
            "Keep meaningful supported facts, including any relevant delivered and verified Digital Twin link, "
            "as separately cited claims; a mapping does not establish an operational condition. "
            "If a delivered source marks a condition unknown, keep that uncertainty. An unknown "
            "neither establishes the condition nor its negation. Keep required source_findings and any "
            "required State items exact. Put unfinished checks, missing measurements and operator questions "
            "in outcome.reason or outcome.operator_decision_requested as appropriate, not in factual "
            "claims. Keep assessment.summary short and neutral: restate only the same supported "
            "propositions as assessment.claims with the same certainty and scope. Do not add checklist "
            "items, requests, new facts, or implications of resolution or authorization to the summary. "
            "Keep every supported fact that matters. Avoid duplicate claims and keep the evidence rules."
        ),
    }


def _schema_object(schema: dict[str, JsonValue], *keys: str) -> dict[str, JsonValue]:
    for key in keys:
        entry = schema[key]
        if not isinstance(entry, dict):
            raise TypeError(f"The output schema field {key} must be an object.")
        schema = entry
    return schema


def _planning_output_schema(*, raw_sop_references: bool = False, evidence_handles: bool = False) -> dict[str, JsonValue]:
    schema: dict[str, JsonValue] = ObservedStructuredOutput.model_json_schema()
    if raw_sop_references:
        # The final output parser already requires a raw reference for either
        # use in B1. This changes only the advertised shape for the new prompt.
        raw = "#/$defs/RawCaseEvaluationRef"
        for name in ("ObservedUnresolvedFinding", "ObservedSopCitation"):
            fields = _schema_object(schema, "$defs", name, "properties")
            choices = _schema_object(fields, "evaluation")["oneOf"]
            if not isinstance(choices, list) or {"$ref": raw} not in choices:
                raise ValueError("raw SOP reference schema no longer matches the output contract")
            fields["evaluation"] = {"$ref": raw}
    if evidence_handles:
        for name in ("ObservedClaim", "ObservedAction", "FullMissingInformation"):
            refs = _schema_object(schema, "$defs", name, "properties", "evidence_refs")
            refs["items"] = {"anyOf": [refs["items"], {"type": "string", "pattern": "^e[1-9][0-9]*$"}]}
    return schema


def _state_sop_output_schema(
    references: tuple[StateCaseEvaluationRef, ...],
) -> dict[str, JsonValue]:
    schema = _planning_output_schema()
    if not references:
        return schema
    state = "#/$defs/StateCaseEvaluationRef"
    name = "AllowedStateSopCheck"
    _schema_object(schema, "$defs")[name] = {
        "$ref": state, "enum": [reference.model_dump(mode="json") for reference in references],
    }
    for model_name in ("ObservedUnresolvedFinding", "ObservedSopCitation"):
        props = _schema_object(schema, "$defs", model_name, "properties")
        choices = _schema_object(props, "evaluation")["oneOf"]
        if not isinstance(choices, list) or {"$ref": state} not in choices:
            raise ValueError("The output format does not accept the checked SOP reference.")
        props["evaluation"] = {"$ref": "#/$defs/" + name}
    return schema


def _b3_citation_shape() -> dict[str, JsonValue]:
    fields: list[JsonValue] = ["evidence_refs", "sop_refs", "digital_twin_refs"]
    # Model-visible key inventory, not a source, example, or output default.
    return {
        "version": NESTED_CITATION_INPUT,
        "required_claim_array_keys": fields,
        "guidance": (
            "Every assessment.claims item must include all listed citation keys as JSON arrays, "
            "including digital_twin_refs. Include a nonempty array of exact delivered references "
            "for each source family relied on by the claim. Use [] only when that claim does not "
            "rely on that source family; do not remove support or invent a reference to fill an array."
        ),
    }


def _uses_raw_sop_references(config: ObservedNativeConfig) -> bool:
    specific = config.configuration_specific
    return (
        config.configuration == B1
        and config.suite_id.startswith((B1_RAW_SOP_REFERENCE_SUITE_PREFIX, B1_B2_EVIDENCE_SUITE_PREFIX))
        and isinstance(specific, ObservedSingleConfiguration)
        and specific.prompt.instruction_set == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT
    )


def _uses_b2_evidence(config: ObservedNativeConfig) -> bool:
    specific = config.configuration_specific
    return (
        config.configuration == B2
        and config.suite_id.startswith((B2_STATE_EVIDENCE_SUITE_PREFIX, B1_B2_EVIDENCE_SUITE_PREFIX))
        and isinstance(specific, ObservedSingleConfiguration)
        and specific.prompt.instruction_set == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT
    )


def _read_state_evidence(
    state: IncidentState, records: tuple[AnyEvidenceRecord, ...],
) -> list[dict[str, JsonValue]]:
    """Project only independently verified records cited by the accepted State."""
    # The evidence does not carry a run ID. Its link to a run was
    # established by verify_basis; State references must still be same-run.
    if any(ref.run_id != state.run_id for ref in state.evidence_refs):
        raise ValueError("The evidence reference belongs to a different run.")
    ordered = tuple(ref.evidence_id for ref in state.evidence_refs)
    expected = set(ordered)
    resolved: dict[str, AnyEvidenceRecord] = {}
    for record in records:
        key = record.evidence_id
        if key not in expected:
            continue
        if key in resolved:
            raise ValueError("The evidence reference matches more than one record.")
        resolved[key] = record
    if resolved.keys() != expected:
        raise ValueError("The evidence reference has no checked record.")
    return [dump_evidence(resolved[key]) for key in ordered]


def _b1_wire_guidance(config: ObservedNativeConfig) -> dict[str, str] | None:
    specific = config.configuration_specific
    if (config.configuration != B1 or B1_WIRE_SUITE_SUFFIX not in config.suite_id
            or not isinstance(specific, ObservedSingleConfiguration)
            or specific.prompt.instruction_set != OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT):
        return None
    return {"version": B1_WIRE_GUIDANCE_VERSION, "guidance": B1_WIRE_GUIDANCE.strip()}


def _impact_question_guidance(
    config: ObservedNativeConfig, role: SavedRoleDefinition | None,
) -> dict[str, str] | None:
    if not has_impact_question_guidance(config.suite_id):
        return None
    if config.configuration in {B1, B2}:
        specific = config.configuration_specific
        if (role is not None or not isinstance(specific, ObservedSingleConfiguration)
                or specific.prompt.instruction_set != OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT):
            return None
    elif not (config.configuration == B3 and role is not None and role.role_id == ROLE_PLANNING
              and role.prompt.instruction_set == PLANNING_STRICT_REPLY_PROMPT):
        return None
    return {"version": IMPACT_QUESTION_GUIDANCE_VERSION, "guidance": IMPACT_QUESTION_GUIDANCE}


def source_tool_round_limit(config: ObservedNativeConfig) -> int:
    specific = config.configuration_specific
    if isinstance(specific, ObservedRoleConfiguration):
        return specific.orchestration.max_tool_rounds
    return config.source_tool_attempt_limit


def _can_finish_with_sop_without_dt(
    request: InferenceRequest, material: Mapping[str, object],
) -> bool:
    # This opt-in is deliberately limited to the saved input with Digital Twin off.
    # Both SOP tools read the same case procedure settings.
    if request.context.role is not None:
        return False
    names = {item.name for item in request.allowed_tools}
    if (SOP_CHECK_TOOL not in names
            or not names <= {SOP_CHECK_TOOL, SOP_MISSING_FACTS_TOOL, DIGITAL_TWIN_SOURCE_TOOL}
            or any(item.source_kind is not SourceToolKind.CASE for item in request.allowed_tools)):
        return False
    resources = material.get("source_resources")
    basis = material.get("basis")
    observations = material.get("source_observations")
    if (not isinstance(resources, dict) or resources.get("dt") != []
            or resources.get("sop") != ["sop-main"]
            or not isinstance(basis, dict) or not isinstance(observations, list)):
        return False
    current = False
    for value in observations:
        try:
            observation = CaseSourceToolObservation.model_validate(value)
        except ValidationError:
            return False
        if observation.operation == READ_DIGITAL_TWIN:
            return False
        if observation.operation != CHECK_SOP or observation.resource_id != "sop-main":
            continue
        artifact = observation.artifact
        if isinstance(artifact, RawCaseSopEvaluation):
            matches = basis.get("kind") == RAW_EVIDENCE_SCOPE_BASIS and (
                artifact.selection.scope.model_dump(mode="json") == basis.get("scope")
            )
        elif isinstance(artifact, StateCaseSopEvaluation):
            matches = basis.get("kind") == "state" and (
                artifact.selection.state.model_dump(mode="json") == basis.get("state")
            )
        else:
            return False
        # A nonempty set of supporting reads is outside the rules for runs with Digital Twin off.
        if artifact.selection.contexts:
            return False
        current = current or matches
    return current


def source_tools_exhausted(
    request: InferenceRequest, *, max_tool_rounds: int, max_tool_attempts: int,
    reuse_sop_without_dt: bool = False,
) -> bool:
    """Check the saved tool counts against the limits for this request."""
    if not request.allowed_tools:
        return False
    if len(request.messages) != 2 or request.messages[1].role != "user":
        raise ValueError("source tool limits need the saved reasoning input")
    material = strict_json_loads(request.messages[1].content)
    if not isinstance(material, dict) or material.get("input_kind") != MODEL_SOURCE_INPUT_KIND:
        raise ValueError("source tool limits need the saved reasoning input")
    tool_rounds = material.get("tool_rounds")
    prior = material.get("prior_tool_results")
    if type(tool_rounds) is not int or tool_rounds < 0 or not isinstance(prior, list) or tool_rounds > len(prior):
        raise ValueError("To check the source tool limits, use the original tool counts.")
    return (
        tool_rounds >= max_tool_rounds or len(prior) >= max_tool_attempts
        or (reuse_sop_without_dt and _can_finish_with_sop_without_dt(request, material))
    )


def required_sop_tools(
    request: InferenceRequest, *, max_tool_attempts: int,
) -> frozenset[str]:
    """Choose from demonstrably current source observations, not model output."""
    if not request.allowed_tools:
        return frozenset()
    if len(request.messages) != 2 or request.messages[1].role != "user":
        raise ValueError("the required SOP check needs the saved reasoning input")
    material = strict_json_loads(request.messages[1].content)
    if not isinstance(material, dict) or material.get("input_kind") != MODEL_SOURCE_INPUT_KIND:
        raise ValueError("the required SOP check needs the saved reasoning input")
    observations, prior = material.get("source_observations"), material.get("prior_tool_results")
    resources = material.get("source_resources")
    if (not isinstance(observations, list) or not isinstance(prior, list)
            or not isinstance(resources, dict) or not isinstance(resources.get("dt"), list)):
        raise ValueError("The SOP check needs the saved source list.")
    if any(isinstance(item, dict) and item.get("operation") == CHECK_SOP for item in observations):
        return frozenset()
    if len(prior) >= max_tool_attempts:
        return frozenset()  # Existing exhausted-budget choice is authoritative.
    sop = SOP_CHECK_TOOL
    if sop not in {tool.name for tool in request.allowed_tools}:
        raise ValueError("mandatory SOP is not allowed for this request")
    if len(prior) < max_tool_attempts - 1 and resources["dt"]:
        # Allow a useful Digital Twin search first, but reserve the last slot for SOP.
        return frozenset({sop, DIGITAL_TWIN_SOURCE_TOOL})
    return frozenset({sop})


def reserved_b4_a3_sop_tools(
    request: InferenceRequest, *, max_tool_rounds: int, max_tool_attempts: int,
) -> frozenset[str]:
    """Leave one last opportunity to use the approved procedure tool in A3."""
    if request.context.role != ROLE_SOP_CONTEXT_RETRIEVAL or not request.allowed_tools:
        return frozenset()
    if source_tools_exhausted(
        request, max_tool_rounds=max_tool_rounds, max_tool_attempts=max_tool_attempts,
    ):
        return frozenset()
    material = strict_json_loads(request.messages[1].content)
    assert isinstance(material, dict)  # validated above by source_tools_exhausted
    observations = material.get("source_observations")
    rounds, prior = material.get("tool_rounds"), material.get("prior_tool_results")
    if not isinstance(observations, list) or type(rounds) is not int or not isinstance(prior, list):
        raise ValueError("The B4 procedure check needs the saved tool counts.")
    if any(isinstance(item, dict) and item.get("operation") == CHECK_SOP for item in observations):
        return frozenset()
    # Only the application-built authenticated direct-location scope permits deferral.
    scope = material.get(b4_deferred_sop.FIELD)
    if isinstance(scope, dict) and scope.get("version") == b4_deferred_sop.VERSION:
        resources = scope.get("resources")
        if (isinstance(resources, list) and all(isinstance(item, str) for item in resources)
                and len(set(resources)) >= 2):
            return frozenset()
    if rounds + 1 < max_tool_rounds and len(prior) + 1 < max_tool_attempts:
        return frozenset()
    inventory = material.get("source_resources")
    sop = SOP_CHECK_TOOL
    if (not isinstance(inventory, dict) or not inventory.get("sop")
            or sop not in {tool.name for tool in request.allowed_tools}):
        return frozenset()
    return frozenset({sop})


@dataclass(frozen=True)
class RequestSources:
    evidence: tuple[AnyEvidenceRecord, ...]
    receipts: list[dict[str, JsonValue]]
    observations: tuple[CaseSourceToolObservation, ...]
    findings: list[dict[str, JsonValue]]
    state_sop_refs: tuple[StateCaseEvaluationRef, ...]
    sop_handles: dict[str, JsonValue]


async def _read_request_sources(
    sources: CaseSourceReader, *, records: tuple[AnyEvidenceRecord, ...], call_id: str,
    raw_finding_handles: bool, state_sop_refs: bool, b3_handles: bool,
) -> RequestSources:
    receipts: list[dict[str, JsonValue]] = []
    original_observations: list[CaseSourceToolObservation] = []
    findings: list[dict[str, JsonValue]] = []
    checked_state_sop_refs: list[StateCaseEvaluationRef] = []
    delivered_state_sop: set[StateCaseEvaluationRef] = set()
    delivered_raw_sop: set[RawCaseEvaluationRef] = set()
    handle_inventory: dict[str, JsonValue] = {}
    for receipt_id in sources.delivered_receipt_ids:
        receipt = await sources.verify_receipt(receipt_id)
        original_observations.append(receipt.observation)
        receipts.append(receipt.observation.model_dump(mode="json"))
        if raw_finding_handles and isinstance(receipt.observation.artifact, RawCaseSopEvaluation):
            raw_reference = case_evaluation_reference(receipt.observation.artifact)
            if not isinstance(raw_reference, RawCaseEvaluationRef):
                raise ValueError("delivered B1 raw SOP artifact lacks its exact reference")
            delivered_raw_sop.add(raw_reference)
        if (state_sop_refs or b3_handles) and isinstance(receipt.observation.artifact, StateCaseSopEvaluation):
            delivered = case_evaluation_reference(receipt.observation.artifact)
            if not isinstance(delivered, StateCaseEvaluationRef):
                raise ValueError("B2 delivered SOP artifact lacks its State evaluation reference")
            delivered_state_sop.add(delivered)
    for reference in sources.evaluations:
        evaluation = await sources.verify_evaluation(reference)
        if not isinstance(evaluation, RawCaseSopEvaluation | StateCaseSopEvaluation):
            raise TypeError("the reply requires the original SOP check")
        if state_sop_refs:
            if (not isinstance(reference, StateCaseEvaluationRef) or not isinstance(evaluation, StateCaseSopEvaluation)
                    or reference not in delivered_state_sop or case_evaluation_reference(evaluation) != reference):
                raise ValueError("B2 SOP reference lacks its exact verified delivered State artifact")
            if reference not in checked_state_sop_refs:
                checked_state_sop_refs.append(reference)
        if b3_handles and isinstance(reference, StateCaseEvaluationRef) and isinstance(evaluation, StateCaseSopEvaluation):
            if reference in delivered_state_sop and case_evaluation_reference(evaluation) == reference:
                for step in evaluation.steps:
                    citation: dict[str, JsonValue] = {
                        "evaluation": reference.model_dump(mode="json"),
                        "step_ref": {
                            "sop_id": evaluation.selection.sop.sop_id,
                            "step_set": evaluation.selection.sop.step_set,
                            "step_id": step.step_id,
                        },
                    }
                    handle = sop_step_handle(call_id, citation)
                    if handle in handle_inventory and handle_inventory[handle] != citation:
                        raise ValueError("Two B3 procedure steps use the same reference.")
                    handle_inventory[handle] = citation
        if raw_finding_handles and (
            not isinstance(reference, RawCaseEvaluationRef) or not isinstance(evaluation, RawCaseSopEvaluation)
            or reference not in delivered_raw_sop or case_evaluation_reference(evaluation) != reference
        ):
            raise ValueError("B1 raw finding lacks its independently verified delivered evaluation")
        for step in evaluation.steps:
            findings.extend(ObservedUnresolvedFinding(evaluation=reference, step_id=step.step_id,
                                                      finding=finding).model_dump(mode="json")
                            for finding in step.requirements
                            if finding.requirement_id in step.mandatory_unknown or finding.status == "conflicted")
    return RequestSources(records, receipts, tuple(original_observations), findings,
                          tuple(checked_state_sop_refs), handle_inventory)


def _add_raw_inputs(
    config: ObservedNativeConfig, material: dict[str, object], inputs: RequestSources, *,
    call_id: str, use_finding_handles: bool,
) -> None:
    material[RAW_EVIDENCE_PROMPT_FIELD] = [dump_evidence(record) for record in inputs.evidence]
    wire_guidance = _b1_wire_guidance(config)
    if wire_guidance is not None:
        material["model_authored_wire_guidance"] = wire_guidance
    if not _uses_raw_sop_references(config):
        return
    schema = _planning_output_schema(raw_sop_references=True)
    material["output_schema"] = schema
    material["raw_sop_reference_guidance"] = B1_RAW_SOP_REFERENCE_GUIDANCE.strip()
    if use_finding_handles:
        order = [raw_finding_handle(call_id, i, row) for i, row in enumerate(inputs.findings)]
        if len(set(order)) != len(order):
            raise ValueError("ambiguous exact B1 raw finding handles")
        material[RAW_FINDING_HANDLES_MATERIAL] = {"required": order, "inventory": dict(zip(order, inputs.findings, strict=True))}
        material["source_findings"] = order
        _schema_object(schema, "properties", "source_findings").update({
            "items": {"type": "string", "enum": [*order]} if order else False,
            "minItems": len(order), "maxItems": len(order),
        })
        material["raw_finding_handle_guidance"] = (
            "For output source_findings copy the exact supplied ordered list of handles, not full "
            "objects. The inventory explains each checked finding. Keep every handle as given. "
            "This replaces only the wire form of source_findings, not basis or SOP citation objects."
        )


def _add_role_inputs(
    config: ObservedNativeConfig, material: dict[str, object], *, role: SavedRoleDefinition,
    sources: CaseSourceReader, inputs: RequestSources, calls: CaseModelCalls,
    nested: bool, round_index: int, tool_rounds: int, state: StateBinding,
) -> None:
    atomic_claims = _b4_claim_instructions(config, role)
    if atomic_claims is not None:
        material["b4_planning_claim_shape"] = atomic_claims
    claim_units = b4_claim_instructions(config.configuration, config.suite_id, role.role_id)
    if claim_units is not None:
        material["b4_claim_evidence_units"] = claim_units
    summary_facts = b4_report_facts(config.configuration, config.suite_id, role.role_id)
    if summary_facts is not None:
        material["b4_assessment_summary_guidance"] = summary_facts
    if planning_evidence_handles_enabled(config.configuration, config.suite_id, role.role_id):
        material[PLANNING_EVIDENCE_HANDLES_FIELD] = build_planning_evidence_labels(sources.evidence_sources)
        material["output_schema"] = _planning_output_schema(evidence_handles=True)
    if reported_location_coverage_enabled(config.configuration, config.suite_id, role.role_id):
        allow_dt = any(tool.name == DIGITAL_TWIN_SOURCE_TOOL for tool in role.allowed_tools)
        # Reserve existing final-planning and verifier model slots; this
        # never changes tool admission or issues a read for the model.
        spare = min(config.source_tool_attempt_limit - len(calls.tools),
                    source_tool_round_limit(config) - tool_rounds,
                    config.common_factors.resources.max_calls - len(calls.prefix) - 2)
        material[REPORTED_LOCATION_COVERAGE_FIELD] = build_reported_location_coverage(
            inputs.evidence, tuple((item.resource_id, item.query) for item in sources.source_profile.digital_twin),
            inputs.observations, dt_mode=config.dt_condition,
            planning_lookup_slots=max(0, spare) if allow_dt and sources.evaluations else 0,
        )
    if (nested and config.configuration == B3 and role.role_id == ROLE_PLANNING
            and role.prompt.instruction_set == PLANNING_STRICT_REPLY_PROMPT):
        material["planning_citation_shape"] = _b3_citation_shape()
    # Keep the evidence sent to the fixed role alongside its
    # allowed State fields; both B3 and B4 receive identical role inputs.
    material["stored_evidence_records"] = [dump_evidence(record) for record in inputs.evidence]
    material["role_id"] = role.role_id
    material["role_response_schema"] = ObservedRoleResponse.model_json_schema()
    if (config.configuration == B4 and isinstance(config.configuration_specific, ObservedRoleConfiguration)
            and b4_deferred_sop.enabled(config.suite_id)
            and role.role_id in (ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING)):
        capacity = min(
            source_tool_round_limit(config),
            config.configuration_specific.orchestration.max_rounds_per_role - 1,
            config.source_tool_attempt_limit - len(calls.tools) + tool_rounds - 1,
            config.common_factors.resources.max_calls - len(calls.prefix) + round_index - 4,
        ) if role.role_id == ROLE_SOP_CONTEXT_RETRIEVAL else source_tool_round_limit(config)
        ids = b4_deferred_sop.eligible_resources(inputs.evidence, sources, capacity=capacity)
        if role.role_id == ROLE_PLANNING:
            delivered = {item.resource_id for item in inputs.observations if item.operation == READ_DIGITAL_TWIN}
            if not set(ids) <= delivered or sources.evaluations:
                ids = ()
        scope = b4_deferred_sop.guidance(role.role_id, ids)
        if scope is not None:
            material[b4_deferred_sop.FIELD] = scope
    echo = b4_role_basis_echo(config.configuration, config.suite_id, role.role_id, state)
    if echo is not None:
        material["role_response_basis_echo"] = echo
    if role.prompt.instruction_set in {
        ROLE_STATE_REPLY_PROMPT, PLANNING_FINISH_PROMPT,
        PLANNING_COPY_FINDINGS_PROMPT, PLANNING_LOCATION_CITATION_PROMPT, PLANNING_CITATION_ARRAYS_PROMPT,
        PLANNING_STRICT_REPLY_PROMPT, SOP_RESOURCE_ID_PROMPT,
    }:
        material["allowed_state_operations"] = list(role.allowed_operations)
        if role.role_id != ROLE_PLANNING:
            del material["output_schema"]
    material["actor"] = {"kind": "agent", "actor_id": "agent-" + role.role_id,
                         "role": role.role_id}


async def build_reasoning_request(
    config: ObservedNativeConfig, *, sources: CaseSourceReader,
    calls: CaseModelCalls, call_id: str, role: SavedRoleDefinition | None,
    round_index: int, tool_rounds: int,
) -> tuple[InferenceRequest, InferenceTraceScope]:
    """Read original current material; never evaluate a tool on the model's behalf."""
    calls.require_current_sources(sources)
    records = await sources.verify_basis(sources.basis, sources.evidence_sources)
    raw_finding_handles = (
        role is None and _uses_raw_sop_references(config)
        and RAW_FINDING_HANDLES_MARKER in config.suite_id.split("-")
    )
    suite = getattr(config, "suite_id", "")
    nested = suite.removesuffix(B3_SOP_HANDLES_SUFFIX).endswith(NESTED_CITATION_SUITE_SUFFIX)
    b3_handles = (suite.endswith(B3_SOP_HANDLES_SUFFIX) and config.configuration == B3
                  and role is not None and role.role_id == ROLE_PLANNING
                  and role.prompt.instruction_set == PLANNING_STRICT_REPLY_PROMPT)
    inputs = await _read_request_sources(
        sources, records=records, call_id=call_id, raw_finding_handles=raw_finding_handles,
        state_sop_refs=nested and config.configuration == B2, b3_handles=b3_handles,
    )
    findings = inputs.findings
    receipts = inputs.receipts
    handle_inventory = inputs.sop_handles
    checked_state_sop_refs = inputs.state_sop_refs
    basis = sources.basis
    schema = _planning_output_schema()
    material: dict[str, object] = {
        "input_kind": MODEL_SOURCE_INPUT_KIND,
        "basis": basis.model_dump(mode="json"),
        "source_resources": {
            "sop": [item.resource_id for item in sources.source_profile.sop],
            "dt": [item.resource_id for item in sources.source_profile.digital_twin],
        },
        "source_observations": receipts,
        "source_findings": findings,
        "round_index": round_index,
        "tool_rounds": tool_rounds,
        "remaining_model_calls": config.common_factors.resources.max_calls - len(calls.prefix),
        "prior_tool_results": [tool.result.model_dump(mode="json") if tool.result is not None else None
                               for tool in calls.tools],
        "output_schema": schema,
    }
    if b3_handles:
        material[SOP_HANDLES_MATERIAL] = handle_inventory
        handles: list[JsonValue] = [*sorted(handle_inventory)]
        for model_name in ("ObservedClaim", "ObservedAction"):
            refs = _schema_object(schema, "$defs", model_name, "properties", "sop_refs")
            refs["items"] = (
                {"type": "string", "enum": handles} if handles else False
            )
        material["b3_sop_step_handle_guidance"] = (
            "For claims and actions, sop_refs is an array of exact supplied short handle strings. "
            "Select the exact handle for the evaluation and step used; use [] if not relying on SOP. "
            "Do not put a citation object in sop_refs. source_findings still uses the supplied full evaluation objects."
        )
    if b3_handles and FINDING_HANDLES_MARKER in suite.split("-"):
        order = [source_finding_handle(call_id, index, row) for index, row in enumerate(findings)]
        if len(set(order)) != len(order):
            raise ValueError("Two source findings use the same reference.")
        material[FINDING_HANDLES_MATERIAL] = {"required": order, "inventory": dict(zip(order, findings, strict=True))}
        material["source_findings"] = order
        shape = _schema_object(schema, "properties", "source_findings")
        shape.update({"items": {"type": "string", "enum": [*order]} if order else False,
                      "minItems": len(order), "maxItems": len(order)})
        material["b3_sop_step_handle_guidance"] = (
            "For claims and actions, use exact supplied short SOP step handles in sop_refs. "
            "For source_findings, copy only the exact supplied ordered string list, not full objects. "
            "The source-finding inventory gives the verified full text and scope for reasoning."
        )
    impact = _impact_question_guidance(config, role)
    if impact is not None:
        material["affected_impact_question"] = impact
    atomic_claims = _atomic_b1_b3_claim_shape(config, role)
    if atomic_claims is not None:
        material["assessment_claim_shape"] = atomic_claims
    guidance = role_source_usage_guidance(config, role.role_id if role else None)
    if guidance is not None:
        material["source_usage_guidance"] = guidance
    if isinstance(basis, RawEvidenceScopeBasis):
        if role is not None or config.configuration != B1:
            raise ValueError("raw reasoning cannot install a State role")
        _add_raw_inputs(config, material, inputs, call_id=call_id, use_finding_handles=raw_finding_handles)
    else:
        state = await sources.verified_state(basis.state)
        document = dump_incident_state(state)
        material["state"] = ({key: document[key] for key in role.state_fields}
                             if role is not None else document)
        if (role is None and nested and config.configuration == B2 and checked_state_sop_refs
                and isinstance(config.configuration_specific, ObservedSingleConfiguration)
                and config.configuration_specific.prompt.instruction_set == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT):
            material["output_schema"] = _state_sop_output_schema(checked_state_sop_refs)
            material["state_sop_reference_guidance"] = (
                "Copy each source_findings evaluation object whole from the supplied findings. "
                "For SOP citations select the exact evaluation object the tool gave you. "
                "Keep the fields from that same object together."
            )
        if role is None and _uses_b2_evidence(config):
            material["stored_evidence_records"] = _read_state_evidence(state, records)
        if role is not None:
            _add_role_inputs(
                config, material, role=role, sources=sources, inputs=inputs, calls=calls,
                nested=nested, round_index=round_index, tool_rounds=tool_rounds, state=basis.state,
            )
    resources = config.common_factors.resources
    if role is None:
        specific = config.configuration_specific
        if not isinstance(specific, ObservedSingleConfiguration):
            raise TypeError("single-agent reasoning requires its actual checked instructions")
        prompt, instructions = specific.prompt, specific.instructions
        allowed = tuple(tool.declaration for tool in resources.tools)
    else:
        prompt, instructions, allowed = role.prompt, role.instructions, role.allowed_tools
    context = sources.context.model_copy(update={"role": role.role_id if role is not None else None})
    request = InferenceRequest(
        call_id=call_id, context=context, model=resources.model, settings=resources.settings,
        prompt=prompt, messages=(Message(role="system", content=operator_response_instructions(instructions, role.role_id if role else None, material)),
                                 Message(role="user", content=write_stable_json(material).decode())),
        allowed_tools=allowed, timeout_ms=resources.timeout_ms,
    )
    if source_context_enabled():
        source_counts = count_reasoning_sources(request.messages[1].content)
        transport = config.common_factors.transport
        sop_evaluation_required = (
            config.configuration in (B1, B2)
            and isinstance(transport, ObservedResponsesTransport)
            and transport.single_agent_sop_policy == RESPONSES_REQUIRED_SOP_POLICY
            and bool(request.allowed_tools)
        )
        log_source_context("reasoning_request_built", {
            "evidence_records": source_presence(
                "required" if isinstance(basis, RawEvidenceScopeBasis) else "indeterminate",
                len(records), source_counts["evidence_records"],
            ),
            "sop": source_presence(
                "indeterminate",
                sum(row.get("operation") in (CHECK_SOP, CHECK_SOP_MISSING) for row in receipts),
                source_counts["sop"],
            ),
            "sop_evaluation": source_presence(
                "required" if sop_evaluation_required else "indeterminate",
                sum(row.get("operation") == CHECK_SOP for row in receipts),
                source_counts["sop_evaluation"],
            ),
            "digital_twin": source_presence(
                "not_required" if config.dt_condition == DIGITAL_TWIN_OFF else "indeterminate",
                sum(row.get("operation") == READ_DIGITAL_TWIN for row in receipts), source_counts["digital_twin"],
            ),
        }, count_basis="verified_records_and_current_receipts")
    reference = AvailableInput(status="available", reference=InputRef(
        input_id=call_id, representation="inference_request",
    ))
    trace_basis = (RawEvidenceBasis(kind=RAW_EVIDENCE_TRACE_BASIS, state_version=None, input=reference)
                   if isinstance(basis, RawEvidenceScopeBasis) else StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=basis.state))
    scope = InferenceTraceScope(
        actor=AgentActor(kind="agent", agent_id="agent-" + role.role_id if role else "observed-single-agent",
                         role=RoleRef(role_id=role.role_id, role_version=role.version) if role else None),
        basis=trace_basis, request_input=reference, parent_action_id=None, retry_of_action_id=None,
    )
    return request, scope
