"""Exact source2 reasoning projections from actual installed source owners.

Case labels, scheduling metadata and scoring targets are never reasoning input.
The same frozen role resources serve fixed and adaptive orchestration.
"""

import rfc8785
from pydantic import JsonValue, ValidationError

from incident_platform.experiments import b4_deferred_sop
from incident_platform.experiments.observed_role_basis_echo import b4_role_basis_echo
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.dev30_source_observations import Dev30ObservedSources
from incident_platform.experiments.observed_call_integration import OwnedObservedCalls
from incident_platform.experiments.observed_b4_claim_units import b4_claim_units_projection
from incident_platform.experiments.observed_native_records import (
    B1_B2_EVIDENCE_SUITE_PREFIX,
    B2_CANONICAL_EVIDENCE_PROJECTION_VERSION,
    B2_CANONICAL_EVIDENCE_SUITE_PREFIX,
    B1_RAW_SOP_REFERENCE_GUIDANCE,
    B1_RAW_SOP_REFERENCE_PROJECTION_VERSION,
    B1_RAW_SOP_REFERENCE_SUITE_PREFIX,
    OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT,
    B4_ATOMIC_CLAIMS_PROJECTION_VERSION,
    B4_ATOMIC_CLAIMS_SUITE_SUFFIX,
    IMPACT_QUESTION_GUIDANCE,
    IMPACT_QUESTION_GUIDANCE_VERSION,
    B1_WIRE_GUIDANCE,
    B1_WIRE_GUIDANCE_VERSION,
    B1_WIRE_SUITE_SUFFIX,
    ATOMIC_B1_B3_PROJECTION_VERSION,
    ATOMIC_B1_B3_SUITE_SUFFIX,
    NESTED_CITATION_PROJECTION_VERSION,
    NESTED_CITATION_SUITE_SUFFIX,
    ObservedNativeConfig,
    ObservedRoleConfiguration,
    ObservedSingleConfiguration,
    role_source_usage_guidance,
)
from incident_platform.experiments.observed_transport import OPENAI_OWNED_SOP_CHOICE, ObservedResponsesTransport
from incident_platform.experiments.role_configuration import FrozenRole
from incident_platform.experiments.source_tool_model import SourceToolObservationV2
from incident_platform.inference.model import InferenceRequest, Message
from incident_platform.output.common_model import BoundRawBasis
from incident_platform.output.observed_model import (
    ObservedStructuredOutput,
    ObservedUnresolvedFinding,
)
from incident_platform.persistence.observed_role_records import (
    OBSERVED_PLANNING_FINISH_R7,
    OBSERVED_PLANNING_FINISH_R8,
    OBSERVED_PLANNING_FINISH_R9,
    OBSERVED_PLANNING_FINISH_R10,
    OBSERVED_PLANNING_FINISH_R11,
    OBSERVED_SOP_SELECTION_R11,
    OBSERVED_ROLE_CONTRACT_R5,
    ObservedRoleResponse,
)
from incident_platform.output.observed_sop_handles import (
    B3_SOP_HANDLES_SUFFIX, FINDING_HANDLES_MARKER, FINDING_HANDLES_MATERIAL,
    SOP_HANDLES_MATERIAL, sop_step_handle, source_finding_handle,
)
from incident_platform.output.observed_raw_finding_handles import (
    RAW_FINDING_HANDLES_MARKER, RAW_FINDING_HANDLES_MATERIAL, raw_finding_handle,
)
from incident_platform.sop.location_io import evaluation_reference_v2
from incident_platform.sop.location_models import EvaluationRefV2, RawEvaluationRefV2, RawSopEvaluationV2, SopEvaluationV2
from incident_platform.state.loader import dump_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.source_context_diagnostics import (
    log_source_context,
    reasoning_projected,
    source_context_enabled,
    source_presence,
)
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    InputRef,
    RawEvidenceBasis,
    RoleRef,
    StateBasis,
)

from incident_platform.experiments.dev30_reported_location_coverage import (
    REPORTED_LOCATION_COVERAGE_FIELD,
    build_reported_location_coverage,
    reported_location_coverage_enabled,
)
from incident_platform.experiments.observed_planning_summary import b4_summary_facts_projection
from incident_platform.experiments.observed_planning_evidence import (
    PLANNING_EVIDENCE_HANDLES_FIELD,
    planning_evidence_handles_enabled,
    planning_evidence_projection,
)


OBSERVED_PROJECTION_VERSION = "shared-observed-projections-r1"


def _b4_atomic_claims_projection(
    config: ObservedNativeConfig, role: FrozenRole,
) -> dict[str, JsonValue] | None:
    suite = getattr(config, "suite_id", "")
    if (config.configuration != "B4" or role.role_id != "planning"
            or not suite.startswith("dev30-b4-diagnostic-plan-r1-")
            or not suite.endswith(B4_ATOMIC_CLAIMS_SUITE_SUFFIX)):
        return None
    return {
        "version": B4_ATOMIC_CLAIMS_PROJECTION_VERSION,
        "guidance": (
            "Use one factual proposition per assessment.claims item, with the exact delivered citation "
            "that supports that proposition. Split a mixed claim if its propositions rely on different "
            "evidence or have different certainty. Distinguish reported facts, verified facts, and "
            "unverified conditions; a reported observation or topology alone is not operational proof. "
            "Keep independently meaningful delivered facts, including a verified DT mapping that is relevant "
            "to the incident, as their own precisely cited claims. Do not duplicate a fact just to add a citation "
            "or infer a new relationship. If documenting what a source marks unknown, cite that specific "
            "finding and do not assert the underlying fact or its negation. "
            "Keep pending SOP checks, missing measurements, and operator questions in terminal.reason "
            "or terminal.operator_decision_requested as appropriate, not a bundled factual assertion. "
            "Keep the required source_findings exact; do not omit pending items from that array. "
            "Keep assessment.summary neutral and short: restate only the same backed propositions from "
            "assessment.claims, preserving their certainty and scope. Do not include unresolved checklist "
            "items, operator requests, or new assertions in the summary, and do not imply resolution or authorization. "
            "Do not add unsupported claims, infer permission, or change which decision the evidence supports."
        ),
    }


def _atomic_b1_b3_claim_shape(
    config: ObservedNativeConfig, role: FrozenRole | None,
) -> dict[str, JsonValue] | None:
    suite = getattr(config, "suite_id", "").removesuffix(B3_SOP_HANDLES_SUFFIX)
    if not suite.endswith((
        ATOMIC_B1_B3_SUITE_SUFFIX,
        ATOMIC_B1_B3_SUITE_SUFFIX + NESTED_CITATION_SUITE_SUFFIX,
    )):
        return None
    if not ((role is None and config.configuration in ("B1", "B2"))
            or (role is not None and role.role_id == "planning" and config.configuration == "B3")):
        return None
    return {
        "version": ATOMIC_B1_B3_PROJECTION_VERSION,
        "guidance": (
            "Put one factual proposition in each assessment.claims item and cite the exact delivered "
            "evidence for that proposition. Separate propositions with different support or certainty. "
            "Distinguish reported observations, verified observations, and unresolved conditions. "
            "Keep meaningful supported facts, including any relevant delivered and verified DT mapping, "
            "as separately cited claims; a mapping does not establish an operational condition. "
            "If a delivered source marks a condition unknown, preserve that uncertainty. An unknown "
            "neither establishes the condition nor its negation. Keep required source_findings and any "
            "required State items exact. Put pending checks, missing measurements and operator questions "
            "in terminal.reason or terminal.operator_decision_requested as appropriate, not in factual "
            "claims. Keep assessment.summary short and neutral: restate only the same supported "
            "propositions as assessment.claims with the same certainty and scope. Do not add checklist "
            "items, requests, new facts, or implications of resolution or authorization to the summary. "
            "Do not omit material supported facts, duplicate claims, or change evidence-based decision rules."
        ),
    }


def _planning_output_schema(*, raw_sop_references: bool = False, evidence_handles: bool = False) -> dict[str, JsonValue]:
    schema = ObservedStructuredOutput.model_json_schema()
    if raw_sop_references:
        # The final output parser already requires a raw reference for either
        # use in B1. This changes only the advertised shape for the new prompt.
        raw = "#/$defs/RawEvaluationRefV2"
        for name in ("ObservedUnresolvedFinding", "ObservedSopCitation"):
            evaluation = schema["$defs"][name]["properties"]["evaluation"]
            if {"$ref": raw} not in evaluation["oneOf"]:
                raise ValueError("raw SOP reference schema no longer matches the output contract")
            schema["$defs"][name]["properties"]["evaluation"] = {"$ref": raw}
    if evidence_handles:
        for name in ("ObservedClaim", "ObservedAction", "FullMissingInformation"):
            refs = schema["$defs"][name]["properties"]["evidence_refs"]
            refs["items"] = {"anyOf": [refs["items"], {"type": "string", "pattern": "^e[1-9][0-9]*$"}]}
    return schema


def _owned_state_sop_output_schema(
    references: tuple[EvaluationRefV2, ...],
) -> dict[str, JsonValue]:
    schema = _planning_output_schema()
    if not references:
        return schema
    state = "#/$defs/EvaluationRefV2"
    name = "OwnedStateSopEvaluationRef"
    schema["$defs"][name] = {
        "$ref": state, "enum": [reference.model_dump(mode="json") for reference in references],
    }
    for owner in ("ObservedUnresolvedFinding", "ObservedSopCitation"):
        props = schema["$defs"][owner]["properties"]
        if {"$ref": state} not in props["evaluation"]["oneOf"]:
            raise ValueError("owned State SOP schema differs from the exact output contract")
        props["evaluation"] = {"$ref": "#/$defs/" + name}
    return schema


def _b3_citation_shape() -> dict[str, JsonValue]:
    fields = ["evidence_refs", "sop_refs", "digital_twin_refs"]
    # Model-visible key inventory, not a source, example, or output default.
    return {
        "version": NESTED_CITATION_PROJECTION_VERSION,
        "required_claim_array_keys": fields,
        "guidance": (
            "Every assessment.claims item must include all listed citation keys as JSON arrays, "
            "including digital_twin_refs. Include a nonempty array of exact delivered references "
            "for each source family relied on by the claim. Use [] only when that claim does not "
            "rely on that source family; do not remove support or invent a reference to fill an array."
        ),
    }


def _uses_raw_sop_reference_projection(config: ObservedNativeConfig) -> bool:
    specific = config.configuration_specific
    return (
        config.configuration == "B1"
        and config.suite_id.startswith((B1_RAW_SOP_REFERENCE_SUITE_PREFIX, B1_B2_EVIDENCE_SUITE_PREFIX))
        and isinstance(specific, ObservedSingleConfiguration)
        and specific.prompt.prompt_version == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT
    )


def _uses_b2_canonical_evidence_projection(config: ObservedNativeConfig) -> bool:
    specific = config.configuration_specific
    return (
        config.configuration == "B2"
        and config.suite_id.startswith((B2_CANONICAL_EVIDENCE_SUITE_PREFIX, B1_B2_EVIDENCE_SUITE_PREFIX))
        and isinstance(specific, ObservedSingleConfiguration)
        and specific.prompt.prompt_version == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT
    )


def _canonical_state_evidence(
    state: IncidentState, records: tuple[AnyEvidenceRecord, ...],
) -> list[dict[str, JsonValue]]:
    """Project only independently verified records cited by the accepted State."""
    # Canonical record payloads do not carry run_id. Their run custody was
    # established by verify_basis; State references must still be same-run.
    if any(ref.run_id != state.run_id for ref in state.evidence_refs):
        raise ValueError("State canonical evidence reference belongs to another run")
    ordered = tuple(ref.evidence_id for ref in state.evidence_refs)
    expected = set(ordered)
    resolved: dict[str, AnyEvidenceRecord] = {}
    for record in records:
        key = record.evidence_id
        if key not in expected:
            continue
        if key in resolved:
            raise ValueError("State canonical evidence reference is ambiguous")
        resolved[key] = record
    if resolved.keys() != expected:
        raise ValueError("State canonical evidence reference has no verified record")
    return [dump_evidence(resolved[key]) for key in ordered]


def _b1_wire_guidance(config: ObservedNativeConfig) -> dict[str, str] | None:
    specific = config.configuration_specific
    if (config.configuration != "B1" or B1_WIRE_SUITE_SUFFIX not in config.suite_id
            or not isinstance(specific, ObservedSingleConfiguration)
            or specific.prompt.prompt_version != OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT):
        return None
    return {"version": B1_WIRE_GUIDANCE_VERSION, "guidance": B1_WIRE_GUIDANCE.strip()}


def _impact_question_guidance(
    config: ObservedNativeConfig, role: FrozenRole | None,
) -> dict[str, str] | None:
    if "q1" not in config.suite_id.split("-"):
        return None
    if config.configuration in {"B1", "B2"}:
        specific = config.configuration_specific
        if (role is not None or not isinstance(specific, ObservedSingleConfiguration)
                or specific.prompt.prompt_version != OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT):
            return None
    elif not (config.configuration == "B3" and role is not None and role.role_id == "planning"
              and role.prompt.prompt_version == OBSERVED_PLANNING_FINISH_R11):
        return None
    return {"version": IMPACT_QUESTION_GUIDANCE_VERSION, "guidance": IMPACT_QUESTION_GUIDANCE}


def source_tool_round_limit(config: ObservedNativeConfig) -> int:
    specific = config.configuration_specific
    if isinstance(specific, ObservedRoleConfiguration):
        return specific.orchestration.max_tool_rounds
    return config.source_tool_attempt_limit


def _has_current_terminal_sop_without_dt(
    request: InferenceRequest, material: dict[str, JsonValue],
) -> bool:
    # This opt-in is deliberately limited to an unchanged, no-DT input.
    # Both registered SOP operations at v2 use the same owner evaluator.
    if request.context.role is not None:
        return False
    names = {item.name for item in request.allowed_tools}
    if ("source.sop.evaluate" not in names
            or not names <= {"source.sop.evaluate", "source.sop.missing", "source.dt.retrieve"}
            or any(item.version != "2.0.0" for item in request.allowed_tools)):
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
            observation = SourceToolObservationV2.model_validate(value)
        except ValidationError:
            return False
        if observation.operation == "dt_retrieve":
            return False
        if observation.operation != "sop_evaluate" or observation.resource_id != "sop-main":
            continue
        artifact = observation.artifact
        if isinstance(artifact, RawSopEvaluationV2):
            matches = basis.get("kind") == "raw_evidence" and (
                artifact.selection.scope.model_dump(mode="json") == basis.get("scope")
            )
        elif isinstance(artifact, SopEvaluationV2):
            matches = basis.get("kind") == "state" and (
                artifact.selection.state.model_dump(mode="json") == basis.get("state")
            )
        else:
            return False
        # A nonempty set of supporting reads is outside the no-DT policy.
        if artifact.selection.contexts:
            return False
        current = current or matches
    return current


def source_tools_exhausted(
    request: InferenceRequest, *, max_tool_rounds: int, max_tool_attempts: int,
    reuse_sop_without_dt: bool = False,
) -> bool:
    """Reconstruct bounded wire choice from the frozen plan and owned request."""
    if not request.allowed_tools:
        return False
    if len(request.messages) != 2 or request.messages[1].role != "user":
        raise ValueError("bounded source tools require the owned reasoning projection")
    material = strict_json_loads(request.messages[1].content)
    if not isinstance(material, dict) or material.get("projection_version") != OBSERVED_PROJECTION_VERSION:
        raise ValueError("bounded source tools require the owned reasoning projection")
    tool_rounds = material.get("tool_rounds")
    prior = material.get("prior_tool_results")
    if type(tool_rounds) is not int or tool_rounds < 0 or not isinstance(prior, list) or tool_rounds > len(prior):
        raise ValueError("bounded source tools require original tool counters")
    return (
        tool_rounds >= max_tool_rounds or len(prior) >= max_tool_attempts
        or (reuse_sop_without_dt and _has_current_terminal_sop_without_dt(request, material))
    )


def required_owned_sop_tools(
    request: InferenceRequest, *, max_tool_attempts: int,
) -> frozenset[str]:
    """Choose from demonstrably current source observations, not model output."""
    if not request.allowed_tools:
        return frozenset()
    if len(request.messages) != 2 or request.messages[1].role != "user":
        raise ValueError("mandatory SOP requires the owned reasoning projection")
    material = strict_json_loads(request.messages[1].content)
    if not isinstance(material, dict) or material.get("projection_version") != OBSERVED_PROJECTION_VERSION:
        raise ValueError("mandatory SOP requires the owned reasoning projection")
    observations, prior = material.get("source_observations"), material.get("prior_tool_results")
    resources = material.get("source_resources")
    if (not isinstance(observations, list) or not isinstance(prior, list)
            or not isinstance(resources, dict) or not isinstance(resources.get("dt"), list)):
        raise ValueError("mandatory SOP requires owned source inventory")
    if any(isinstance(item, dict) and item.get("operation") == "sop_evaluate" for item in observations):
        return frozenset()
    if len(prior) >= max_tool_attempts:
        return frozenset()  # Existing exhausted-budget choice is authoritative.
    sop = "source.sop.evaluate"
    if sop not in {tool.name for tool in request.allowed_tools}:
        raise ValueError("mandatory SOP is not allowed for this request")
    if len(prior) < max_tool_attempts - 1 and resources["dt"]:
        # Allow a useful DT read first, but reserve the last slot for SOP.
        return frozenset({sop, "source.dt.retrieve"})
    return frozenset({sop})


def reserved_b4_a3_sop_tools(
    request: InferenceRequest, *, max_tool_rounds: int, max_tool_attempts: int,
) -> frozenset[str]:
    """Preserve the final existing A3 tool opportunity for owned SOP, not a synthetic receipt."""
    if request.context.role != "sop_context_retrieval" or not request.allowed_tools:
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
        raise ValueError("B4 A3 SOP reservation requires owned source counters")
    if any(isinstance(item, dict) and item.get("operation") == "sop_evaluate" for item in observations):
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
    sop = "source.sop.evaluate"
    if (not isinstance(inventory, dict) or not inventory.get("sop")
            or sop not in {tool.name for tool in request.allowed_tools}):
        return frozenset()
    return frozenset({sop})


async def reasoning_request(
    config: ObservedNativeConfig, *, sources: Dev30ObservedSources,
    calls: OwnedObservedCalls, call_id: str, role: FrozenRole | None,
    round_index: int, tool_rounds: int,
) -> tuple[InferenceRequest, InferenceTraceScope]:
    """Read original current material; never evaluate a tool on the model's behalf."""
    calls.require_source_owner(sources)
    records = await sources.verify_basis(sources.basis, sources.evidence_sources)
    receipts = []
    original_observations = []
    findings = []
    owned_state_sop: list[EvaluationRefV2] = []
    delivered_state_sop: set[EvaluationRefV2] = set()
    raw_finding_handles = (
        role is None and _uses_raw_sop_reference_projection(config)
        and RAW_FINDING_HANDLES_MARKER in config.suite_id.split("-")
    )
    delivered_raw_sop: set[RawEvaluationRefV2] = set()
    suite = getattr(config, "suite_id", "")
    nested = suite.removesuffix(B3_SOP_HANDLES_SUFFIX).endswith(NESTED_CITATION_SUITE_SUFFIX)
    b3_handles = (suite.endswith(B3_SOP_HANDLES_SUFFIX) and config.configuration == "B3"
                  and role is not None and role.role_id == "planning"
                  and role.prompt.prompt_version == OBSERVED_PLANNING_FINISH_R11)
    handle_inventory: dict[str, JsonValue] = {}
    for receipt_id in sources.delivered_receipt_ids:
        receipt = await sources.verify_receipt(receipt_id)
        original_observations.append(receipt.observation)
        receipts.append(receipt.observation.model_dump(mode="json"))
        if raw_finding_handles and isinstance(receipt.observation.artifact, RawSopEvaluationV2):
            raw_reference = evaluation_reference_v2(receipt.observation.artifact)
            if not isinstance(raw_reference, RawEvaluationRefV2):
                raise ValueError("delivered B1 raw SOP artifact lacks its exact reference")
            delivered_raw_sop.add(raw_reference)
        if ((nested and config.configuration == "B2") or b3_handles) and isinstance(receipt.observation.artifact, SopEvaluationV2):
            delivered = evaluation_reference_v2(receipt.observation.artifact)
            if not isinstance(delivered, EvaluationRefV2):
                raise ValueError("B2 delivered SOP artifact lacks its State evaluation reference")
            delivered_state_sop.add(delivered)
    for reference in sources.evaluations:
        evaluation = await sources.verify_evaluation(reference)
        if not isinstance(evaluation, RawSopEvaluationV2 | SopEvaluationV2):
            raise TypeError("original source2 evaluation required")
        if nested and config.configuration == "B2":
            if (not isinstance(reference, EvaluationRefV2) or not isinstance(evaluation, SopEvaluationV2)
                    or reference not in delivered_state_sop or evaluation_reference_v2(evaluation) != reference):
                raise ValueError("B2 SOP reference lacks its exact verified delivered State artifact")
            if reference not in owned_state_sop:
                owned_state_sop.append(reference)
        if b3_handles and isinstance(reference, EvaluationRefV2) and isinstance(evaluation, SopEvaluationV2):
            if reference in delivered_state_sop and evaluation_reference_v2(evaluation) == reference:
                for step in evaluation.steps:
                    citation = {
                        "evaluation": reference.model_dump(mode="json"),
                        "step_ref": {
                            "sop_id": evaluation.selection.sop.sop_id,
                            "sop_data_version": evaluation.selection.sop.sop_data_version,
                            "step_id": step.step_id,
                        },
                    }
                    handle = sop_step_handle(call_id, citation)
                    if handle in handle_inventory and handle_inventory[handle] != citation:
                        raise ValueError("ambiguous owned B3 SOP step handle")
                    handle_inventory[handle] = citation
        if raw_finding_handles and (
            not isinstance(reference, RawEvaluationRefV2) or not isinstance(evaluation, RawSopEvaluationV2)
            or reference not in delivered_raw_sop or evaluation_reference_v2(evaluation) != reference
        ):
            raise ValueError("B1 raw finding lacks its independently verified delivered evaluation")
        for step in evaluation.steps:
            findings.extend(ObservedUnresolvedFinding(evaluation=reference, step_id=step.step_id,
                                                      finding=finding).model_dump(mode="json")
                            for finding in step.requirements
                            if finding.requirement_id in step.mandatory_unknown or finding.status == "conflicted")
    basis = sources.basis
    material: dict[str, JsonValue] = {
        "projection_version": OBSERVED_PROJECTION_VERSION,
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
        "output_schema": _planning_output_schema(),
    }
    if b3_handles:
        material[SOP_HANDLES_MATERIAL] = handle_inventory
        schema = _planning_output_schema()
        for owner in ("ObservedClaim", "ObservedAction"):
            schema["$defs"][owner]["properties"]["sop_refs"]["items"] = (
                {"type": "string", "enum": sorted(handle_inventory)} if handle_inventory else False
            )
        material["output_schema"] = schema
        material["b3_sop_step_handle_guidance"] = (
            "For claims and actions, sop_refs is an array of exact supplied short handle strings. "
            "Select the exact handle for the evaluation and step used; use [] if not relying on SOP. "
            "Do not put a citation object in sop_refs. source_findings still uses the supplied full evaluation objects."
        )
    if b3_handles and FINDING_HANDLES_MARKER in suite.split("-"):
        order = [source_finding_handle(call_id, index, row) for index, row in enumerate(findings)]
        if len(set(order)) != len(order):
            raise ValueError("ambiguous owned source finding handles")
        material[FINDING_HANDLES_MATERIAL] = {"required": order, "inventory": dict(zip(order, findings, strict=True))}
        material["source_findings"] = order
        shape = material["output_schema"]["properties"]["source_findings"]
        shape.update({"items": {"type": "string", "enum": order} if order else False,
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
    if isinstance(basis, BoundRawBasis):
        if role is not None or config.configuration != "B1":
            raise ValueError("raw reasoning cannot install a State role")
        material["raw_evidence"] = [dump_evidence(record) for record in records]
        wire_guidance = _b1_wire_guidance(config)
        if wire_guidance is not None:
            material["model_authored_wire_guidance"] = wire_guidance
        if _uses_raw_sop_reference_projection(config):
            material["output_schema"] = _planning_output_schema(raw_sop_references=True)
            # Static application guidance, not a source observation or State fact.
            material["raw_sop_reference_projection"] = {
                "version": B1_RAW_SOP_REFERENCE_PROJECTION_VERSION,
                "guidance": B1_RAW_SOP_REFERENCE_GUIDANCE.strip(),
            }
        if raw_finding_handles:
            order = [raw_finding_handle(call_id, i, row) for i, row in enumerate(findings)]
            if len(set(order)) != len(order):
                raise ValueError("ambiguous exact B1 raw finding handles")
            material[RAW_FINDING_HANDLES_MATERIAL] = {"required": order, "inventory": dict(zip(order, findings, strict=True))}
            material["source_findings"] = order
            material["output_schema"]["properties"]["source_findings"].update({
                "items": {"type": "string", "enum": order} if order else False,
                "minItems": len(order), "maxItems": len(order),
            })
            material["raw_finding_handle_guidance"] = (
                "For output source_findings copy the exact supplied ordered list of handles, not full "
                "objects. The inventory explains each authenticated finding; do not omit or change handles. "
                "This replaces only the wire form of source_findings, not basis or SOP citation objects."
            )
    else:
        state = await sources.verified_state(basis.state)
        document = dump_incident_state(state)
        material["state"] = ({key: document[key] for key in role.state_fields}
                             if role is not None else document)
        if (role is None and nested and config.configuration == "B2" and owned_state_sop
                and isinstance(config.configuration_specific, ObservedSingleConfiguration)
                and config.configuration_specific.prompt.prompt_version == OPENAI_STRICT_OUTPUT_AND_SOP_PROMPT):
            material["output_schema"] = _owned_state_sop_output_schema(tuple(owned_state_sop))
            material["state_sop_reference_projection"] = {
                "version": NESTED_CITATION_PROJECTION_VERSION,
                "guidance": (
                    "Copy each source_findings evaluation object whole from the supplied findings. "
                    "For SOP citations select the exact supplied owned evaluation object. "
                    "Do not combine individual fields from different reference objects."
                ),
            }
        if role is None and _uses_b2_canonical_evidence_projection(config):
            material["canonical_evidence_records"] = _canonical_state_evidence(state, records)
            material["canonical_evidence_projection_version"] = B2_CANONICAL_EVIDENCE_PROJECTION_VERSION
        if role is not None:
            atomic_claims = _b4_atomic_claims_projection(config, role)
            if atomic_claims is not None:
                material["b4_planning_claim_shape"] = atomic_claims
            claim_units = b4_claim_units_projection(config.configuration, config.suite_id, role.role_id)
            if claim_units is not None:
                material["b4_claim_evidence_units"] = claim_units
            summary_facts = b4_summary_facts_projection(config.configuration, config.suite_id, role.role_id)
            if summary_facts is not None:
                material["b4_assessment_summary_guidance"] = summary_facts
            if planning_evidence_handles_enabled(config.configuration, config.suite_id, role.role_id):
                material[PLANNING_EVIDENCE_HANDLES_FIELD] = planning_evidence_projection(sources.evidence_sources)
                material["output_schema"] = _planning_output_schema(evidence_handles=True)
            if reported_location_coverage_enabled(config.configuration, config.suite_id, role.role_id):
                allow_dt = any(tool.name == "source.dt.retrieve" for tool in role.allowed_tools)
                # Reserve existing final-planning and verifier model slots; this
                # never changes tool admission or issues a read for the model.
                spare = min(config.source_tool_attempt_limit - len(calls.tools),
                            source_tool_round_limit(config) - tool_rounds,
                            config.common_factors.resources.max_calls - len(calls.prefix) - 2)
                material[REPORTED_LOCATION_COVERAGE_FIELD] = build_reported_location_coverage(
                    records, tuple((item.resource_id, item.query) for item in sources.source_profile.digital_twin),
                    tuple(original_observations), dt_mode=config.dt_condition,
                    planning_lookup_slots=max(0, spare) if allow_dt and sources.evaluations else 0,
                )
            if (nested and config.configuration == "B3" and role.role_id == "planning"
                    and role.prompt.prompt_version == OBSERVED_PLANNING_FINISH_R11):
                material["planning_citation_shape"] = _b3_citation_shape()
            # Preserve the original fixed-role evidence projection alongside its
            # allowed State fields; both B3 and B4 receive identical role inputs.
            material["canonical_evidence_records"] = [dump_evidence(record) for record in records]
            material["role_id"] = role.role_id
            material["role_response_schema"] = ObservedRoleResponse.model_json_schema()
            if (config.configuration == "B4" and isinstance(config.configuration_specific, ObservedRoleConfiguration)
                    and b4_deferred_sop.enabled(config.suite_id)
                    and role.role_id in ("sop_context_retrieval", "planning")):
                capacity = min(
                    source_tool_round_limit(config),
                    config.configuration_specific.orchestration.max_rounds_per_role - 1,
                    config.source_tool_attempt_limit - len(calls.tools) + tool_rounds - 1,
                    config.common_factors.resources.max_calls - len(calls.prefix) + round_index - 4,
                ) if role.role_id == "sop_context_retrieval" else source_tool_round_limit(config)
                ids = b4_deferred_sop.eligible_resources(records, sources, capacity=capacity)
                if role.role_id == "planning":
                    delivered = {item.resource_id for item in original_observations if item.operation == "dt_retrieve"}
                    if not set(ids) <= delivered or sources.evaluations:
                        ids = ()
                scope = b4_deferred_sop.guidance(role.role_id, ids)
                if scope is not None:
                    material[b4_deferred_sop.FIELD] = scope
            echo = b4_role_basis_echo(config.configuration, config.suite_id, role.role_id, basis.state)
            if echo is not None:
                material["role_response_basis_echo"] = echo
            if role.prompt.prompt_version in {
                OBSERVED_ROLE_CONTRACT_R5, OBSERVED_PLANNING_FINISH_R7,
                OBSERVED_PLANNING_FINISH_R8, OBSERVED_PLANNING_FINISH_R9, OBSERVED_PLANNING_FINISH_R10,
                OBSERVED_PLANNING_FINISH_R11, OBSERVED_SOP_SELECTION_R11,
            }:
                material["allowed_state_operations"] = list(role.allowed_operations)
                if role.role_id != "planning":
                    del material["output_schema"]
            material["actor"] = {"kind": "agent", "actor_id": "agent-" + role.role_id,
                                 "role": role.role_id}
    resources = config.common_factors.resources
    if role is None:
        specific = config.configuration_specific
        if not isinstance(specific, ObservedSingleConfiguration):
            raise TypeError("single-agent reasoning requires its actual frozen instructions")
        prompt, instructions = specific.prompt, specific.instructions
        allowed = tuple(tool.declaration for tool in resources.tools)
    else:
        prompt, instructions, allowed = role.prompt, role.instructions, role.allowed_tools
    context = sources.context.model_copy(update={"role": role.role_id if role is not None else None})
    request = InferenceRequest(
        call_id=call_id, context=context, model=resources.model, settings=resources.settings,
        prompt=prompt, messages=(Message(role="system", content=instructions),
                                 Message(role="user", content=rfc8785.dumps(material).decode())),
        allowed_tools=allowed, timeout_ms=resources.timeout_ms,
    )
    if source_context_enabled():
        projected = reasoning_projected(request.messages[1].content)
        transport = config.common_factors.transport
        sop_evaluation_required = (
            config.configuration in ("B1", "B2")
            and isinstance(transport, ObservedResponsesTransport)
            and transport.single_agent_sop_policy == OPENAI_OWNED_SOP_CHOICE
            and bool(request.allowed_tools)
        )
        log_source_context("reasoning_request_built", {
            "evidence_records": source_presence(
                "required" if isinstance(basis, BoundRawBasis) else "indeterminate",
                len(records), projected["evidence_records"],
            ),
            "sop": source_presence(
                "indeterminate",
                sum(row.get("operation") in ("sop_evaluate", "sop_missing") for row in receipts),
                projected["sop"],
            ),
            "sop_evaluation": source_presence(
                "required" if sop_evaluation_required else "indeterminate",
                sum(row.get("operation") == "sop_evaluate" for row in receipts),
                projected["sop_evaluation"],
            ),
            "digital_twin": source_presence(
                "not_required" if config.dt_condition == "off" else "indeterminate",
                sum(row.get("operation") == "dt_retrieve" for row in receipts), projected["digital_twin"],
            ),
        }, count_basis="verified_records_and_current_receipts")
    reference = AvailableInput(status="available", reference=InputRef(
        input_id=call_id, representation="inference_request",
    ))
    trace_basis = (RawEvidenceBasis(kind="raw_evidence", state_version=None, input=reference)
                   if isinstance(basis, BoundRawBasis) else StateBasis(kind="incident_state", state=basis.state))
    scope = InferenceTraceScope(
        actor=AgentActor(kind="agent", agent_id="agent-" + role.role_id if role else "observed-single-agent",
                         role=RoleRef(role_id=role.role_id, role_version=role.version) if role else None),
        basis=trace_basis, request_input=reference, parent_action_id=None, retry_of_action_id=None,
    )
    return request, scope
