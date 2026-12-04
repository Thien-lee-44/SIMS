"""Synthetic evaluation inspection claims; no fact resolver or grant is supplied."""

import copy
import json
from dataclasses import asdict

from incident_state_test_data import initial_state
from sop_definition_test_data import Doc, synthetic_requirement_ref, synthetic_sop_document

from incident_platform.contracts.procedure_applicability import SOP_APPLIES, SOP_DOES_NOT_APPLY
from incident_platform.contracts.procedure_check_codes import (
    ALL_RESULT,
    ANY_RESULT,
    CONDITION_RESULT,
    CONFLICTED_FACT,
    KNOWN_EQUAL,
    KNOWN_NOT_EQUAL,
    KNOWN_VALUE,
    LITERAL_VALUE,
    MANDATORY_UNKNOWN,
    MISSING_FACT,
    NOT_RESULT,
    SOURCE_CONFLICT,
    SOURCE_EXPLICIT_UNKNOWN,
    UNKNOWN_FACT,
)
from incident_platform.contracts.reply_check_codes import STEP_NOT_PERMITTED
from incident_platform.evidence.model import EvidenceKind
from incident_platform.sop import hash_sop_definition, parse_sop_definition
from incident_platform.sop.evaluation_sources import SOP_TRUTH_FALSE, SOP_TRUTH_TRUE
from incident_platform.state import dump_incident_state, parse_incident_state
from incident_platform.state.binding import bind_incident_state

RUN_ID = initial_state().run_id


def sample_state_with_evidence() -> Doc:
    doc = dump_incident_state(initial_state())
    doc["evidence_refs"] = [
        {"run_id": RUN_ID, "evidence_id": "synthetic-evidence-a"},
        {"run_id": RUN_ID, "evidence_id": "synthetic-evidence-b"},
    ]
    return json.loads(json.dumps(doc))


def artifact_hash(hash_fields_id: str, digit: str = "1") -> Doc:
    return {
        "value": digit * 64,
        "hash_algorithm": "sha-256",
        "json_format": "rfc8785",
        "hash_fields": hash_fields_id,
    }


def dt_context_ref(suffix: str = "a") -> Doc:
    return {
        "schema_id": "dt_context",
        "context_id": f"synthetic-context-{suffix}",
        "artifact_hash": artifact_hash("context_record", "2"),
    }


def evidence_ref() -> Doc:
    return {
        "kind": "evidence_field",
        "run_id": RUN_ID,
        "evidence_id": "synthetic-evidence-a",
        "payload_path": ["samples", 0, "flag"],
        "value_encoding": "scalar",
    }


def context_ref(suffix: str = "a") -> Doc:
    return {
        "kind": "dt_attribute",
        "context": dt_context_ref(suffix),
        "entity_id": "synthetic-entity",
        "attribute_id": "synthetic-mode",
    }


def operator_source() -> Doc:
    return {
        "operator_decision_id": "synthetic-decision",
        "authority_id": "synthetic-authority",
        "policy_id": "synthetic-policy",
        "policy_version": "allow_operator_review",
    }


def known_binding(value: bool | str, refs: list[Doc]) -> Doc:
    return {
        "status": "known",
        "value": value,
        "source_refs": refs,
        "conflict_refs": [],
        "reason_code": KNOWN_VALUE,
        "reason": "Synthetic unverified claim.",
    }


def nonknown_binding(status: str, refs: list[Doc]) -> Doc:
    return {
        "status": status,
        "source_refs": refs,
        "conflict_refs": [],
        "reason_code": {
            "unknown": SOURCE_EXPLICIT_UNKNOWN,
            "missing": "SOURCE_MISSING",
            "conflicted": SOURCE_CONFLICT,
        }[status],
        "reason": "Synthetic unverified non-known claim.",
    }


def node(
    path: list[int],
    result: str,
    code: str,
    requirements: list[Doc],
    sources: list[Doc],
) -> Doc:
    return {
        "node_path": path,
        "result": result,
        "reason_code": code,
        "requirement_refs": requirements,
        "source_refs": sources,
        "reason": "Example result for the rule check.",
    }


def evaluation_document() -> Doc:
    definition = parse_sop_definition(synthetic_sop_document())
    req = synthetic_requirement_ref()
    doc = {
        "schema_id": "sop_evaluation",
        "evaluation_id": "synthetic-evaluation",
        "input": {
            "state": bind_incident_state(
                parse_incident_state(sample_state_with_evidence())
            ).model_dump(),
            "resolver_id": "synthetic-resolver",
            "source_rules": "check_reported_facts",
            "evidence_sources": [
                {
                    "schema_id": kind,
                    "run_id": RUN_ID,
                    "evidence_id": f"synthetic-evidence-{suffix}",
                }
                for kind, suffix in [(EvidenceKind.RECORD, "a"), (EvidenceKind.WITH_SOURCE, "b")]
            ],
            "sop_sources": [
                {
                    "schema_id": "sop_definition",
                    "sop_id": definition.sop_id,
                    "step_set": definition.step_set,
                    "artifact_hash": asdict(hash_sop_definition(definition)),
                }
            ],
            "map_refs": [],
            "dt_contexts": [],
            "operator_sources": [],
            "targets": [{"kind": "requirement", "requirement_ref": req}],
            "item_bindings": [],
        },
        "requirement_results": [
            {
                "requirement_ref": req,
                "binding": known_binding(False, [evidence_ref()]),
            }
        ],
        "step_results": [],
        "missing_item_links": [],
        "missing_item_proposals": [],
    }

    return json.loads(json.dumps(doc))


def step_evaluation_document(context_status: str = "unknown", authority: bool = True) -> Doc:
    doc = evaluation_document()
    inp = doc["input"]
    req_bool = synthetic_requirement_ref()
    req_enum = synthetic_requirement_ref("req-enum")
    req_auth = synthetic_requirement_ref("req-authority")
    step_ref = {key: req_bool[key] for key in ["sop_id", "step_set", "step_id"]}
    ev = evidence_ref()
    dt = context_ref()
    op = {"kind": "operator_grant", **operator_source()}
    inp["map_refs"] = [
        {
            "schema_id": "building_map",
            "map_id": "sample_building_map",
            "map_revision": "sample_locations",
            "artifact_hash": artifact_hash("building_map"),
        }
    ]
    inp["dt_contexts"] = [dt_context_ref()]
    inp["operator_sources"] = [operator_source()]
    inp["targets"] = [{"kind": "step", "step_ref": step_ref}]
    enum_refs = [dt]
    if context_status == "conflicted":
        inp["dt_contexts"].append(dt_context_ref("b"))
        enum_refs.append(context_ref("b"))
    enum_binding = (
        known_binding("alpha", enum_refs)
        if context_status == "known"
        else nonknown_binding(context_status, enum_refs)
    )
    doc["requirement_results"] = [
        {"requirement_ref": req_bool, "binding": known_binding(False, [ev])},
        {"requirement_ref": req_enum, "binding": enum_binding},
        {"requirement_ref": req_auth, "binding": known_binding(authority, [op])},
    ]
    enum_known = context_status == "known"
    enum_truth = SOP_TRUTH_TRUE if enum_known else "unknown"
    not_truth = SOP_TRUTH_FALSE if enum_known else "unknown"
    authority_truth = SOP_TRUTH_TRUE if authority else SOP_TRUTH_FALSE
    raw = authority_truth
    all_refs = [ev, *enum_refs, op]
    leaves = [
        node([], raw, ALL_RESULT, [req_bool, req_enum, req_auth], all_refs),
        node([0], SOP_TRUTH_TRUE, KNOWN_EQUAL, [req_bool], [ev]),
        node([1], SOP_TRUTH_TRUE, ANY_RESULT, [req_enum], enum_refs),
        node([1, 0], SOP_TRUTH_TRUE, LITERAL_VALUE, [], []),
        node([1, 1], not_truth, NOT_RESULT, [req_enum], enum_refs),
        node(
            [1, 1, 0],
            enum_truth,
            {
                "known": KNOWN_EQUAL,
                "unknown": UNKNOWN_FACT,
                "missing": MISSING_FACT,
                "conflicted": CONFLICTED_FACT,
            }[context_status],
            [req_enum],
            enum_refs,
        ),
        node(
            [2],
            authority_truth,
            KNOWN_EQUAL if authority else KNOWN_NOT_EQUAL,
            [req_auth],
            [op],
        ),
    ]
    binding_enum = {
        "kind": "proposed",
        "requirement_ref": req_enum,
        "missing_information_id": "synthetic-mi-enum",
    }
    binding_auth = {
        "kind": "proposed",
        "requirement_ref": req_auth,
        "missing_information_id": "synthetic-mi-authority",
    }
    inp["item_bindings"] = [binding_enum, binding_auth]
    guarded = not enum_known
    step_truth = "unknown" if guarded else authority_truth
    doc["step_results"] = [
        {
            "step_ref": step_ref,
            "predicate_results": leaves,
            "predicate_result": raw,
            "authority_results": [{"requirement_ref": req_auth, "result": authority_truth}],
            "mandatory_guard": [req_enum] if guarded else [],
            "applicability": "unknown"
            if guarded
            else (SOP_APPLIES if authority else SOP_DOES_NOT_APPLY),
            "reason_code": MANDATORY_UNKNOWN
            if guarded
            else ("APPLICABLE" if authority else "NOT_PERMITTED"),
            "reason": "Synthetic unverified step summary.",
            "transition_results": [
                {
                    "transition_id": transition,
                    "predicate_results": [
                        node([], SOP_TRUTH_TRUE, KNOWN_EQUAL, [req_bool], [ev])
                        if transition == "transition-b"
                        else node([], SOP_TRUTH_TRUE, LITERAL_VALUE, [], [])
                    ],
                    "predicate_result": SOP_TRUTH_TRUE,
                    "result": step_truth,
                    "reason_code": MANDATORY_UNKNOWN
                    if guarded
                    else (CONDITION_RESULT if authority else STEP_NOT_PERMITTED),
                    "reason": "Synthetic unverified transition claim.",
                }
                for transition in ["transition-b", "transition-a"]
            ],
        }
    ]
    if guarded:
        doc["missing_item_links"] = [copy.deepcopy(binding_enum)]
        declaration = synthetic_sop_document()["steps"][0]["requirements"][1]
        doc["missing_item_proposals"] = [
            {
                "requirement_ref": req_enum,
                "missing_information_id": binding_enum["missing_information_id"],
                "question": declaration["question"],
                "required_by": declaration["required_by"],
                "candidate_source_or_tool_ids": declaration["candidate_source_or_tool_ids"],
            }
        ]
    return json.loads(json.dumps(doc))
