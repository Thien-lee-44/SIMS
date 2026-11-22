"""Synthetic evaluation inspection claims; no fact resolver or grant is supplied."""

import copy
import json
from dataclasses import asdict

from sop_fixtures import Doc, synthetic_requirement_ref, synthetic_sop_document
from state_fixtures import initial_state

from incident_platform.sop import hash_sop_definition, parse_sop_definition
from incident_platform.state import dump_incident_state, parse_incident_state
from incident_platform.state.binding import bind_incident_state

RUN_ID = initial_state().run_id


def fixture_state_document() -> Doc:
    doc = dump_incident_state(initial_state())
    doc["evidence_refs"] = [
        {"run_id": RUN_ID, "evidence_id": "synthetic-evidence-a"},
        {"run_id": RUN_ID, "evidence_id": "synthetic-evidence-b"},
    ]
    return json.loads(json.dumps(doc))


def artifact_hash(projection: str, digit: str = "1") -> Doc:
    return {
        "value": digit * 64,
        "hash_algorithm": "sha-256",
        "canonicalization_id": "plan04-jcs-rfc8785-v1",
        "projection_id": projection,
    }


def dt_context_ref(suffix: str = "a") -> Doc:
    return {
        "schema_id": "dt_context",
        "schema_version": "1.0.0",
        "context_id": f"synthetic-context-{suffix}",
        "artifact_hash": artifact_hash("dt-context-document-r1", "2"),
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
        "policy_version": "r1",
    }


def known_binding(value: bool | str, refs: list[Doc]) -> Doc:
    return {
        "status": "known",
        "value": value,
        "source_refs": refs,
        "conflict_refs": [],
        "reason_code": "KNOWN_VALUE",
        "reason": "Synthetic unverified claim.",
    }


def nonknown_binding(status: str, refs: list[Doc]) -> Doc:
    return {
        "status": status,
        "source_refs": refs,
        "conflict_refs": [],
        "reason_code": {
            "unknown": "SOURCE_EXPLICIT_UNKNOWN",
            "missing": "SOURCE_MISSING",
            "conflicted": "SOURCE_CONFLICT",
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
        "reason": "Synthetic diagnostic, not a verified source conclusion.",
    }


def evaluation_document() -> Doc:
    definition = parse_sop_definition(synthetic_sop_document())
    req = synthetic_requirement_ref()
    doc = {
        "schema_id": "sop_evaluation",
        "schema_version": "1.0.0",
        "evaluation_id": "synthetic-evaluation",
        "evaluator_rules_version": "sop-applicability-r1",
        "input": {
            "state": bind_incident_state(
                parse_incident_state(fixture_state_document())
            ).model_dump(),
            "resolver_id": "synthetic-resolver",
            "resolver_rules_version": "r1",
            "evidence_sources": [
                {
                    "schema_id": "evidence_record",
                    "schema_version": version,
                    "run_id": RUN_ID,
                    "evidence_id": f"synthetic-evidence-{suffix}",
                }
                for version, suffix in [("1.0.0", "a"), ("2.0.0", "b")]
            ],
            "sop_sources": [
                {
                    "schema_id": "sop_definition",
                    "schema_version": "1.0.0",
                    "sop_id": definition.sop_id,
                    "sop_data_version": definition.sop_data_version,
                    "artifact_hash": asdict(hash_sop_definition(definition)),
                }
            ],
            "dt_snapshots": [],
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
    step_ref = {key: req_bool[key] for key in ["sop_id", "sop_data_version", "step_id"]}
    ev = evidence_ref()
    dt = context_ref()
    op = {"kind": "operator_grant", **operator_source()}
    inp["dt_snapshots"] = [
        {
            "schema_id": "dt_snapshot",
            "schema_version": "1.0.0",
            "dt_snapshot_id": "synthetic-snapshot",
            "dt_snapshot_version": "r1",
            "artifact_hash": artifact_hash("dt-snapshot-document-r1"),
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
    enum_truth = "true" if enum_known else "unknown"
    not_truth = "false" if enum_known else "unknown"
    authority_truth = "true" if authority else "false"
    raw = authority_truth
    all_refs = [ev, *enum_refs, op]
    leaves = [
        node([], raw, "ALL_RESULT", [req_bool, req_enum, req_auth], all_refs),
        node([0], "true", "KNOWN_EQUAL", [req_bool], [ev]),
        node([1], "true", "ANY_RESULT", [req_enum], enum_refs),
        node([1, 0], "true", "LITERAL_VALUE", [], []),
        node([1, 1], not_truth, "NOT_RESULT", [req_enum], enum_refs),
        node(
            [1, 1, 0],
            enum_truth,
            {
                "known": "KNOWN_EQUAL",
                "unknown": "UNKNOWN_FACT",
                "missing": "MISSING_FACT",
                "conflicted": "CONFLICTED_FACT",
            }[context_status],
            [req_enum],
            enum_refs,
        ),
        node(
            [2],
            authority_truth,
            "KNOWN_EQUAL" if authority else "KNOWN_NOT_EQUAL",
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
            else ("applicable" if authority else "not_applicable"),
            "reason_code": "MANDATORY_UNKNOWN"
            if guarded
            else ("APPLICABLE" if authority else "NOT_PERMITTED"),
            "reason": "Synthetic unverified step summary.",
            "transition_results": [
                {
                    "transition_id": transition,
                    "predicate_results": [
                        node([], "true", "KNOWN_EQUAL", [req_bool], [ev])
                        if transition == "transition-b"
                        else node([], "true", "LITERAL_VALUE", [], [])
                    ],
                    "predicate_result": "true",
                    "result": step_truth,
                    "reason_code": "MANDATORY_UNKNOWN"
                    if guarded
                    else ("CONDITION_RESULT" if authority else "STEP_NOT_PERMITTED"),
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
