"""Synthetic trace inspection claims; no service execution or provenance implied."""

from copy import deepcopy
from typing import Any  # Heterogeneous wire fixtures intentionally include malformed values.

Doc = dict[str, Any]


def input_ref(representation: str, input_id: str | None = None) -> Doc:
    return {"input_id": input_id or representation, "representation": representation}


def available(representation: str, input_id: str | None = None) -> Doc:
    return {"status": "available", "reference": input_ref(representation, input_id)}


def unavailable(reason: str = "not-applicable") -> Doc:
    return {"status": "unavailable", "reason": reason}


def model_identity() -> Doc:
    return {
        "provider": "synthetic",
        "model_id": "synthetic-model",
        "revision": None,
        "revision_status": "unavailable",
    }


def request(call_id: str = "call-1") -> Doc:
    return {
        "status": "available",
        "call_id": call_id,
        "model": model_identity(),
        "prompt": {"prompt_id": "synthetic-prompt", "prompt_version": "r1"},
        "settings_version": "synthetic-settings-r1",
        "input": input_ref("inference_request", call_id),
        "allowed_tools": [],
    }


def state_binding(version: int = 0) -> Doc:
    return {
        "schema_id": "incident_state",
        "schema_version": "1.0.0",
        "run_id": "run-1",
        "incident_id": "incident-1",
        "state_version": version,
        "state_hash": {
            "value": str(version % 10) * 64,
            "hash_algorithm": "sha-256",
            "canonicalization_id": "plan04-jcs-rfc8785-v1",
        },
    }


def operation(kind: str, action_id: str = "action-1") -> Doc:
    operations: dict[str, Doc] = {
        "role_action": {
            "role": {"role_id": "planning", "role_version": "synthetic-r1"},
            "agent_id": "synthetic-agent",
        },
        "llm_call": {"request": request(action_id + "-call")},
        "tool_call": {
            "tool": {"name": "synthetic-read", "version": "1.0.0"},
            "input_contract": {"schema_id": "synthetic_input", "schema_version": "1.0.0"},
            "output_contract": {"schema_id": "synthetic_output", "schema_version": "1.0.0"},
            "arguments": available("tool_arguments"),
            "requesting_call_id": None,
            "request_ordinal": None,
            "policy": {
                "allowlist_id": "synthetic-allowlist",
                "allowlist_version": "r1",
                "permission_policy_id": "synthetic-policy",
                "permission_policy_version": "r1",
            },
        },
        "state_transition": {
            "operation": "evaluate_delta",
            "delta": {
                "schema_id": "state_delta",
                "schema_version": "1.0.0",
                "delta_id": "synthetic-delta",
                "transition_rules_version": "state-transition-r1",
            },
        },
        "validation": {
            "validator_id": "synthetic-validator",
            "validator_version": "r1",
            "candidate": input_ref("structured_output"),
        },
        "verification": {
            "verifier_id": "synthetic-verifier",
            "verifier_version": "r1",
            "candidate": input_ref("structured_output"),
        },
        "routing": {
            "policy_id": "synthetic-router",
            "policy_version": "r1",
            "decision_id": action_id,
        },
        "terminal_decision": {
            "candidate": input_ref("structured_output"),
            "validation_action_id": "validation-1",
            "verification_action_id": "verification-1",
        },
    }
    return {"kind": kind, **operations[kind]}


def result(op: Doc) -> Doc:
    measurement = {"availability": "unavailable", "value": None, "reason": "not-reported"}
    results: dict[str, Doc] = {
        "role_action": {"result_input": unavailable()},
        "llm_call": {
            "request_observation": deepcopy(op.get("request")),
            "inference": {
                "call_id": op.get("request", {}).get("call_id", "call-1"),
                "status": "completed",
                "requested_model": model_identity(),
                "resolved_model": model_identity(),
                "effective_settings": [],
                "adapter_invoked": True,
                "error_code": None,
                "usage": {
                    "input_tokens": {"availability": "reported", "value": 0, "reason": None},
                    "output_tokens": deepcopy(measurement),
                    "provider_latency_ms": deepcopy(measurement),
                },
            },
        },
        "tool_call": {"handler_invoked": True, "output": available("tool_result")},
        "state_transition": {"after": state_binding(1), "commitment": {"status": "not-committed"}},
        "validation": {"verdict": "valid", "finding_action_ids": []},
        "verification": {"verdict": "supported", "finding_action_ids": []},
        "routing": {
            "decision": "terminal_candidate",
            "reason_codes": ["policy_terminal"],
            "related_action_ids": [],
        },
        "terminal_decision": {
            "disposition": "proposal",
            "terminal_status": "handoff",
            "acceptance_action_id": None,
        },
    }
    return {"kind": op["kind"], "observation": "available", **results[op["kind"]]}


def events(
    kind: str = "llm_call",
    action_id: str = "action-1",
    *,
    parent: str | None = None,
    retry: str | None = None,
    status: str = "succeeded",
) -> list[Doc]:
    op = operation(kind, action_id)
    actor: Doc = {"kind": "component", "component_id": "synthetic-orchestrator"}
    if kind == "role_action":
        actor = {"kind": "agent", "agent_id": op["agent_id"], "role": deepcopy(op["role"])}
    basis: Doc = {
        "kind": "raw_evidence",
        "state_version": None,
        "input": available("raw_evidence_sequence"),
    }
    if kind == "state_transition":
        basis = {"kind": "incident_state", "state": state_binding()}
    common: Doc = {
        "run_id": "run-1",
        "trace_id": "trace-1",
        "incident_id": "incident-1",
        "config_id": "config-1",
        "action_id": action_id,
        "parent_action_id": parent,
        "retry_of_action_id": retry,
        "actor": actor,
        "basis": basis,
    }
    start = {
        **deepcopy(common),
        "event_id": action_id + "-start",
        "sequence": 0,
        "phase": "started",
        "recorded_at": "2026-10-24T00:00:01.000000Z",
        "details": {"operation": deepcopy(op), "source_links": []},
    }
    finish = {
        **deepcopy(common),
        "event_id": action_id + "-finish",
        "sequence": 1,
        "phase": "finished",
        "recorded_at": "2026-10-24T00:00:02.000000Z",
        "details": {
            "operation": deepcopy(op),
            "status": status,
            "duration_ms": 1000,
            "result": result(op),
            "diagnostics": [],
        },
    }
    if status != "succeeded":
        reasons = {
            "rejected": "rejected-before-result",
            "error": "operation-error",
            "timeout": "timeout",
            "cancelled": "cancelled",
        }
        codes = {
            "rejected": "POLICY_REJECTED",
            "error": "OPERATION_ERROR",
            "timeout": "TIMEOUT",
            "cancelled": "CANCELLED",
        }
        finish["details"]["result"] = {
            "kind": kind,
            "observation": "unavailable",
            "reason": reasons[status],
        }
        finish["details"]["diagnostics"] = [
            {"code": codes[status], "location": [], "exception_kind": None}
        ]
    return [start, finish]


def trace_doc(*event_groups: list[Doc], sealed: bool = True) -> Doc:
    ordered = [deepcopy(event) for group in event_groups for event in group]
    for index, event in enumerate(ordered):
        event["sequence"] = index
    return {
        "schema_id": "trace_record",
        "schema_version": "2.0.0",
        "run_id": "run-1",
        "trace_id": "trace-1",
        "incident_id": "incident-1",
        "config": {
            "schema_id": "experiment_config",
            "schema_version": "1.0.0",
            "config_id": "config-1",
            "config_hash": {"status": "unavailable", "value": None, "reason": "legacy-unavailable"},
        },
        "retry_of_run_id": None,
        "capture_status": "sealed" if sealed else "open",
        "limits": {
            "max_actions": 128,
            "max_events": 256,
            "max_total_bytes": 10000000,
            "max_event_bytes": 16384,
            "max_diagnostics_per_action": 8,
            "max_source_links_per_action": 16,
            "max_parent_depth": 8,
        },
        "events": ordered,
    }
