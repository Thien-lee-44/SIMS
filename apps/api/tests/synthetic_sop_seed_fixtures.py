"""Explicit synthetic DEV retained sources; no operator-grant implementation."""

import json
from dataclasses import asdict
from pathlib import Path

from sop_engine_fixtures import Sources, evidence
from sop_fixtures import Doc
from state_fixtures import initial_state
from test_digital_twin_context import _access
from test_sop_dt_adapter import Environment

from incident_platform.digital_twin.context import (
    parse_access_scope_projection,
    parse_context_query,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.sop import hash_sop_definition, parse_sop_definition
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state import dump_incident_state
from incident_platform.state.binding import bind_incident_state

ROOT = Path(__file__).resolve().parents[3]
FAMILIES = ("fire-smoke", "equipment-utility")
SEED = ROOT / "digital_twin/seed/dev-campus/r1.json"
ATTRIBUTES = ("synthetic_scope_primary", "synthetic_scope_secondary")


def document(family: str) -> Doc:
    return json.loads((ROOT / "sops/synthetic-dev" / family / "r1.json").read_bytes())


def prepare(family: str, step_id: str, mode: str) -> tuple[Sources, Doc, EvaluationInput]:
    sop = document(family)
    parsed = parse_sop_definition(sop)
    step = next(step for step in parsed.steps if step.step_id == step_id)
    requirement = step.requirements[0]
    records: list[Doc] = []
    if requirement.kind == "evidence" or mode == "untrusted-authority-report":
        key = requirement.requirement_id.removeprefix("req-")
        values: list[object] = {
            "true": [True],
            "false": [False],
            "missing": [],
            "unknown": [None],
            "conflicted": [True, False],
            "untrusted-authority-report": [True],
        }[mode]
        for index, value in enumerate(values):
            fact = (
                {"status": "unknown", "reason": "Synthetic observation unavailable."}
                if value is None
                else {"status": "known", "value": value}
            )
            record = evidence(
                {key: fact}, suffix=str(index), source=f"synthetic-dev-{family}-report"
            )
            record["entity_refs"] = [
                "bldg-a.fl-2.rm-201" if family == "fire-smoke" else "bldg-a.fl-3.ahu-3"
            ]
            records.append(record)
    state = dump_incident_state(initial_state())
    # These are separate synthetic runs, not the baseline helper's real scenario ID.
    state["run_id"] = f"synthetic-dev-sop-{family}-run"
    state["incident_id"] = f"synthetic-dev-sop-{family}-incident"
    state["hypotheses"] = []
    state["evidence_refs"] = [
        {"run_id": state["run_id"], "evidence_id": r["evidence_id"]} for r in records
    ]
    sources = Sources(sop, records)
    sources.records = {
        (state["run_id"], record["evidence_id"]): json.dumps(record).encode()
        for record in records
    }
    sources.sops[(parsed.sop_id, parsed.sop_data_version)] = (
        ROOT / "sops/synthetic-dev" / family / "r1.json"
    ).read_bytes()
    step_ref = {
        "sop_id": parsed.sop_id,
        "sop_data_version": parsed.sop_data_version,
        "step_id": step_id,
    }
    inp = EvaluationInput.model_validate(
        {
            "state": bind_incident_state(state),
            "resolver_id": sources.resolver_id,
            "resolver_rules_version": sources.resolver_rules_version,
            "evidence_sources": [
                {
                    "schema_id": "evidence_record",
                    "schema_version": r["schema_version"],
                    "run_id": state["run_id"],
                    "evidence_id": r["evidence_id"],
                }
                for r in records
            ],
            "sop_sources": [
                {
                    "schema_id": "sop_definition",
                    "schema_version": "1.0.0",
                    "sop_id": parsed.sop_id,
                    "sop_data_version": parsed.sop_data_version,
                    "artifact_hash": asdict(hash_sop_definition(parsed)),
                }
            ],
            "dt_snapshots": [],
            "dt_contexts": [],
            "operator_sources": [],
            "targets": [{"kind": "step", "step_ref": step_ref}],
            "item_bindings": [
                {
                    "kind": "proposed",
                    "requirement_ref": {
                        "kind": "sop_requirement",
                        **step_ref,
                        "requirement_id": requirement.requirement_id,
                    },
                    "missing_information_id": f"missing-{step_id}",
                }
            ],
        }
    )
    return sources, state, inp


def context_environment(
    family: str, mode: str, state: object, inp: EvaluationInput
) -> tuple[Environment, EvaluationInput]:
    snapshot: Doc = json.loads(SEED.read_bytes())
    entity_id = "bldg-a.fl-2.rm-201" if family == "fire-smoke" else "bldg-a.fl-3.ahu-3"
    if mode != "reviewed-seed":
        # Test-only observations have a distinct source identity, never seed/r1 authority.
        snapshot["dt_snapshot_id"] = "synthetic-sop-test-only"
        snapshot["dt_snapshot_version"] = f"{family}-{mode}-r1"
        for entity in snapshot["entities"]:
            entity["provenance"].append(
                {
                    "source_id": "synthetic-sop-test-only",
                    "source_revision": "r1",
                    "record_ref": "Derived test-only graph. Scope fields are synthetic observations, not operational permissions or modifications of the reviewed seed.",
                }
            )
            if entity["entity_id"] == entity_id:
                for index, attribute in enumerate(ATTRIBUTES):
                    if mode == "missing":
                        continue
                    value = (
                        "unverified"
                        if mode == "false" or (mode == "conflicted" and index == 1)
                        else "verified"
                    )
                    entity["attributes"][attribute] = (
                        {"status": "unknown", "reason": "Synthetic unavailable context."}
                        if mode == "unknown"
                        else {"status": "known", "value": value}
                    )
    env = Environment(snapshot)
    env.service = ContextService(
        sources=env.sources,
        policy=env.policy,
        clock=lambda: "2026-10-25T00:00:01Z",
        new_context_id=lambda: "synthetic-sop-context",
    )
    env.sources.retain_state(state)
    query = parse_context_query(
        {
            "query_id": "synthetic-sop-scope-query",
            "state": bind_incident_state(state),
            "snapshot": env.snapshot_ref,
            "kind": "relations",
            "target_entity_id": entity_id,
            "relation_types": ["connected_to"],
            "selected_attribute_ids": ATTRIBUTES,
            "max_depth": 1,
            "max_nodes": 100,
            "as_of": "2026-10-25T00:00:00Z",
            "freshness_policy": {
                "policy_id": "synthetic-sop-test-freshness",
                "policy_version": "r1",
                "max_age_ms": 1000,
            },
        }
    )
    projection = parse_access_scope_projection(
        {
            "bound_query": {
                name: getattr(query, name)
                for name in ("query_id", "state", "snapshot", "kind", "target_entity_id")
            },
            "permitted_entity_ids": [e.entity_id for e in env.snapshot.entities],
            "permitted_relation_ids": [r.relation_id for r in env.snapshot.relations],
            "permitted_relation_types": ["connected_to", "depends_on", "contains", "located_in"],
            "permitted_attribute_ids": ATTRIBUTES,
            "scope_complete": True,
        }
    )
    access = _access(
        projection, decision_id="synthetic-sop-read-decision", scope_id="synthetic-sop-read-scope"
    )
    env.policy.by_query[query.query_id] = access
    env.policy.recorded[access.identity.decision_id] = access
    reference = env.sources.retain(env.service.retrieve(query))
    return env, EvaluationInput.model_validate(
        {
            **inp.model_dump(mode="json"),
            "dt_snapshots": [env.snapshot_ref],
            "dt_contexts": [reference],
        }
    )
