"""Sample sources with fixed access for the test."""

import json
from dataclasses import asdict
from pathlib import Path

from incident_state_test_data import initial_state
from sop_definition_test_data import Doc
from sop_evaluation_test_setup import Sources, evidence
from test_digital_twin_context import _access
from test_sop_use_of_digital_twin import Environment

from incident_platform.digital_twin.context import (
    parse_access_scope_hash_input,
    parse_context_query,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.sop import hash_sop_definition, parse_sop_definition
from incident_platform.sop.definition_model import EvidenceFieldSourceSpec
from incident_platform.sop.evaluation_sources import (
    SOP_TRUTH_FALSE,
    SOP_TRUTH_TRUE,
    EvaluationInput,
)
from incident_platform.state import dump_incident_state
from incident_platform.state.binding import bind_incident_state

ROOT = Path(__file__).resolve().parents[3]
FAMILIES = ("fire_smoke", "equipment_utility")
SEED = ROOT / "digital_twin/seed/campus_buildings.json"
ATTRIBUTES = ("synthetic_scope_primary", "synthetic_scope_secondary")


def document(family: str) -> Doc:
    return json.loads((ROOT / "sops/sample_procedures" / family / "review_steps.json").read_bytes())


def prepare(family: str, step_id: str, mode: str) -> tuple[Sources, Doc, EvaluationInput]:
    sop = document(family)
    parsed = parse_sop_definition(sop)
    step = next(step for step in parsed.steps if step.step_id == step_id)
    requirement = step.requirements[0]
    records: list[Doc] = []
    if requirement.kind == "evidence" or mode == "untrusted-authority-report":
        source = next(
            (spec for spec in requirement.source_specs if isinstance(spec, EvidenceFieldSourceSpec)),
            None,
        )
        source_id = source.source_id if source else "unverified_report"
        path = source.payload_path if source else (requirement.requirement_id,)
        values: list[object] = {
            SOP_TRUTH_TRUE: [True],
            SOP_TRUTH_FALSE: [False],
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
            payload: Doc = fact
            for key in reversed(path):
                payload = {key: payload}
            record = evidence(payload, suffix=str(index), source=source_id)
            record["entity_refs"] = [
                "bldg-a.fl-2.rm-201" if family == "fire_smoke" else "bldg-a.fl-3.ahu-3"
            ]
            records.append(record)
    state = dump_incident_state(initial_state())
    run_name = family.replace("-", "_")
    state["run_id"] = f"{run_name}_procedure_run"
    state["incident_id"] = f"{run_name}_incident"
    state["hypotheses"] = []
    state["evidence_refs"] = [
        {"run_id": state["run_id"], "evidence_id": r["evidence_id"]} for r in records
    ]
    sources = Sources(sop, records)
    sources.records = {
        (state["run_id"], record["evidence_id"]): json.dumps(record).encode()
        for record in records
    }
    sources.sops[(parsed.sop_id, parsed.step_set)] = (
        ROOT / "sops/sample_procedures" / family / "review_steps.json"
    ).read_bytes()
    step_ref = {
        "sop_id": parsed.sop_id,
        "step_set": parsed.step_set,
        "step_id": step_id,
    }
    inp = EvaluationInput.model_validate(
        {
            "state": bind_incident_state(state),
            "resolver_id": sources.resolver_id,
            "source_rules": sources.source_rules,
            "evidence_sources": [
                {
                    "schema_id": r["schema_id"],
                    "run_id": state["run_id"],
                    "evidence_id": r["evidence_id"],
                }
                for r in records
            ],
            "sop_sources": [
                {
                    "schema_id": "sop_definition",
                    "sop_id": parsed.sop_id,
                    "step_set": parsed.step_set,
                    "artifact_hash": asdict(hash_sop_definition(parsed)),
                }
            ],
            "map_refs": [],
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
    building_map: Doc = json.loads(SEED.read_bytes())
    entity_id = "bldg-a.fl-2.rm-201" if family == "fire_smoke" else "bldg-a.fl-3.ahu-3"
    if mode != "reviewed-seed":
        # Use a new map name for the added readings.
        building_map["map_id"] = "sample_procedure_map"
        building_map["map_revision"] = f"{family}_{mode}".replace("-", "_")
        for entity in building_map["entities"]:
            entity["sources"].append(
                {
                    "source_id": "sample_procedure_map",
                    "source_revision": "sample_readings",
                    "record_ref": "Sample readings for the procedure checks.",
                }
            )
            if entity["entity_id"] == entity_id:
                for index, attribute in enumerate(ATTRIBUTES):
                    if mode == "missing":
                        continue
                    value = (
                        "unverified"
                        if mode == SOP_TRUTH_FALSE or (mode == "conflicted" and index == 1)
                        else "verified"
                    )
                    entity["attributes"][attribute] = (
                        {"status": "unknown", "reason": "Synthetic unavailable context."}
                        if mode == "unknown"
                        else {"status": "known", "value": value}
                    )
    env = Environment(building_map)
    env.service = ContextService(
        sources=env.sources,
        policy=env.policy,
        clock=lambda: "2026-10-25T00:00:01Z",
        new_context_id=lambda: "synthetic-sop-context",
    )
    env.sources.record_state(state)
    query = parse_context_query(
        {
            "query_id": "synthetic-sop-scope-query",
            "state": bind_incident_state(state),
            "map_ref": env.building_map_ref,
            "kind": "relations",
            "target_entity_id": entity_id,
            "relation_types": ["connected_to"],
            "selected_attribute_ids": ATTRIBUTES,
            "max_depth": 1,
            "max_nodes": 100,
            "as_of": "2026-10-25T00:00:00Z",
            "map_age_limit": {
                "policy_id": "map_age_for_procedure",
                "max_age_ms": 1000,
            },
        }
    )
    access_fields = parse_access_scope_hash_input(
        {
            "allowed_query": {
                name: getattr(query, name)
                for name in ("query_id", "state", "map_ref", "kind", "target_entity_id")
            },
            "permitted_entity_ids": [e.entity_id for e in env.building_map.entities],
            "permitted_relation_ids": [r.relation_id for r in env.building_map.relations],
            "permitted_relation_types": ["connected_to", "depends_on", "contains", "located_in"],
            "permitted_attribute_ids": ATTRIBUTES,
            "scope_complete": True,
        }
    )
    access = _access(
        access_fields, decision_id="synthetic-sop-read-decision", scope_id="synthetic-sop-read-scope"
    )
    env.policy.by_query[query.query_id] = access
    env.policy.recorded[access.identity.decision_id] = access
    reference = env.sources.save_context(env.service.retrieve(query))
    return env, EvaluationInput.model_validate(
        {
            **inp.model_dump(mode="json"),
            "map_refs": [env.building_map_ref],
            "dt_contexts": [reference],
        }
    )
