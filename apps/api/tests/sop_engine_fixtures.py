"""Non-operational application-owned source adapters for deterministic engine tests."""

import copy
import json
from dataclasses import asdict

from sop_fixtures import Doc, synthetic_requirement_ref, synthetic_sop_document
from state_fixtures import initial_state

from incident_platform.sop import dump_sop_evaluation, hash_sop_definition, parse_sop_definition
from incident_platform.sop.evaluation import hash_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    EvaluationRef,
    EvidenceSourceRef,
    SopSourceRef,
)
from incident_platform.sop.model import RequirementRef
from incident_platform.state import dump_incident_state
from incident_platform.state.binding import StateBinding, bind_incident_state


def json_bytes(document: Doc) -> bytes:
    return json.dumps(document).encode()


class History:
    """A genuine explicit test-owned empty/populated canonical-history index."""

    def __init__(self, artifacts: tuple[SopEvaluation, ...] = ()) -> None:
        self.requirements: dict[RequirementRef, list[bytes]] = {}
        self.items: dict[str, list[bytes]] = {}
        self.evaluations: dict[str, bytes] = {}
        for artifact in artifacts:
            raw = json_bytes(dump_sop_evaluation(artifact))
            self.evaluations[artifact.evaluation_id] = raw
            for binding in artifact.input.item_bindings:
                self.requirements.setdefault(binding.requirement_ref, []).append(raw)
                self.items.setdefault(binding.missing_information_id, []).append(raw)

    def for_requirement(self, reference: RequirementRef) -> tuple[bytes, ...]:
        return tuple(self.requirements.get(reference, ()))

    def for_missing_id(self, missing_information_id: str) -> tuple[bytes, ...]:
        return tuple(self.items.get(missing_information_id, ()))

    def evaluation_json(self, reference: EvaluationRef) -> bytes | None:
        return self.evaluations.get(reference.evaluation_id)


class Sources:
    resolver_id = "synthetic-canonical-sources"
    resolver_rules_version = "synthetic-evidence-r1"

    def __init__(self, sop: Doc, records: list[Doc]) -> None:
        self.sops = {(sop["sop_id"], sop["sop_data_version"]): json_bytes(sop)}
        self.records = {(initial_state().run_id, r["evidence_id"]): json_bytes(r) for r in records}
        self.history = History()
        self.history_calls = 0
        self.evidence_calls: list[tuple[str, str]] = []

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self.sops.get((reference.sop_id, reference.sop_data_version))

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        self.evidence_calls.append((reference.run_id, reference.evidence_id))
        return self.records.get((reference.run_id, reference.evidence_id))

    def history_for(self, state: StateBinding) -> History:
        self.history_calls += 1
        return self.history


def evidence(
    payload: Doc, *, suffix: str = "a", source: str = "synthetic-a", version: str = "1.0.0"
) -> Doc:
    document = {
        "schema_id": "evidence_record",
        "schema_version": version,
        "evidence_id": f"synthetic-{suffix}",
        "source_id": source,
        "modality": "sensor",
        "payload": payload,
        "entity_refs": [],
        "observed_at": "2026-10-24T00:00:00.000000Z",
        "received_at": "2026-10-24T00:00:01.000000Z",
    }
    if version == "2.0.0":
        document.update(
            {
                "raw_ref": "synthetic:source",
                "provenance": [{"operation": "test", "producer": "synthetic"}],
                "derived_from_evidence_ids": [],
            }
        )
    return document


def definition(*, mandatory: bool = True, full: bool = False) -> Doc:
    document = synthetic_sop_document()
    if not full:
        step = document["steps"][0]
        step["requirements"] = [step["requirements"][0]]
        step["requirements"][0]["mandatory"] = mandatory
        step["applicability"] = {"op": "equals", "requirement_id": "req-boolean", "expected": True}
    return document


def setup(
    records: list[Doc] | None = None,
    *,
    sop: Doc | None = None,
    state: Doc | None = None,
) -> tuple[Sources, Doc, EvaluationInput]:
    records = records if records is not None else [evidence({"samples": [{"flag": True}]})]
    sop = sop if sop is not None else definition()
    state = copy.deepcopy(state) if state is not None else dump_incident_state(initial_state())
    state["evidence_refs"] = [
        {"run_id": state["run_id"], "evidence_id": r["evidence_id"]} for r in records
    ]
    source = Sources(sop, records)
    parsed = parse_sop_definition(sop)
    requirements = sop["steps"][0]["requirements"]
    inp = EvaluationInput.model_validate(
        {
            "state": bind_incident_state(state).model_dump(),
            "resolver_id": source.resolver_id,
            "resolver_rules_version": source.resolver_rules_version,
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
            "targets": [
                {
                    "kind": "step",
                    "step_ref": {
                        "sop_id": parsed.sop_id,
                        "sop_data_version": parsed.sop_data_version,
                        "step_id": "step-a",
                    },
                }
            ],
            "item_bindings": [
                {
                    "kind": "proposed",
                    "requirement_ref": synthetic_requirement_ref(r["requirement_id"]),
                    "missing_information_id": f"missing-{r['requirement_id']}",
                }
                for r in requirements
                if r["mandatory"]
            ],
        }
    )
    return source, state, inp


def prior_ref(evaluation: SopEvaluation) -> Doc:
    return {
        "schema_id": "sop_evaluation",
        "schema_version": "1.0.0",
        "evaluation_id": evaluation.evaluation_id,
        "artifact_hash": hash_sop_evaluation(evaluation).model_dump(),
    }


def existing_input(inp: EvaluationInput, evaluation: SopEvaluation, state: Doc) -> EvaluationInput:
    raw = inp.model_dump(mode="json")
    raw["state"] = bind_incident_state(state).model_dump()
    raw["item_bindings"][0].update({"kind": "existing", "prior_evaluation": prior_ref(evaluation)})
    return EvaluationInput.model_validate(raw)
