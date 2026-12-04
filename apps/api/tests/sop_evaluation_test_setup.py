"""Provide source readers for operating procedure tests."""

import copy
import json
from dataclasses import asdict

from incident_state_test_data import initial_state
from sop_definition_test_data import Doc, synthetic_requirement_ref, synthetic_sop_document

from incident_platform.evidence.model import EvidenceKind
from incident_platform.sop import dump_sop_evaluation, hash_sop_definition, parse_sop_definition
from incident_platform.sop.definition_model import RequirementRef
from incident_platform.sop.evaluation import hash_sop_evaluation
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    EvaluationRef,
    EvidenceSourceRef,
    SopSourceRef,
)
from incident_platform.state import dump_incident_state
from incident_platform.state.binding import StateBinding, bind_incident_state


def json_bytes(document: Doc) -> bytes:
    return json.dumps(document).encode()


class History:
    """Store the procedure evaluations supplied by the test."""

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
    resolver_id = "sample_registered_sources"
    source_rules = "check_saved_evidence"

    def __init__(self, sop: Doc, records: list[Doc]) -> None:
        self.sops = {(sop["sop_id"], sop["step_set"]): json_bytes(sop)}
        self.records = {(initial_state().run_id, r["evidence_id"]): json_bytes(r) for r in records}
        self.history = History()
        self.history_calls = 0
        self.evidence_calls: list[tuple[str, str]] = []

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self.sops.get((reference.sop_id, reference.step_set))

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        self.evidence_calls.append((reference.run_id, reference.evidence_id))
        return self.records.get((reference.run_id, reference.evidence_id))

    def history_for(self, state: StateBinding) -> History:
        self.history_calls += 1
        return self.history


def evidence(
    payload: Doc, *, suffix: str = "a", source: str = "synthetic-a", kind: EvidenceKind = EvidenceKind.RECORD
) -> Doc:
    document = {
        "schema_id": kind,
        "evidence_id": f"synthetic-{suffix}",
        "source_id": source,
        "modality": "sensor",
        "payload": payload,
        "entity_refs": [],
        "observed_at": "2026-10-24T00:00:00.000000Z",
        "received_at": "2026-10-24T00:00:01.000000Z",
    }
    if kind is EvidenceKind.WITH_SOURCE:
        document.update(
            {
                "raw_ref": "synthetic:source",
                "processing_steps": [{"operation": "test", "producer": "synthetic"}],
                "parent_evidence_ids": [],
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
            "source_rules": source.source_rules,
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
            "targets": [
                {
                    "kind": "step",
                    "step_ref": {
                        "sop_id": parsed.sop_id,
                        "step_set": parsed.step_set,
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
        "evaluation_id": evaluation.evaluation_id,
        "artifact_hash": hash_sop_evaluation(evaluation).model_dump(),
    }


def existing_input(inp: EvaluationInput, evaluation: SopEvaluation, state: Doc) -> EvaluationInput:
    raw = inp.model_dump(mode="json")
    raw["state"] = bind_incident_state(state).model_dump()
    raw["item_bindings"][0].update({"kind": "existing", "prior_evaluation": prior_ref(evaluation)})
    return EvaluationInput.model_validate(raw)
