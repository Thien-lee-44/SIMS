"""DEV30 scheduling guards; synthetic SOP1 references do not admit SOP2 execution.

These tests deliberately exercise only planning and the pre-owner rejection path.
Actual original owner execution remains covered by the native B4 composition tests.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from test_b4_workflow_installation import scenario_installation

from incident_platform.agents.router import StateV1RoutingDeriver
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments import dev30_b4
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.dev30_b4 import (
    Dev30B4AttemptIds,
    Dev30B4Cell,
    execute_dev30_b4_cell,
    freeze_dev30_b4_batch,
    publish_dev30_b4_cell,
)
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.experiments.identities import hash_event_sequence

_REPO = Path(__file__).resolve().parents[3]


def selected(monkeypatch, repetitions=(1,)):
    native, environment, adapter, _store, storage = scenario_installation(monkeypatch)
    references = []
    for repetition in repetitions:
        for index, case in enumerate(load_dev30_catalog(_REPO)):
            scenario = case.scenario
            document = native.reference_b3.model_dump(mode="json")
            document.update(config_id=f"dev30-fixture-b3-{repetition}-{index}",
                            batch_id="dev30-without-dt", repetition_index=repetition)
            document["scenario"] = {
                **{name: getattr(scenario, name) for name in (
                    "scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant",
                )},
                "event_sequence_identity": hash_event_sequence(scenario).model_dump(mode="json"),
            }
            parsed = ExperimentConfigV6.model_validate(document)
            references.append(ExperimentConfigV6.model_validate(parsed.model_copy(update={
                "config_hash": config_hash_v6(parsed),
                "shared_factors_fingerprint": shared_hash_v6(parsed),
            })))
    arguments = dict(
        condition="off", batch_id="dev30-without-dt", repetitions=repetitions,
        references=tuple(references), workflow_profile_for=lambda _: native.workflow_profile,
        config_id_for=lambda reference: "b4-" + reference.config_id,
    )
    return arguments, environment, adapter, storage


def test_freeze_keeps_all_original_references_in_case_repetition_order(monkeypatch):
    arguments, _environment, _adapter, _storage = selected(monkeypatch, (1, 2))
    batch = freeze_dev30_b4_batch(_REPO, **arguments)
    assert len(batch.cells) == 60
    assert tuple(cell.config.reference_b3 for cell in batch.cells) == arguments["references"]
    assert tuple(cell.case.case_id for cell in batch.cells[:30]) == tuple(
        case.case_id for case in load_dev30_catalog(_REPO)
    )


@pytest.mark.parametrize("change, message", [
    ("missing", "all 30"), ("duplicate", "duplicate"),
    ("batch", "same condition batch"), ("condition", "DT condition"),
    ("repetition", "distinct positive"), ("config_ids", "identities must be distinct"),
])
def test_freeze_rejects_incomplete_or_cross_condition_reference_plan(monkeypatch, change, message):
    arguments, _environment, _adapter, _storage = selected(monkeypatch)
    references = arguments["references"]
    if change == "missing":
        arguments["references"] = references[:-1]
    elif change == "duplicate":
        arguments["references"] = references[:-1] + (references[0],)
    elif change == "batch":
        arguments["batch_id"] = "different-condition-batch"
    elif change == "condition":
        arguments["condition"] = "on"
    elif change == "repetition":
        arguments["repetitions"] = (True,)
    else:
        arguments["config_id_for"] = lambda _: "same-b4-config"
    with pytest.raises(ValueError, match=message):
        freeze_dev30_b4_batch(_REPO, **arguments)


def test_cell_rejects_different_original_case_before_execution(monkeypatch):
    arguments, _environment, _adapter, _storage = selected(monkeypatch)
    batch = freeze_dev30_b4_batch(_REPO, **arguments)
    with pytest.raises(ValueError, match="selected DEV30 case"):
        Dev30B4Cell(batch.condition, batch.cells[1].case, batch.cells[0].config)


def test_attempt_identity_never_reuses_b3_incident():
    with pytest.raises(ValueError, match="must not reuse"):
        Dev30B4AttemptIds("run", "incident", "parent", "ingestion", "workflow", "incident")


async def test_legacy_source_installation_cannot_bypass_sop2_gate_with_matching_scenario(monkeypatch):
    arguments, environment, adapter, storage = selected(monkeypatch)
    cell = freeze_dev30_b4_batch(_REPO, **arguments).cells[0]
    ids = Dev30B4AttemptIds("run-b4", "incident-b4", "parent-b4", "ingestion-b4",
                           "workflow-b4", "incident-b3")
    before = dict(storage.rows)
    monkeypatch.setattr(dev30_b4, "benchmark_source", lambda *_: cell.case.scenario)
    monkeypatch.setattr(dev30_b4, "b4_bridge_factory", lambda *_args, **_kwargs:
                        pytest.fail("unsupported SOP2 installation reached original owner"))
    sources = bind_dev30_sources(_REPO, cell.case.case_id, cell.condition)
    with pytest.raises(RawSourceError) as caught:
        await execute_dev30_b4_cell(cell, environment, ids=ids, sources=sources,
                                   deriver=StateV1RoutingDeriver())
    assert caught.value.code == "DEV30_NATIVE_SOURCE_V2_UNSUPPORTED"
    assert storage.rows == before and not adapter.received


def test_archive_retains_gated_unexecuted_slot_without_fabricated_run(monkeypatch, tmp_path):
    arguments, _environment, adapter, _storage = selected(monkeypatch)
    cell = freeze_dev30_b4_batch(_REPO, **arguments).cells[0]
    manifest = publish_dev30_b4_cell(tmp_path / "b4-missing", cell,
                                    planned_run_ids=("planned-b4",), attempts=())
    assert manifest.retained_run_ids == ()
    assert manifest.missing_or_unexecuted == ("planned-b4",)
    assert not adapter.received


def test_cell_rejects_relabeling_dt_condition(monkeypatch):
    arguments, _environment, _adapter, _storage = selected(monkeypatch)
    cell = freeze_dev30_b4_batch(_REPO, **arguments).cells[0]
    with pytest.raises(ValueError, match="DT condition"):
        replace(cell, condition="on")
