"""Opt-in DEV8 source/variant validation; no gold or empirical model-quality claim."""

import dataclasses
import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.ingestion.api import ScenarioEvidenceApiSink
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)
from incident_platform.main import create_app
from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    coverage_matrix,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.development_release import (
    DEV2_R2,
    DEV8_ADDITIONS_R1,
    DEVELOPMENT_RELEASES,
    select_development_release,
)
from incident_platform.scenario.run import select_scenario_run
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.scenario.validate import main
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = ROOT / "scenarios"
HISTORY = load_seed_catalog(SCENARIOS)
DEV8 = select_development_release(HISTORY, release_id="dev8-r1")
SOURCE_BYTE_HASHES = {
    "equipment-cooling-degradation-01": "1aaf6d9e3087669954d8a3ea40e472c81844f29ab6fb294e55d2e5f66ef6f89c",
    "equipment-coupled-power-cooling-01": "fd74df68e5d869bd8e17c4e309f3226bc7fc36904bf8b266e4d0252768bcce96",
    "equipment-ups-power-01": "cc0af9318c77b58d599ac3a779c26eb519dd55323e36c03d3e808330b6db9523",
    "fire-corridor-smoke-01": "fb2719906277ffd98631f61c94e7f72f069c5c64dc622ac00062f649d66bbe13",
    "fire-multiarea-smoke-01": "c0476a9f7ea84e960999cb11ca36adf68136fc5bf3fe57fa6be0ed6cd53bd5c2",
    "fire-panel-smoke-01": "aad337f9a17f7cbe648d57636030097810c20fd073295bbc38cef5d39868850d",
}


def test_opt_in_release_preserves_original_two_base_selection() -> None:
    old = select_development_release(HISTORY, release_id="dev2-r2")
    assert tuple(seed.path for seed in old) == tuple(
        seed.path for seed in select_catalog_release(HISTORY, DEV2_R2)
    )
    assert len(old) == 2 and len(DEV8) == 8 and len(HISTORY) == 10
    assert sum(map(len, coverage_matrix(old).values())) == 12
    assert sum(map(len, coverage_matrix(DEV8).values())) == 48
    assert all(len(ids) == 4 for ids in coverage_matrix(DEV8).values())
    for family in ("fire_smoke", "equipment_utility"):
        assert Counter(
            seed.base.difficulty for seed in DEV8 if family in seed.base.incident_families
        ) == {"simple": 2, "medium": 1, "complex": 1}
    with pytest.raises(ReleaseSelectionError, match="RELEASE_SELECTION_REQUIRED"):
        coverage_matrix(HISTORY)
    with pytest.raises(TypeError):
        select_development_release(HISTORY)
    with pytest.raises(TypeError):
        DEVELOPMENT_RELEASES["dev8-r1"] = DEV2_R2


@pytest.mark.parametrize("release_id", ["latest", "dev8", "evaluation", ""])
def test_unknown_named_release_never_falls_back(release_id: str) -> None:
    with pytest.raises(ReleaseSelectionError, match="UNKNOWN_DEVELOPMENT_RELEASE"):
        select_development_release(HISTORY, release_id=release_id)


@pytest.mark.parametrize("case", ["missing", "evaluation", "legacy-schema"])
def test_release_rejects_missing_or_incompatible_source(tmp_path: Path, case: str) -> None:
    root = tmp_path / "scenarios"
    shutil.copytree(SCENARIOS, root)
    target = root / "fire/fire-panel-smoke-01/r1.json"
    if case == "missing":
        target.unlink()
    else:
        doc = json.loads(target.read_bytes())
        if case == "evaluation":
            doc["split"] = "evaluation"
        else:
            # Use a valid exact v1 source; release compatibility must still reject it.
            doc = json.loads((SCENARIOS / "fire/fire-smoke-room-01/r1.json").read_bytes())
            doc["scenario_id"] = "fire-panel-smoke-01"
        target.write_text(json.dumps(doc))
    with pytest.raises(ReleaseSelectionError):
        select_development_release(load_seed_catalog(root), release_id="dev8-r1")


def test_cli_selection_is_explicit_and_cannot_mix_modes(capsys: pytest.CaptureFixture[str]) -> None:
    for name, count in (("dev2-r2", 2), ("dev8-r1", 8)):
        assert main([str(SCENARIOS), "--development-release", name]) == 0
        assert len(json.loads(capsys.readouterr().out)["seeds"]) == count
    assert main([str(SCENARIOS), "--development-release", "latest"]) == 1
    capsys.readouterr()
    assert (
        main(
            [
                str(SCENARIOS),
                "--development-release",
                "dev8-r1",
                "--select",
                "fire-smoke-room-01=r1",
            ]
        )
        == 2
    )


@pytest.mark.parametrize("identity", DEV8_ADDITIONS_R1, ids=lambda identity: identity[0])
def test_sources_align_with_reviewed_dt_and_are_honestly_synthetic(
    identity: tuple[str, str],
) -> None:
    seed = HISTORY.find(*identity)
    assert seed is not None
    base = seed.base
    assert (
        sha256((SCENARIOS / seed.path).read_bytes()).hexdigest()
        == SOURCE_BYTE_HASHES[base.scenario_id]
    )
    assert len(base.events) == {"simple": 3, "medium": 4, "complex": 6}[base.difficulty]
    assert base.schema_version == "2.0.0" and base.split == "development"
    snapshot = load_dt_snapshot_json((ROOT / "digital_twin/seed/dev-campus/r1.json").read_bytes())
    entities = {e.entity_id for e in snapshot.entities}
    locations: dict[str, set[str]] = {}
    for relation in snapshot.relations:
        if relation.kind == "located_in":
            locations.setdefault(relation.from_entity_id, set()).add(relation.to_entity_id)
    evidence = tuple(e.evidence_input for e in base.events) + base.reserve_evidence
    for item in evidence:
        assert set(item.entity_refs) <= entities
        assert item.raw_ref.startswith(f"synthetic-dev:{base.scenario_id}/r1/")
        assert item.provenance[0].operation == "synthetic-dev-authoring"
        payload = item.payload
        assert payload["synthetic_development_fixture"] is True
        subject, location = payload["reported_entity_id"], payload["reported_location_id"]
        assert subject in entities and location in entities
        if subject in locations:
            assert location in locations[subject]
        assert not {
            "evidence_variant",
            "gold",
            "expected_decision",
            "review_status",
            "operator_grant",
        } & set(payload)
    assert (
        base.events[0].evidence_input.observed_offset_ms
        == base.events[1].evidence_input.observed_offset_ms
        == 0
    )
    for item in base.reserve_evidence:
        # Reports state observations, not expected conflict/age/relevance judgments.
        observation = str(item.payload["observation"])
        assert not any(
            phrase in observation
            for phrase in (
                "disagreement is unresolved",
                "does not establish current conditions",
                "contains no observation of the primary incident",
                "primary reported condition",
            )
        )


@pytest.mark.parametrize("identity", DEV8_ADDITIONS_R1, ids=lambda identity: identity[0])
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
def test_all_new_variants_are_deterministic_and_ingestion_is_oracle_free(
    identity: tuple[str, str], variant: str
) -> None:
    seed = HISTORY.find(*identity)
    assert seed is not None
    # Registered variant type, not a runtime substitute or modified generator.
    generated = generate_variant(seed.base, variant)
    assert generated == generate_variant(seed.base, variant)
    instance = generated.instance
    expected_delta = {
        "clean": 0,
        "missing": -1,
        "delayed": 0,
        "duplicate": 1,
        "conflicting": 1,
        "stale_irrelevant": 2,
    }
    assert len(instance.events) == len(seed.base.events) + expected_delta[variant]
    delivered = {event.evidence_input.evidence_id: event for event in instance.events}
    originals = {event.evidence_input.evidence_id: event for event in seed.base.events}
    for evidence_id in originals.keys() & delivered.keys():
        assert delivered[evidence_id].evidence_input == originals[evidence_id].evidence_input
    if variant == "duplicate":
        rule = seed.base.variants.duplicate.inject[0]
        original = delivered[rule.duplicates_evidence_id].evidence_input.model_dump()
        copied = delivered[rule.evidence_id].evidence_input.model_dump()
        original.pop("evidence_id")
        copied.pop("evidence_id")
        assert original == copied
    loaded = select_scenario_run(DEV8, *identity, variant)
    config = ReplayConfig(datetime(2026, 10, 25, tzinfo=UTC), "unpaced")
    submissions = build_submissions(loaded, config, "synthetic-dev8-test")
    assert len(submissions) == len(instance.events)
    assert not {"evidence_variant", "scenario_instance_id", "oracle", "difficulty", "split"} & {
        f.name for f in dataclasses.fields(submissions[0])
    }


@pytest.mark.parametrize("identity", DEV8_ADDITIONS_R1, ids=lambda identity: identity[0])
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
async def test_each_new_instance_replays_through_existing_ingestion_api(
    identity: tuple[str, str], variant: str
) -> None:
    store = InMemoryEvidenceCanonicalStore()
    app = create_app(EvidenceIngestionService(store), enable_scenario_ingestion=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        record = await run_scenario(
            DEV8,
            RunRequest(*identity, variant),
            ScenarioEvidenceApiSink(client, deadline_seconds=5),
            ReplayConfig(datetime(2026, 10, 25, tzinfo=UTC), "unpaced"),
            new_run_id=lambda: "synthetic-dev8-ingestion-test",
        )
    expected = generate_variant(HISTORY.find(*identity).base, variant).instance
    assert record.execution_status == "completed" and record.failure_class is None
    assert len(record.outcomes) == record.planned_event_count == len(expected.events)
    assert all(outcome.result.status == "accepted" for outcome in record.outcomes)
    assert len(store.accepted) == len(expected.events)
