"""Synthetic DEV content checks and actual local timing mechanics, not content approval."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.evaluation.dt_seed_benchmark import (
    P95_LIMIT_NS,
    QueryTiming,
    SeedBenchmark,
    _load_average,
    benchmark_seed,
    load_seed_benchmark,
    load_seed_query_fixtures,
    main,
    nearest_rank_p95,
    validate_fixture_sources,
)

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "digital_twin/seed/dev-campus/r1.json"
FIXTURES = ROOT / "digital_twin/fixtures/dev-campus-r1.json"
RAW = SOURCE.read_bytes()
FIXTURE_RAW = FIXTURES.read_bytes()


def test_seed_size_provenance_and_existing_scenario_refs() -> None:
    assert (
        sha256(RAW).hexdigest()
        == "a7c1d1db03db1da33574b55d6bc98ba1612a1be3d7f0d8c884914a9e3314155c"
    )
    assert (
        sha256(FIXTURE_RAW).hexdigest()
        == "1032e8d07bc920f504961ca97773d1afbf486950b2785a0591f46e96c1181cac"
    )
    snapshot = load_dt_snapshot_json(RAW)
    counts = Counter(entity.kind for entity in snapshot.entities)
    assert counts["building"] >= 1 and counts["area"] >= 3 and counts["room"] >= 20
    assert counts["asset"] >= 30
    assert all(entity.provenance for entity in snapshot.entities)
    identities = {entity.entity_id for entity in snapshot.entities}
    refs = set()
    for path in (ROOT / "scenarios").glob("*/*/r2.json"):
        source = json.loads(path.read_bytes())
        evidence = [event["evidence_input"] for event in source["events"]] + source[
            "reserve_evidence"
        ]
        refs.update(identity for item in evidence for identity in item["entity_refs"])
    assert refs - identities == {"bldg-b.fl-1.lobby"}
    fixtures = load_seed_query_fixtures(FIXTURE_RAW)
    assert fixtures.snapshot_sha256 == sha256(RAW).hexdigest()
    assert {case.query.kind for case in fixtures.cases} == {
        "location",
        "parents",
        "dependencies",
        "relations",
    }
    assert validate_fixture_sources(RAW, fixtures) == snapshot


@pytest.mark.parametrize("target", ["fixtures", "benchmark"])
@pytest.mark.parametrize("raw", [b"[]", b"{}", b'{"schema_id":"other","schema_version":"1.0.0"}'])
def test_exact_artifact_envelope(target: str, raw: bytes) -> None:
    reader = load_seed_query_fixtures if target == "fixtures" else load_seed_benchmark
    with pytest.raises((TypeError, ValueError, EnvelopeError)):
        reader(raw)


def test_fixture_source_mutations_fail_closed() -> None:
    original = load_seed_query_fixtures(FIXTURE_RAW)
    with pytest.raises(ValueError, match="bytes differ"):
        validate_fixture_sources(RAW + b"\n", original)
    doc = json.loads(FIXTURE_RAW)
    doc["cases"][0]["query"]["snapshot"]["value"] = "0" * 64
    with pytest.raises(ValueError, match="identity differs"):
        validate_fixture_sources(RAW, load_seed_query_fixtures(json.dumps(doc).encode()))
    doc = json.loads(FIXTURE_RAW)
    doc["cases"][0]["hidden_entity_ids"] = ["not-authored"]
    with pytest.raises(ValueError, match="unknown source"):
        validate_fixture_sources(RAW, load_seed_query_fixtures(json.dumps(doc).encode()))
    doc = json.loads(FIXTURE_RAW)
    doc["cases"][0]["expected"]["entity_ids"] = ["wrong"]
    with pytest.raises(ValueError, match="fixture mismatch"):
        validate_fixture_sources(RAW, load_seed_query_fixtures(json.dumps(doc).encode()))


@pytest.mark.parametrize("target", ["case", "query", "entity", "relation"])
def test_duplicate_fixture_identities_rejected(target: str) -> None:
    doc = json.loads(FIXTURE_RAW)
    if target == "case":
        doc["cases"].append(doc["cases"][0])
    elif target == "query":
        doc["cases"][1]["query"]["query_id"] = doc["cases"][0]["query"]["query_id"]
    else:
        values = doc["cases"][0]["expected"][target + "_ids"]
        values.append(values[0])
    with pytest.raises(ValidationError):
        load_seed_query_fixtures(json.dumps(doc).encode())


@pytest.mark.parametrize("samples", [(), (-1,), (True,), (1.0,)])
def test_percentile_rejects_invalid_samples(samples: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        nearest_rank_p95(samples)


def test_nearest_rank_and_strict_threshold() -> None:
    assert nearest_rank_p95(tuple(range(1, 21))) == 19
    assert nearest_rank_p95((3,)) == 3
    timing = QueryTiming(
        fixture_id="threshold",
        kind="location",
        samples_ns=(P95_LIMIT_NS,),
        p95_ns=P95_LIMIT_NS,
        below_limit=False,
    )
    with pytest.raises(ValidationError):
        QueryTiming.model_validate({**timing.model_dump(), "p95_ns": 1})
    with pytest.raises(ValidationError):
        QueryTiming.model_validate({**timing.model_dump(), "below_limit": True})


@pytest.mark.parametrize(("warmup", "samples"), [(0, 1), (1, 0), (True, 1), (1, False), (-1, 2)])
def test_benchmark_rejects_invalid_counts(warmup: int, samples: int) -> None:
    with pytest.raises(ValueError):
        benchmark_seed(
            RAW,
            FIXTURE_RAW,
            warmup=warmup,
            samples=samples,
            implementation_revision="test-checkout",
        )


def test_actual_local_samples_roundtrip_and_tamper_rejection() -> None:
    report = benchmark_seed(
        RAW, FIXTURE_RAW, warmup=1, samples=2, implementation_revision="test-checkout"
    )
    assert len(report.timings) == 13
    assert all(len(timing.samples_ns) == 2 for timing in report.timings)
    assert report.fixtures_sha256 == sha256(FIXTURE_RAW).hexdigest()
    assert load_seed_benchmark(report.model_dump_json().encode()) == report
    # No speed assertion: CI machines differ, and this is not the retained acceptance run.
    for update in (
        {"samples_per_query": 3},
        {"below_limit": not report.below_limit},
        {"timings": [report.timings[0].model_dump()] * 2},
    ):
        with pytest.raises(ValidationError):
            SeedBenchmark.model_validate({**report.model_dump(), **update})


def test_cli_emits_full_measured_artifact(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark",
            str(SOURCE),
            str(FIXTURES),
            "--warmup",
            "1",
            "--samples",
            "1",
            "--implementation-revision",
            "test-checkout",
        ],
    )
    exit_code = main()
    report = load_seed_benchmark(capsys.readouterr().out.encode())
    assert exit_code == (0 if report.below_limit else 1)


def test_optional_load_observation_never_fabricates_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os.getloadavg", lambda: (0.25, 1.5, 2.75), raising=False)
    assert _load_average() == (0.25, 1.5, 2.75)

    def unavailable() -> tuple[float, float, float]:
        raise OSError("unavailable")

    monkeypatch.setattr("os.getloadavg", unavailable, raising=False)
    assert _load_average() is None
    monkeypatch.delattr("os.getloadavg")
    assert _load_average() is None


@pytest.mark.parametrize("measurement", ["local", "independent"])
def test_retained_measurement_binds_complete_fixture_set_and_sources(measurement: str) -> None:
    path = ROOT / f"digital_twin/benchmarks/dev-campus-r1.{measurement}-20261025.json"
    report = load_seed_benchmark(path.read_bytes())
    fixtures = load_seed_query_fixtures(FIXTURE_RAW)
    assert report.snapshot_sha256 == sha256(RAW).hexdigest()
    assert report.fixtures_sha256 == sha256(FIXTURE_RAW).hexdigest()
    assert report.snapshot == fixtures.cases[0].query.snapshot
    assert report.fixture_set_id == fixtures.fixture_set_id
    assert {timing.fixture_id for timing in report.timings} == {
        case.fixture_id for case in fixtures.cases
    }
    assert report.warmup_per_query == 10 and report.samples_per_query == 100
    assert sum(len(timing.samples_ns) for timing in report.timings) == 1300
    # This verifies immutable historical measurements, not this CI machine's speed.
    assert report.below_limit
