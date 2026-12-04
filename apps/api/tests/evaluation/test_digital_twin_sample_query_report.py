"""Check Digital Twin query results and timing measurements."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.evaluation.time_digital_twin_queries import (
    P95_LIMIT_NS,
    QueryTiming,
    QueryTimingReport,
    _load_average,
    check_sample_queries_against_map,
    load_query_timing_report,
    load_sample_queries,
    main,
    nearest_rank_p95,
    time_sample_queries,
)
from incident_platform.scenario.catalog import load_seed_catalog

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "digital_twin/seed/campus_buildings.json"
TEST_DATA_DIR = ROOT / "digital_twin/query_cases/campus_questions.json"
RAW = SOURCE.read_bytes()
SAMPLE_EVIDENCE_BYTES = TEST_DATA_DIR.read_bytes()


def test_seed_size_sources_and_existing_scenario_refs() -> None:
    assert (
        sha256(RAW).hexdigest()
        == "e08488e4e4da4b39b4e55e0de1fd3ce1457c5fa091c53f539736ce06a9286732"
    )
    assert (
        sha256(SAMPLE_EVIDENCE_BYTES).hexdigest()
        == "84cd4600676280fb116f8dd71dab8cc644a8a766ee04853b9468c7ba26461656"
    )
    campus_map = load_dt_map_json(RAW)
    counts = Counter(entity.kind for entity in campus_map.entities)
    assert counts["building"] >= 1 and counts["area"] >= 3 and counts["room"] >= 20
    assert counts["asset"] >= 30
    assert all(entity.sources for entity in campus_map.entities)
    identities = {entity.entity_id for entity in campus_map.entities}
    refs = set()
    root = ROOT / "scenarios"
    for seed in load_seed_catalog(root):
        if seed.base.scenario_input_id != REPORTS_WITH_COPIES:
            continue
        source = json.loads((root / seed.file_path).read_bytes())
        evidence = [event["evidence_input"] for event in source["events"]] + source[
            "reserve_evidence"
        ]
        refs.update(identity for item in evidence for identity in item["entity_refs"])
    assert refs - identities == {"bldg-b.fl-1.lobby"}
    sample_queries = load_sample_queries(SAMPLE_EVIDENCE_BYTES)
    assert sample_queries.map_sha256 == sha256(RAW).hexdigest()
    assert {case.query.kind for case in sample_queries.cases} == {
        "location",
        "parents",
        "dependencies",
        "relations",
    }
    assert check_sample_queries_against_map(RAW, sample_queries) == campus_map


@pytest.mark.parametrize("target", ["fixtures", "benchmark"])
@pytest.mark.parametrize("raw", [b"[]", b"{}", b'{"schema_id":"other","schema_version":"unexpected_format"}'])
def test_query_report_reader_rejects_wrong_schema_headers(target: str, raw: bytes) -> None:
    reader = load_sample_queries if target == "fixtures" else load_query_timing_report
    with pytest.raises((TypeError, ValueError, EnvelopeError)):
        reader(raw)


def test_sample_queries_reject_extra_format_fields() -> None:
    doc = json.loads(SAMPLE_EVIDENCE_BYTES)
    doc["schema_version"] = "unexpected"
    with pytest.raises(ValidationError) as rejected:
        load_sample_queries(json.dumps(doc).encode())
    assert rejected.value.errors()[0]["type"] == "extra_forbidden"


def test_digital_twin_queries_reject_changed_or_unknown_sources() -> None:
    original = load_sample_queries(SAMPLE_EVIDENCE_BYTES)
    with pytest.raises(ValueError, match="bytes differ"):
        check_sample_queries_against_map(RAW + b"\n", original)
    doc = json.loads(SAMPLE_EVIDENCE_BYTES)
    doc["cases"][0]["query"]["map_ref"]["value"] = "0" * 64
    with pytest.raises(ValueError, match="identity differs"):
        check_sample_queries_against_map(RAW, load_sample_queries(json.dumps(doc).encode()))
    doc = json.loads(SAMPLE_EVIDENCE_BYTES)
    doc["cases"][0]["hidden_entity_ids"] = ["not-authored"]
    with pytest.raises(ValueError, match="unknown source"):
        check_sample_queries_against_map(RAW, load_sample_queries(json.dumps(doc).encode()))
    doc = json.loads(SAMPLE_EVIDENCE_BYTES)
    doc["cases"][0]["expected"]["entity_ids"] = ["wrong"]
    with pytest.raises(ValueError, match="sample query result differs"):
        check_sample_queries_against_map(RAW, load_sample_queries(json.dumps(doc).encode()))


@pytest.mark.parametrize("target", ["case", "query", "entity", "relation"])
def test_query_set_rejects_duplicate_ids(target: str) -> None:
    doc = json.loads(SAMPLE_EVIDENCE_BYTES)
    if target == "case":
        doc["cases"].append(doc["cases"][0])
    elif target == "query":
        doc["cases"][1]["query"]["query_id"] = doc["cases"][0]["query"]["query_id"]
    else:
        values = doc["cases"][0]["expected"][target + "_ids"]
        values.append(values[0])
    with pytest.raises(ValidationError):
        load_sample_queries(json.dumps(doc).encode())


@pytest.mark.parametrize("samples", [(), (-1,), (True,), (1.0,)])
def test_percentile_rejects_invalid_samples(samples: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        nearest_rank_p95(samples)


def test_nearest_rank_and_strict_threshold() -> None:
    assert nearest_rank_p95(tuple(range(1, 21))) == 19
    assert nearest_rank_p95((3,)) == 3
    timing = QueryTiming(
        case_id="threshold",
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
        time_sample_queries(
            RAW,
            SAMPLE_EVIDENCE_BYTES,
            warmup=warmup,
            samples=samples,
            implementation_revision="test-checkout",
        )


def test_saved_query_samples_load_and_reject_changes() -> None:
    report = time_sample_queries(
        RAW, SAMPLE_EVIDENCE_BYTES, warmup=1, samples=2, implementation_revision="test-checkout"
    )
    assert len(report.timings) == 13
    assert all(len(timing.samples_ns) == 2 for timing in report.timings)
    assert report.questions_sha256 == sha256(SAMPLE_EVIDENCE_BYTES).hexdigest()
    assert report.map_sha256 == sha256(RAW).hexdigest()
    cases = load_sample_queries(SAMPLE_EVIDENCE_BYTES)
    assert report.map_ref == cases.cases[0].query.map_ref
    assert report.question_set_id == cases.question_set_id
    assert tuple(timing.case_id for timing in report.timings) == tuple(c.case_id for c in cases.cases)
    with pytest.raises(ValidationError):
        load_query_timing_report(json.dumps({**report.model_dump(mode="json"), "schema_version": "unexpected_format"}).encode())

    assert load_query_timing_report(report.model_dump_json().encode()) == report
    # No speed assertion: CI machines differ, and this is not the saved acceptance run.
    for update in (
        {"samples_per_query": 3},
        {"below_limit": not report.below_limit},
        {"timings": [report.timings[0].model_dump()] * 2},
    ):
        with pytest.raises(ValidationError):
            QueryTimingReport.model_validate({**report.model_dump(), **update})


def test_cli_emits_full_measured_artifact(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark",
            str(SOURCE),
            str(TEST_DATA_DIR),
            "--warmup",
            "1",
            "--samples",
            "1",
            "--implementation-revision",
            "test-checkout",
        ],
    )
    exit_code = main()
    report = load_query_timing_report(capsys.readouterr().out.encode())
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
