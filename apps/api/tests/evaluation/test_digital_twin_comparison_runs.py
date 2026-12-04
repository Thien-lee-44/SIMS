"""Check which Digital Twin results are saved after a run stops."""

from pathlib import Path

import pytest

from incident_platform.experiments.commands import compare_digital_twin as comparison
from incident_platform.experiments.inputs.digital_twin_cases import Case, JsonObject

ROOT = Path(__file__).resolve().parents[4]


def test_comparison_reader_rejects_repeated_keys_and_keeps_provider_numbers() -> None:
    assert comparison.read_json('{"total": 9007199254740993}') == {"total": 9007199254740993}
    with pytest.raises(ValueError, match="duplicate JSON key"):
        comparison.read_json('{"total": 100, "total": 200}')


def test_check_missing_cases_in_a_new_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases, _ = comparison.digital_twin_cases.load_cases(ROOT)
    first, missing = (case.case_id for case in cases[:2])
    calls: list[tuple[str, str]] = []

    def answer(_client: comparison.ModelClient, case: Case, arm: str) -> JsonObject:
        if case.case_id == missing and len(calls) == len(comparison.ARMS):
            raise KeyboardInterrupt
        calls.append((case.case_id, arm))
        return {"status": "scored", **comparison.metrics(case.expected, case.expected)}

    monkeypatch.setattr(comparison, "answer_case", answer)
    args = [
        "--repo", str(ROOT), "--out-parent", str(tmp_path), "--model", "test-model",
        "--call-model-api", "--protocol", "openai-chat",
        "--endpoint", "http://127.0.0.1:9/v1/chat/completions", "--no-key",
    ]
    assert comparison.main([*args, "--batch-size", "2"]) == 2
    original, = tmp_path.iterdir()
    score = original / "score.json"
    saved = score.read_bytes()
    report = comparison.read_json(saved)
    assert report["run_status"] == "cancelled"
    assert report["scored_pairs"] == 1
    assert [row["case_id"] for row in report["rows"] if not row["pair_scored"]] == [missing]
    observations = original / "arm-observations.jsonl"
    rows = [comparison.read_json(line) for line in observations.read_bytes().splitlines()]
    assert [(row["case_id"], row["arm"]) for row in rows] == [(first, arm) for arm in comparison.ARMS]

    calls.clear()
    assert comparison.main([*args, "--case", missing]) == 0
    new_run, = set(tmp_path.iterdir()) - {original}
    manifest = comparison.read_json((new_run / "manifest.json").read_bytes())
    assert manifest["design"]["selected_case_ids"] == [missing]
    retry = comparison.read_json((new_run / "score.json").read_bytes())
    assert retry["scored_pairs"] == 1
    assert calls == [(missing, arm) for arm in reversed(comparison.ARMS)]
    assert score.read_bytes() == saved

    with pytest.raises(SystemExit) as rejected:
        comparison.main([*args, "--case", "unknown-case"])
    assert rejected.value.code == 2
    assert set(tmp_path.iterdir()) == {original, new_run}
