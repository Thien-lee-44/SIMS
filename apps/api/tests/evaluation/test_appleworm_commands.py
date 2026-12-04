"""Keep optional report checks separate from running the observation study."""

from pathlib import Path

import pytest

from incident_platform.experiments.appleworm import commands
from incident_platform.experiments.appleworm.files import file_hash, read_object, write_json


@pytest.fixture
def report_reference(tmp_path: Path) -> Path:
    folder = tmp_path / "report_reference"
    write_json(
        folder / commands.REFERENCE_SETTINGS,
        {
            "identity_fields": list(commands.REFERENCE_IDENTITY_FIELDS),
            "quality_fields": {"rows": ["correct"], "automatic": ["correct"]},
        },
    )
    (folder / commands.REFERENCE_CASES).write_text(
        "result_kind,episode_id,world,budget,policy,sha256\n"
        f"rows,north_room_heat,baseline,6,expected_loss,{'a' * 64}\n",
        encoding="utf-8",
    )
    return folder


def test_unrequested_report_check_has_no_match_claim(tmp_path: Path) -> None:
    output = tmp_path / "report_comparison.json"
    result = commands.compare_saved_results(tmp_path / "results", None, output, compare_depth=False)
    assert result["status"] == "not_requested"
    assert result["all_quality_records_match"] is None
    assert result["actual_records"] == 0
    assert read_object(output) == result


def test_reference_check_records_both_file_hashes(report_reference: Path) -> None:
    checked = commands.check_report_reference(report_reference)
    assert checked == {
        "path": str(report_reference.resolve()),
        "sha256": {
            name: file_hash(report_reference / name)
            for name in (commands.REFERENCE_SETTINGS, commands.REFERENCE_CASES)
        },
    }


def test_missing_case_checks_fail_before_a_run_folder_is_created(
    report_reference: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (report_reference / commands.REFERENCE_CASES).unlink()
    monkeypatch.setattr(commands, "check_protocol", lambda inputs: {})
    output = tmp_path / "study"
    with pytest.raises(FileNotFoundError):
        commands.run_study(tmp_path, output, 1, None, reference=report_reference)
    assert not output.exists()


def test_repeated_reference_identity_is_rejected(report_reference: Path) -> None:
    checks = report_reference / commands.REFERENCE_CASES
    lines = checks.read_text(encoding="utf-8").splitlines()
    checks.write_text("\n".join([*lines, lines[-1]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeated identity"):
        commands.check_report_reference(report_reference)


def test_changed_reference_file_is_rejected_before_comparing(
    report_reference: Path, tmp_path: Path
) -> None:
    checked = commands.check_report_reference(report_reference)
    checks = report_reference / commands.REFERENCE_CASES
    checks.write_text(checks.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after the run started"):
        commands.compare_saved_results(
            tmp_path / "results", checked, tmp_path / "check.json", compare_depth=False
        )


@pytest.mark.parametrize("compare_depth", [False, True])
def test_checked_reference_folder_selects_the_requested_comparison(
    report_reference: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compare_depth: bool,
) -> None:
    calls: list[tuple[str, Path]] = []

    def compare_methods(results: Path, reference: Path, output: Path) -> dict[str, object]:
        calls.append(("methods", reference))
        return {"all_quality_records_match": True}

    def compare_depth_arm(results: Path, reference: Path, output: Path) -> dict[str, object]:
        calls.append(("depth", reference))
        return {"all_quality_records_match": True}

    monkeypatch.setattr(commands, "compare_with_report", compare_methods)
    monkeypatch.setattr(commands, "compare_two_steps_with_report", compare_depth_arm)
    checked = commands.check_report_reference(report_reference)
    result = commands.compare_saved_results(
        tmp_path / "results", checked, tmp_path / "check.json", compare_depth
    )
    assert result["all_quality_records_match"] is True
    assert calls == [("depth" if compare_depth else "methods", report_reference.resolve())]


@pytest.mark.parametrize("command", ["run", "depth"])
@pytest.mark.parametrize("matches", [None, True, False])
def test_run_exit_code_reports_difference_only_after_a_reference_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    matches: bool | None,
) -> None:
    calls: list[tuple[bool, Path | None]] = []

    def run_study(
        inputs: Path,
        output: Path,
        jobs: int,
        data: Path | None,
        compare_depth: bool = False,
        *,
        reference: Path | None = None,
    ) -> dict[str, object]:
        calls.append((compare_depth, reference))
        return {
            "status": "not_requested" if matches is None else "completed",
            "all_quality_records_match": matches,
        }

    monkeypatch.setattr(commands, "check_protocol", lambda inputs: {})
    monkeypatch.setattr(commands, "run_study", run_study)
    args = [command, "--output", str(tmp_path / "study")]
    reference = tmp_path / "report_reference" if matches is not None else None
    if reference is not None:
        args += ["--reference", str(reference)]
    assert commands.main(args) == (2 if matches is False else 0)
    assert calls == [(command == "depth", reference)]


def test_compare_command_requires_an_external_reference(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        commands.main(
            [
                "compare",
                "--results",
                str(tmp_path / "results"),
                "--output",
                str(tmp_path / "check.json"),
            ]
        )
    assert error.value.code == 2


def test_compare_command_uses_reference_without_study_input_files(
    report_reference: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folders: list[Path] = []

    def compare_methods(results: Path, reference: Path, output: Path) -> dict[str, object]:
        folders.append(reference)
        return {"all_quality_records_match": True}

    monkeypatch.setattr(commands, "compare_with_report", compare_methods)
    assert (
        commands.main(
            [
                "--inputs",
                str(tmp_path / "unavailable_study_inputs"),
                "compare",
                "--results",
                str(tmp_path / "results"),
                "--output",
                str(tmp_path / "check.json"),
                "--reference",
                str(report_reference),
            ]
        )
        == 0
    )
    assert folders == [report_reference.resolve()]
