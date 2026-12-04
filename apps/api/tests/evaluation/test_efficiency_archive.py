"""Actual scripted source verification; companion bytes are never access authority."""

import asyncio
import json
from dataclasses import replace
from hashlib import sha256

import pytest
import rfc8785
from test_batch_archive_validation import selected
from test_paired_report_sources import bundle
from test_raw_evidence_workflow import ProcedureSampleReplies, installed

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.evaluation.efficiency_archive import (
    MAX_INDEX_BYTES,
    inspect_efficiency_bundle,
    load_efficiency_index,
    verify_efficiency_bundle,
    write_efficiency_bundle,
)
from incident_platform.evaluation.paired_run_stats import (
    MAX_ARTIFACT_BYTES,
    analyze_paired_runs,
    serialize_paired_analysis,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError

METRICS = (
    "actual_llm_calls",
    "actual_input_tokens",
    "actual_output_tokens",
    "cumulative_attempt_duration_ms",
)


@pytest.fixture(scope="module")
def saved_report(tmp_path_factory):
    async def prepare():
        root = tmp_path_factory.mktemp("efficiency-source")
        plan, env, _adapter, _assessor, source, verified = await bundle(root, executed=True)
        destination = root / "efficiency"
        result = await write_efficiency_bundle(
            destination,
            source_directory=source,
            expected_plan=plan,
            environment=env,
            metrics=METRICS,
        )
        return plan, source, verified.content, result

    return asyncio.run(prepare())


def copy_bundle(tmp_path, saved_report):
    target = tmp_path / "efficiency"
    target.mkdir()
    for name, raw in saved_report[3].bundle.content:
        (target / name).write_bytes(raw)
    return target


def update_index(target, mutate):
    doc = json.loads((target / "index.json").read_bytes())
    mutate(doc)
    (target / "index.json").write_bytes(rfc8785.dumps(doc))


async def test_writing_four_efficiency_reports_checks_the_source_once(saved_report, tmp_path, monkeypatch):
    from incident_platform.evaluation import paired_report_inputs

    plan, source, original, prior = saved_report
    calls = []
    actual = paired_report_inputs.verify_common_export

    async def counted(*args, **kwargs):
        calls.append(1)
        return await actual(*args, **kwargs)

    monkeypatch.setattr(paired_report_inputs, "verify_common_export", counted)
    env, assessor = installed(ProcedureSampleReplies())

    def forbidden():
        raise AssertionError("reading the efficiency report must not call a model")

    env = replace(env, adapter_factory=forbidden)
    result = await write_efficiency_bundle(
        tmp_path / "result",
        source_directory=source,
        expected_plan=plan,
        environment=env,
        metrics=tuple(reversed(METRICS)),
    )
    assert len(calls) == 1
    assert result.bundle.content == prior.bundle.content
    assert result.output_reviews_during_check == result.bundle.index.output_reviews_during_save > 0
    assert assessor.calls == result.output_reviews_during_check
    assert len(result.bundle.reports) == 4
    assert all(
        r.source_authority == "not_established" and r.primary_status == "unavailable"
        for r in result.bundle.reports
    )
    assert all(
        r.input.measurement_source == "provided_measurements"
        for r in result.bundle.reports
    )
    checked_again = await verify_efficiency_bundle(
        tmp_path / "result", source_directory=source, expected_plan=plan, environment=env
    )
    assert len(calls) == 2 and checked_again.bundle.content == result.bundle.content
    assert assessor.calls == result.output_reviews_during_check + checked_again.output_reviews_during_check
    assert {name: (source / name).read_bytes() for name in original} == original
    assert (
        result.bundle.index.source.manifest_bytes_sha256
        == sha256(original["manifest.json"]).hexdigest()
    )


@pytest.mark.parametrize(
    "fault", ["unknown", "directory", "missing", "size", "hash", "duplicate", "path", "version"]
)
def test_exact_flat_inventory_and_index_checks(saved_report, tmp_path, fault):
    target = copy_bundle(tmp_path, saved_report)
    entry = saved_report[3].bundle.index.results[0]
    if fault == "unknown":
        (target / "unexpected.json").write_text("{}")
    elif fault == "directory":
        (target / entry.path).unlink()
        (target / entry.path).mkdir()
    elif fault == "missing":
        (target / entry.path).unlink()
    elif fault == "size":
        update_index(target, lambda d: d["results"][0].update(byte_length=1))
    elif fault == "hash":
        update_index(target, lambda d: d["results"][0].update(bytes_sha256="0" * 64))
    elif fault == "duplicate":
        update_index(target, lambda d: d["results"].__setitem__(1, d["results"][0]))
    elif fault == "path":
        update_index(target, lambda d: d["results"][0].update(path="../source.json"))
    else:
        update_index(target, lambda d: d.update(schema_version="unexpected_format"))
    with pytest.raises((ValueError, ExportIntegrityError, EnvelopeError)):
        inspect_efficiency_bundle(target)


@pytest.mark.parametrize("fault", ["index", "report", "missing_index", "not_directory", "linked"])
def test_file_read_checks_size_and_links(saved_report, tmp_path, monkeypatch, fault):
    import incident_platform.evaluation.efficiency_archive as archive

    target = copy_bundle(tmp_path, saved_report)
    if fault in ("index", "report"):
        name = "index.json" if fault == "index" else saved_report[3].bundle.index.results[0].path
        with (target / name).open("wb") as stream:
            stream.truncate((MAX_INDEX_BYTES if fault == "index" else MAX_ARTIFACT_BYTES) + 1)
    elif fault == "missing_index":
        (target / "index.json").unlink()
    elif fault == "not_directory":
        target = target / "index.json"
    else:
        original = archive._entry_mode

        def reject_link(path):
            if path.name == "index.json":
                raise ExportIntegrityError("linked export entries are not allowed")
            return original(path)

        monkeypatch.setattr(archive, "_entry_mode", reject_link)
    with pytest.raises(ExportIntegrityError):
        inspect_efficiency_bundle(target)


@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b" " * (MAX_INDEX_BYTES + 1),
        b'{"schema_id":"efficiency_report_index","schema_id":"duplicate"}',
    ],
    ids=("nonobject", "oversize", "duplicate-key"),
)
def test_index_reader_rejects_nonobject_oversize_and_duplicate_keys(raw):
    with pytest.raises((ValueError, TypeError, InvalidJsonError)):
        load_efficiency_index(raw)


@pytest.mark.parametrize("fault", ["manifest", "export", "recorded_call_count", "analysis"])
async def test_rehashed_companion_does_not_establish_source_authority(saved_report, tmp_path, fault):
    target = copy_bundle(tmp_path, saved_report)
    if fault == "manifest":
        update_index(target, lambda d: d["source"].update(manifest_bytes_sha256="0" * 64))
    elif fault == "export":
        update_index(target, lambda d: d["source"].update(export_id="different-source"))
    elif fault == "recorded_call_count":
        update_index(target, lambda d: d.update(output_reviews_during_save=999))
    else:
        checked = inspect_efficiency_bundle(target)
        report = checked.reports[0]
        cells = list(report.input.cells)
        position = next(i for i, c in enumerate(cells) if c.left.attempts)
        cell = cells[position]
        attempt = cell.left.attempts[0]
        changed = attempt.model_copy(
            update={
                "measurement": attempt.measurement.model_copy(
                    update={"value": 123.0, "unavailable_reason": None}
                )
            }
        )
        cells[position] = cell.model_copy(
            update={"left": cell.left.model_copy(update={"attempts": (changed,)})}
        )
        raw = serialize_paired_analysis(
            analyze_paired_runs(report.input.model_copy(update={"cells": tuple(cells)}))
        ).encode()
        path = checked.index.results[0].path
        (target / path).write_bytes(raw)
        update_index(
            target,
            lambda d: d["results"][0].update(
                byte_length=len(raw), bytes_sha256=sha256(raw).hexdigest()
            ),
        )
    inspect_efficiency_bundle(target)  # Hashes/shape/arithmetic alone are insufficient.
    env, _ = installed(ProcedureSampleReplies())
    with pytest.raises(ExportIntegrityError, match="lineage or analysis differs"):
        await verify_efficiency_bundle(
            target, source_directory=saved_report[1], expected_plan=saved_report[0], environment=env
        )


@pytest.mark.parametrize("metrics", [(), ("actual_llm_calls",) * 2, ("quality",), list(METRICS)])
async def test_bad_selection_fails_before_source_access(tmp_path, metrics):
    with pytest.raises(ValueError, match="select one to four"):
        await write_efficiency_bundle(
            tmp_path / "target",
            source_directory=tmp_path / "absent",
            expected_plan=None,
            environment=None,
            metrics=metrics,
        )


@pytest.mark.parametrize("relation", ["equal", "inside", "parent"])
async def test_destination_cannot_modify_source_tree(tmp_path, relation):
    source = tmp_path / "source"
    target = (
        source if relation == "equal" else source / "report" if relation == "inside" else tmp_path
    )
    with pytest.raises(ValueError, match="separate"):
        await write_efficiency_bundle(
            target, source_directory=source, expected_plan=None, environment=None, metrics=METRICS
        )


async def test_two_base_plan_is_not_promoted_to_eight_bases(saved_report, tmp_path):
    _, plan = selected()
    target = copy_bundle(tmp_path, saved_report)
    env, _ = installed(ProcedureSampleReplies())
    with pytest.raises(ValueError, match="eight base cases"):
        await verify_efficiency_bundle(
            target, source_directory=saved_report[1], expected_plan=plan, environment=env
        )


async def test_original_manifest_bytes_not_reconstructed_json_identity(saved_report, tmp_path):
    plan, _, original, _ = saved_report
    source = tmp_path / "source"
    for name, raw in original.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw + b"\n" if name == "manifest.json" else raw)
    target = copy_bundle(tmp_path, saved_report)
    env, _ = installed(ProcedureSampleReplies())
    with pytest.raises(ExportIntegrityError, match="lineage or analysis differs"):
        await verify_efficiency_bundle(
            target, source_directory=source, expected_plan=plan, environment=env
        )


async def test_existing_destination_rejected_before_source_verification(saved_report, tmp_path):
    target = copy_bundle(tmp_path, saved_report)
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    with pytest.raises(FileExistsError):
        await write_efficiency_bundle(
            target,
            source_directory=tmp_path / "absent",
            expected_plan=None,
            environment=None,
            metrics=METRICS,
        )
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before


async def test_cancellation_before_calculation_leaves_no_bundle(saved_report, tmp_path, monkeypatch):
    from incident_platform.evaluation import paired_report_inputs

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError("source verification cancelled")

    monkeypatch.setattr(paired_report_inputs, "verify_common_export", cancelled)
    env, _ = installed(ProcedureSampleReplies())
    target = tmp_path / "cancelled"
    with pytest.raises(asyncio.CancelledError, match="source verification cancelled"):
        await write_efficiency_bundle(
            target,
            source_directory=saved_report[1],
            expected_plan=saved_report[0],
            environment=env,
            metrics=METRICS,
        )
    assert not target.exists() and not target.with_name("cancelled.unaccepted").exists()


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_file_check_keeps_the_calculated_report(
    saved_report, tmp_path, monkeypatch, cancel
):
    from incident_platform.evaluation import efficiency_archive as archive

    def failed_inspection(path):
        if cancel:
            raise asyncio.CancelledError("staging cancellation")
        raise ExportIntegrityError("staging failure")

    monkeypatch.setattr(archive, "inspect_efficiency_bundle", failed_inspection)
    env, _ = installed(ProcedureSampleReplies())
    target = tmp_path / "result"
    with pytest.raises(asyncio.CancelledError if cancel else ExportIntegrityError):
        await archive.write_efficiency_bundle(
            target,
            source_directory=saved_report[1],
            expected_plan=saved_report[0],
            environment=env,
            metrics=METRICS,
        )
    assert not target.exists()
    unaccepted_copy_path = target.with_name("result.unaccepted")
    assert {p.name: p.read_bytes() for p in unaccepted_copy_path.iterdir()} == dict(
        saved_report[3].bundle.content
    )
    assert {name: (saved_report[1] / name).read_bytes() for name in saved_report[2]} == saved_report[2]


def test_index_suite_identity_must_match_embedded_arithmetic(saved_report, tmp_path):
    target = copy_bundle(tmp_path, saved_report)
    update_index(target, lambda d: d["source"].update(suite_id="different-suite"))
    with pytest.raises(ExportIntegrityError, match="identity differs"):
        inspect_efficiency_bundle(target)


async def test_changed_installed_acceptance_stops_publication_without_repair(saved_report, tmp_path):
    env, assessor = installed(ProcedureSampleReplies())
    assessor.status = "unsupported"
    target = tmp_path / "rejected"
    with pytest.raises(ExportIntegrityError, match="new check does not match the saved result"):
        await write_efficiency_bundle(
            target,
            source_directory=saved_report[1],
            expected_plan=saved_report[0],
            environment=env,
            metrics=METRICS,
        )
    assert not target.exists() and not target.with_name("rejected.unaccepted").exists()
    assert {name: (saved_report[1] / name).read_bytes() for name in saved_report[2]} == saved_report[2]


def test_archive_scan_stops_at_the_first_extra_file(saved_report, tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from incident_platform.evaluation import efficiency_archive as archive

    target = copy_bundle(tmp_path, saved_report)
    names = [name for name, _ in saved_report[3].bundle.content]
    visited = []

    @contextmanager
    def enumeration(path):
        assert path == target

        def entries():
            for name in [*names, "extra.json"]:
                visited.append(name)
                yield SimpleNamespace(name=name)
            raise AssertionError("the inventory must stop at the file count limit")

        yield entries()

    monkeypatch.setattr(archive.os, "scandir", enumeration)
    with pytest.raises(ExportIntegrityError, match="unknown or nonregular"):
        inspect_efficiency_bundle(target)
    assert len(visited) == 6
