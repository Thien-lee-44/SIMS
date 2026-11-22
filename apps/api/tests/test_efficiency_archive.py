"""Actual scripted source verification; companion bytes are never access authority."""

import asyncio
import json
from dataclasses import replace
from hashlib import sha256

import pytest
import rfc8785
from test_common_archive_boundaries import selected
from test_common_runner import EngineeringReplies, installed
from test_paired_source import bundle

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.evaluation.efficiency_archive import (
    MAX_INDEX_BYTES,
    inspect_efficiency_bundle,
    load_efficiency_index,
    verify_efficiency_bundle,
    write_efficiency_bundle,
)
from incident_platform.evaluation.paired_dev import (
    MAX_ARTIFACT_BYTES,
    analyze_paired_dev,
    serialize_paired_analysis,
)
from incident_platform.experiments.export import ExportIntegrityError

METRICS = (
    "actual_llm_calls",
    "actual_input_tokens",
    "actual_output_tokens",
    "cumulative_attempt_duration_ms",
)


@pytest.fixture(scope="module")
def retained(tmp_path_factory):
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


def copy_bundle(tmp_path, retained):
    target = tmp_path / "efficiency"
    target.mkdir()
    for name, raw in retained[3].bundle.content:
        (target / name).write_bytes(raw)
    return target


def update_index(target, mutate):
    doc = json.loads((target / "index.json").read_bytes())
    mutate(doc)
    (target / "index.json").write_bytes(rfc8785.dumps(doc))


async def test_publish_and_fresh_verify_once_for_all_four_reports(retained, tmp_path, monkeypatch):
    from incident_platform.evaluation import paired_source

    plan, source, original, prior = retained
    calls = []
    actual = paired_source.verify_common_export

    async def counted(*args, **kwargs):
        calls.append(1)
        return await actual(*args, **kwargs)

    monkeypatch.setattr(paired_source, "verify_common_export", counted)
    env, assessor = installed(EngineeringReplies())

    def forbidden():
        raise AssertionError("offline efficiency must not dispatch a provider")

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
    assert result.offline_assessments == result.bundle.index.publication_offline_assessments > 0
    assert assessor.calls == result.offline_assessments
    assert len(result.bundle.reports) == 4
    assert all(
        r.source_authority == "not_established" and r.primary_status == "unavailable"
        for r in result.bundle.reports
    )
    assert all(
        r.input.provenance == "declared_arithmetic_only_not_source_authorized"
        for r in result.bundle.reports
    )
    fresh = await verify_efficiency_bundle(
        tmp_path / "result", source_directory=source, expected_plan=plan, environment=env
    )
    assert len(calls) == 2 and fresh.bundle.content == result.bundle.content
    assert assessor.calls == result.offline_assessments + fresh.offline_assessments
    assert {name: (source / name).read_bytes() for name in original} == original
    assert (
        result.bundle.index.source.manifest_bytes_sha256
        == sha256(original["manifest.json"]).hexdigest()
    )


@pytest.mark.parametrize(
    "fault", ["unknown", "directory", "missing", "size", "hash", "duplicate", "path", "version"]
)
def test_exact_flat_inventory_and_index_checks(retained, tmp_path, fault):
    target = copy_bundle(tmp_path, retained)
    entry = retained[3].bundle.index.results[0]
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
        update_index(target, lambda d: d.update(schema_version="1.1.0"))
    with pytest.raises((ValueError, ExportIntegrityError, EnvelopeError)):
        inspect_efficiency_bundle(target)


@pytest.mark.parametrize("fault", ["index", "report", "missing_index", "not_directory", "linked"])
def test_file_read_bounds_and_link_guard(retained, tmp_path, monkeypatch, fault):
    import incident_platform.evaluation.efficiency_archive as archive

    target = copy_bundle(tmp_path, retained)
    if fault in ("index", "report"):
        name = "index.json" if fault == "index" else retained[3].bundle.index.results[0].path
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
        b'{"schema_id":"dev_efficiency_index","schema_id":"duplicate"}',
    ],
    ids=("nonobject", "oversize", "duplicate-key"),
)
def test_index_reader_rejects_nonobject_oversize_and_duplicate_keys(raw):
    with pytest.raises((ValueError, TypeError, InvalidJsonError)):
        load_efficiency_index(raw)


@pytest.mark.parametrize("fault", ["manifest", "export", "offline_count", "analysis"])
async def test_rehashed_companion_does_not_establish_source_authority(retained, tmp_path, fault):
    target = copy_bundle(tmp_path, retained)
    if fault == "manifest":
        update_index(target, lambda d: d["source"].update(manifest_bytes_sha256="0" * 64))
    elif fault == "export":
        update_index(target, lambda d: d["source"].update(export_id="different-source"))
    elif fault == "offline_count":
        update_index(target, lambda d: d.update(publication_offline_assessments=999))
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
            analyze_paired_dev(report.input.model_copy(update={"cells": tuple(cells)}))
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
    env, _ = installed(EngineeringReplies())
    with pytest.raises(ExportIntegrityError, match="freshly verified source"):
        await verify_efficiency_bundle(
            target, source_directory=retained[1], expected_plan=retained[0], environment=env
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


async def test_two_base_plan_is_not_promoted_to_eight_bases(retained, tmp_path):
    _, plan = selected()
    target = copy_bundle(tmp_path, retained)
    env, _ = installed(EngineeringReplies())
    with pytest.raises(ValueError, match="eight bases"):
        await verify_efficiency_bundle(
            target, source_directory=retained[1], expected_plan=plan, environment=env
        )


async def test_original_manifest_bytes_not_reconstructed_json_identity(retained, tmp_path):
    plan, _, original, _ = retained
    source = tmp_path / "source"
    for name, raw in original.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw + b"\n" if name == "manifest.json" else raw)
    target = copy_bundle(tmp_path, retained)
    env, _ = installed(EngineeringReplies())
    with pytest.raises(ExportIntegrityError, match="freshly verified source"):
        await verify_efficiency_bundle(
            target, source_directory=source, expected_plan=plan, environment=env
        )


async def test_existing_destination_rejected_before_source_verification(retained, tmp_path):
    target = copy_bundle(tmp_path, retained)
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


async def test_cancellation_before_derivation_leaves_no_bundle(retained, tmp_path, monkeypatch):
    from incident_platform.evaluation import paired_source

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError("source verification cancelled")

    monkeypatch.setattr(paired_source, "verify_common_export", cancelled)
    env, _ = installed(EngineeringReplies())
    target = tmp_path / "cancelled"
    with pytest.raises(asyncio.CancelledError, match="source verification cancelled"):
        await write_efficiency_bundle(
            target,
            source_directory=retained[1],
            expected_plan=retained[0],
            environment=env,
            metrics=METRICS,
        )
    assert not target.exists() and not target.with_name("cancelled.unaccepted").exists()


@pytest.mark.parametrize("cancel", [False, True])
async def test_publication_inspection_failure_retains_original_derived_bytes(
    retained, tmp_path, monkeypatch, cancel
):
    from incident_platform.evaluation import efficiency_archive as archive

    def failed_inspection(path):
        if cancel:
            raise asyncio.CancelledError("staging cancellation")
        raise ExportIntegrityError("staging failure")

    monkeypatch.setattr(archive, "inspect_efficiency_bundle", failed_inspection)
    env, _ = installed(EngineeringReplies())
    target = tmp_path / "result"
    with pytest.raises(asyncio.CancelledError if cancel else ExportIntegrityError):
        await archive.write_efficiency_bundle(
            target,
            source_directory=retained[1],
            expected_plan=retained[0],
            environment=env,
            metrics=METRICS,
        )
    assert not target.exists()
    retained_path = target.with_name("result.unaccepted")
    assert {p.name: p.read_bytes() for p in retained_path.iterdir()} == dict(
        retained[3].bundle.content
    )
    assert {name: (retained[1] / name).read_bytes() for name in retained[2]} == retained[2]


def test_index_suite_identity_must_match_embedded_arithmetic(retained, tmp_path):
    target = copy_bundle(tmp_path, retained)
    update_index(target, lambda d: d["source"].update(suite_id="different-suite"))
    with pytest.raises(ExportIntegrityError, match="identity differs"):
        inspect_efficiency_bundle(target)


async def test_changed_installed_acceptance_stops_publication_without_repair(retained, tmp_path):
    env, assessor = installed(EngineeringReplies())
    assessor.status = "unsupported"
    target = tmp_path / "rejected"
    with pytest.raises(ExportIntegrityError, match="fresh independent acceptance"):
        await write_efficiency_bundle(
            target,
            source_directory=retained[1],
            expected_plan=retained[0],
            environment=env,
            metrics=METRICS,
        )
    assert not target.exists() and not target.with_name("rejected.unaccepted").exists()
    assert {name: (retained[1] / name).read_bytes() for name in retained[2]} == retained[2]


def test_flat_inventory_enumeration_stops_at_sixth_entry(retained, tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from incident_platform.evaluation import efficiency_archive as archive

    target = copy_bundle(tmp_path, retained)
    names = [name for name, _ in retained[3].bundle.content]
    visited = []

    @contextmanager
    def enumeration(path):
        assert path == target

        def entries():
            for name in [*names, "extra.json"]:
                visited.append(name)
                yield SimpleNamespace(name=name)
            raise AssertionError("inventory must not exhaust an unbounded directory")

        yield entries()

    monkeypatch.setattr(archive.os, "scandir", enumeration)
    with pytest.raises(ExportIntegrityError, match="unknown or nonregular"):
        inspect_efficiency_bundle(target)
    assert len(visited) == 6
