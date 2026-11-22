"""Native B4 manifest path ownership is stricter than a valid file hash.

These are deterministic offline fixtures and never dispatch a B4 workflow.
"""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from neutral_matrix_fixtures import matrix
from pydantic import ValidationError
from test_b4_native_uncertain import uncertain_record

from incident_platform.experiments import b4_native_records
from incident_platform.experiments.b4_config_hash import B4ConfigHashV7
from incident_platform.experiments.b4_native_archive import (
    B4ArchiveEntryV7,
    B4ArchiveManifestV7,
    _archive_payloads,
    _read_event_sequence,
    _reconcile_b4_event_count,
    verify_b4_native_archive,
)
from incident_platform.experiments.b4_native_runner import B4NativeAttempt
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.tracing.model import ConfigRefV7, TraceRecordV7


@pytest.mark.parametrize("loader", [
    b4_native_records.parse_b4_native_config_json,
    b4_native_records.parse_b4_native_run_json,
])
@pytest.mark.parametrize("document", ["null", "[]", "true", '"config"', "1"])
def test_native_b4_record_readers_reject_non_object_json(loader, document) -> None:
    with pytest.raises(TypeError, match="must contain a JSON object"):
        loader(document)


def _config_hash() -> B4ConfigHashV7:
    return B4ConfigHashV7(
        status="computed",
        value="0" * 64,
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="b4-native-effective-r1",
    )


def _entry(path: str, content: bytes) -> B4ArchiveEntryV7:
    return B4ArchiveEntryV7(
        path=path, sha256=sha256(content).hexdigest(), size=len(content),
    )


def _manifest(*files: B4ArchiveEntryV7) -> B4ArchiveManifestV7:
    return B4ArchiveManifestV7(
        schema_id="export_manifest",
        schema_version="7.0.0",
        configuration="B4",
        config_id="frozen-b4",
        config_hash=_config_hash(),
        planned_run_ids=("planned-one",),
        retained_run_ids=(),
        missing_or_unexecuted=("planned-one",),
        files=files,
    )


@pytest.mark.parametrize(
    ("child_events", "verifier_events", "inventory_events", "expected"),
    [
        (2, 2, 4, 4),  # A valid child pair plus the original verifier pair.
        (2, 0, 2, 2),  # A workflow with no retained verifier call.
        (0, 2, 2, 2),  # A verifier-only captured prefix.
        (0, 0, None, 0),  # An unresolved owner has no full inventory yet.
    ],
)
def test_b4_archive_counts_original_verifier_events_exactly_once(
    child_events: int,
    verifier_events: int,
    inventory_events: int | None,
    expected: int,
) -> None:
    assert _reconcile_b4_event_count(
        child_events=child_events,
        verifier_events=verifier_events,
        original_inventory_events=inventory_events,
    ) == expected


@pytest.mark.parametrize(
    ("child_events", "verifier_events", "inventory_events"),
    [
        (2, 0, 4),  # Dropping a real verifier pair would mismatch the inventory.
        (2, 2, 2),  # An original inventory missing its verifier pair.
        (4, 2, 4),  # Double counting changes the original captured total.
    ],
)
def test_b4_archive_refuses_mismatched_verifier_capture_total(
    child_events: int,
    verifier_events: int,
    inventory_events: int,
) -> None:
    with pytest.raises(ValueError, match="original trace capture count differs"):
        _reconcile_b4_event_count(
            child_events=child_events,
            verifier_events=verifier_events,
            original_inventory_events=inventory_events,
        )


def test_b4_index_rejects_case_alias_and_reserved_manifest() -> None:
    entry = _entry("config.json", b"{}")
    with pytest.raises(ValidationError, match="duplicate or reserved"):
        _manifest(entry, _entry("CONFIG.JSON", b"{}"))
    with pytest.raises(ValidationError, match="duplicate or reserved"):
        _manifest(entry, _entry("manifest.json", b"{}"))


@pytest.mark.parametrize("addition", ["indexed_extra", "unindexed_extra", "manifest_symlink"])
def test_b4_offline_reader_rejects_unowned_files_and_manifest_links(
    tmp_path, monkeypatch, addition: str,
) -> None:
    folder = tmp_path / "b4"
    folder.mkdir()
    original = b"{}"
    (folder / "config.json").write_bytes(original)
    manifest = _manifest(_entry("config.json", original))
    monkeypatch.setattr(
        b4_native_records, "parse_b4_native_config_json",
        lambda _data: SimpleNamespace(
            config_id=manifest.config_id, config_hash=manifest.config_hash,
        ),
    )
    content = manifest.model_dump(mode="json")
    if addition == "indexed_extra":
        extra = b"indexed but not part of the original B4 artifact contract"
        (folder / "extra.txt").write_bytes(extra)
        content["files"].append(_entry("extra.txt", extra).model_dump(mode="json"))
    elif addition == "unindexed_extra":
        (folder / "extra.txt").write_bytes(b"unindexed")
    original_manifest = folder / "manifest.json"
    if addition == "manifest_symlink":
        # Simulate a symlink portably; Windows CI need not create privileged links.
        original_is_symlink = type(original_manifest).is_symlink
        monkeypatch.setattr(
            type(original_manifest), "is_symlink",
            lambda candidate: candidate == original_manifest
            or original_is_symlink(candidate),
        )
        original_manifest.write_text(json.dumps(content))
        with pytest.raises(ValueError, match="symlinks"):
            verify_b4_native_archive(folder)
        return
    original_manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="indexed artifacts|file inventory"):
        verify_b4_native_archive(folder)


def test_b4_missing_planned_attempt_is_not_fabricated_as_a_run(tmp_path, monkeypatch) -> None:
    folder = tmp_path / "b4"
    folder.mkdir()
    raw = b"{}"
    (folder / "config.json").write_bytes(raw)
    manifest = _manifest(_entry("config.json", raw))
    (folder / "manifest.json").write_text(json.dumps(manifest.model_dump(mode="json")))
    monkeypatch.setattr(
        b4_native_records, "parse_b4_native_config_json",
        lambda _data: SimpleNamespace(
            config_id=manifest.config_id, config_hash=manifest.config_hash,
        ),
    )
    actual = verify_b4_native_archive(folder)
    assert actual == manifest
    assert actual.retained_run_ids == ()
    assert actual.missing_or_unexecuted == ("planned-one",)


@pytest.mark.parametrize("content", [b"{}", b"null"])
def test_malformed_journal_container_preserves_value_error(
    tmp_path: Path, content: bytes,
) -> None:
    path = tmp_path / "events.json"
    path.write_bytes(content)
    message = "B4 original journal must contain an event sequence"
    with pytest.raises(ValueError, match=message):
        _read_event_sequence(path, message)


def test_manifest_requires_object_before_envelope_inspection(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("[]")
    with pytest.raises(TypeError, match="manifest must contain a JSON object"):
        verify_b4_native_archive(tmp_path)


def test_b4_offline_reader_rejects_original_scenario_drift_before_ingestion(
    tmp_path, monkeypatch,
) -> None:
    from incident_platform.experiments import b4_native_archive

    folder = tmp_path / "b4"
    original_run = "planned-one"
    scope = f"runs/{original_run}"
    payloads = {
        "config.json": b"{}",
        f"{scope}/run.json": b"{}",
        f"{scope}/scenario.json": b"{}",
        f"{scope}/ingestion-trace.json": b"{}",
    }
    entries = tuple(_entry(path, raw) for path, raw in payloads.items())
    manifest = B4ArchiveManifestV7(
        schema_id="export_manifest", schema_version="7.0.0",
        configuration="B4", config_id="frozen-b4", config_hash=_config_hash(),
        planned_run_ids=(original_run,), retained_run_ids=(original_run,),
        missing_or_unexecuted=(), files=entries,
    )
    for name, raw in payloads.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (folder / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"))
    )

    selection = SimpleNamespace(
        scenario_id="expected-scenario", scenario_version="r1",
        scenario_instance_id="expected-instance", evidence_variant="clean",
    )
    monkeypatch.setattr(
        b4_native_records, "parse_b4_native_config_json",
        lambda _data: SimpleNamespace(
            config_id=manifest.config_id, config_hash=manifest.config_hash,
            reference_b3=SimpleNamespace(scenario=selection),
        ),
    )
    monkeypatch.setattr(
        b4_native_records, "parse_b4_native_run_json",
        lambda _data: SimpleNamespace(
            run_id=original_run, config_id=manifest.config_id,
            config_hash=manifest.config_hash,
        ),
    )
    monkeypatch.setattr(
        b4_native_archive.ScenarioDefinition, "model_validate",
        lambda _data: SimpleNamespace(
            scenario_id="foreign-scenario", scenario_version="r1",
            scenario_instance_id="expected-instance", evidence_variant="clean",
        ),
    )
    with pytest.raises(ValueError, match="scenario differs from frozen source"):
        verify_b4_native_archive(folder)


@pytest.mark.parametrize("mutation", ["unchanged", "audit_id", "payload", "timing"])
def test_b4_archive_binds_planned_events_even_when_file_hashes_are_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    plan, source = matrix()
    b3 = next(config for config in plan.configs if config.configuration == "B3")
    run = uncertain_record()
    config = SimpleNamespace(
        config_id=run.config_id, config_hash=run.config_hash, reference_b3=b3,
        model_dump=lambda **_kwargs: {},
    )
    trace = TraceRecordV7(
        schema_id="trace_record", schema_version="7.0.0",
        run_id=run.run_id, trace_id="original-ingestion", incident_id=run.incident_id,
        config=ConfigRefV7(
            schema_id="experiment_config", schema_version="7.0.0",
            config_id=run.config_id, config_hash=run.config_hash,
        ),
        retry_of_run_id=None, capture_status="open",
        limits=b3.common_factors.resources.trace_limits, events=(),
    )
    attempt = B4NativeAttempt(
        record=run, snapshot=None, observed=None,
        ingestion_trace=trace, planned_scenario=source,
    )
    payloads = _archive_payloads(config, (attempt,))
    document = json.loads(payloads[f"runs/{run.run_id}/scenario.json"])
    if mutation == "payload":
        document["events"][0]["evidence_input"]["payload"]["archive_drift"] = True
    elif mutation == "timing":
        document["events"][-1]["received_offset_ms"] += 1
    elif mutation == "audit_id":
        document["events"][0]["event_id"] = "changed-audit-only-id"
    altered = ScenarioDefinition.model_validate(document)
    if mutation in ("payload", "timing"):
        with pytest.raises(ValueError, match="actual source differs from frozen scenario"):
            _archive_payloads(config, (replace(attempt, planned_scenario=altered),))
    else:
        _archive_payloads(config, (replace(attempt, planned_scenario=altered),))

    # Re-index the changed bytes, retaining identical scenario labels and the
    # original frozen config identity. A valid file hash is not source parity.
    payloads[f"runs/{run.run_id}/scenario.json"] = json.dumps(document).encode()
    manifest = B4ArchiveManifestV7(
        schema_id="export_manifest", schema_version="7.0.0", configuration="B4",
        config_id=run.config_id, config_hash=run.config_hash,
        planned_run_ids=(run.run_id,), retained_run_ids=(run.run_id,),
        missing_or_unexecuted=(),
        files=tuple(_entry(name, content) for name, content in payloads.items()),
    )
    for name, content in payloads.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (tmp_path / "manifest.json").write_text(manifest.model_dump_json())
    # Isolate archive binding from the separately tested draft config7 parser.
    # Scenario, run and trace validation and event hashing remain genuine.
    monkeypatch.setattr(b4_native_records, "parse_b4_native_config_json", lambda _data: config)
    if mutation in ("payload", "timing"):
        with pytest.raises(ValueError, match="scenario differs from frozen source"):
            verify_b4_native_archive(tmp_path)
    else:
        assert verify_b4_native_archive(tmp_path) == manifest
