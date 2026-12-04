"""Check that B1 can read its saved evidence after a restart."""

from dataclasses import replace

import pytest
from pydantic import ValidationError
from scenario_evidence_test_data import evidence_delivery_cases

from incident_platform.contracts.errors import EVIDENCE_ID_CONFLICT
from incident_platform.contracts.raw_evidence import (
    RawSelectionKey,
    bind_raw_evidence,
    verify_raw_evidence,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
from incident_platform.ingestion.service import EvidenceIngestionService
from incident_platform.persistence.raw_evidence_store import RawEvidenceFileStore, _SavedEvidenceRow
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.scheduler import SUBMISSION_REJECTED


def make_evidence_submission():
    run = next(value for value in evidence_delivery_cases() if value.condition == BASE_REPORTS)
    submission = run.submissions[0]
    key = RawSelectionKey(run_id=submission.run_id, incident_id="raw-incident",
                          selection_id="complete", selection_policy_id="include_all_saved_evidence")
    return submission, key


async def test_saved_evidence_is_readable_after_restart(tmp_path, monkeypatch):
    submission, key = make_evidence_submission()
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("B1 evidence storage must not create incident state"))
    store = RawEvidenceFileStore(tmp_path / "raw-authority", key)
    assert (await EvidenceIngestionService(store).submit(submission)).status == "accepted"
    scope = bind_raw_evidence(key, store)
    original = verify_raw_evidence(scope, store)
    restarted = RawEvidenceFileStore(tmp_path / "raw-authority", key)
    assert verify_raw_evidence(scope, restarted) == original
    assert restarted.accepted == store.accepted
    later = replace(submission, event_id="later-delivery", sequence=submission.sequence + 1)
    assert (await EvidenceIngestionService(restarted).submit(later)).status == "duplicate"
    assert len(restarted.accepted) == 1
    assert restarted.accepted[0].delivery.event_id == submission.event_id


async def test_source_store_rejects_uncertain_or_mismatched_checkpoint_rows(tmp_path):
    submission, key = make_evidence_submission()
    directory = tmp_path / "raw-authority"
    store = RawEvidenceFileStore(directory, key)
    await EvidenceIngestionService(store).submit(submission)
    changed = key.model_copy(update={"run_id": "other-run"})
    with pytest.raises(CheckpointConflictError):
        RawEvidenceFileStore(directory, changed)
    (directory / "00000001.evidence.writing").write_bytes(b"uncertain")
    with pytest.raises(CheckpointConflictError):
        store.resolve_selection(key)


async def test_evidence_store_rejects_a_changed_row_number(tmp_path):
    submission, key = make_evidence_submission()
    directory = tmp_path / "raw-authority"
    store = RawEvidenceFileStore(directory, key)
    await EvidenceIngestionService(store).submit(submission)
    # Sequence tampering is refused even if the row remains syntactically valid.
    original = (directory / "00000000.evidence").read_text(encoding="utf-8")
    (directory / "00000000.evidence").write_text(
        original.replace('"sequence":0', '"sequence":1'), encoding="utf-8",
    )
    with pytest.raises(CheckpointConflictError):
        store.resolve_selection(key)


async def test_read_only_open_never_creates_folders_or_save_more_evidence(tmp_path):
    submission, key = make_evidence_submission()
    missing = tmp_path / "missing" / "raw-authority"
    with pytest.raises(CheckpointConflictError):
        RawEvidenceFileStore(missing, key, create=False)
    assert not missing.parent.exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CheckpointConflictError):
        RawEvidenceFileStore(empty, key, create=False)
    assert tuple(empty.iterdir()) == ()
    original = RawEvidenceFileStore(tmp_path / "original", key)
    await EvidenceIngestionService(original).submit(submission)
    read_only = RawEvidenceFileStore(tmp_path / "original", key, create=False)
    assert read_only.accepted == original.accepted
    before = tuple((path.name, path.read_bytes()) for path in sorted((tmp_path / "original").iterdir()))
    with pytest.raises(CheckpointConflictError):
        await EvidenceIngestionService(read_only).submit(submission)
    assert tuple((path.name, path.read_bytes()) for path in sorted((tmp_path / "original").iterdir())) == before


def test_evidence_store_rejects_symbolic_links_in_parent_paths(tmp_path):
    _, key = make_evidence_submission()
    target = tmp_path / "actual"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(CheckpointConflictError):
        RawEvidenceFileStore(alias / "raw", key)
    assert tuple(target.iterdir()) == ()


async def test_evidence_conflict_keeps_the_saved_record_and_its_first_delivery(tmp_path):
    submission, key = make_evidence_submission()
    store = RawEvidenceFileStore(tmp_path / "raw", key)
    service = EvidenceIngestionService(store)
    await service.submit(submission)
    before = store.accepted
    changed = replace(submission, evidence_input=submission.evidence_input.model_copy(update={"source_id": "different-source"}))
    result = await service.submit(changed)
    assert result.status == SUBMISSION_REJECTED and result.detail["code"] == EVIDENCE_ID_CONFLICT
    assert store.accepted == before


async def test_private_raw_row_revalidates_mutated_models_without_dropping_extra_attributes(tmp_path):
    submission, key = make_evidence_submission()
    store = RawEvidenceFileStore(tmp_path / "raw", key)
    await EvidenceIngestionService(store).submit(submission)
    document = strict_json_loads((tmp_path / "raw/00000000.evidence").read_bytes())
    assert isinstance(document, dict)
    assert "schema_version" not in document
    row = _SavedEvidenceRow.model_validate(document)
    with pytest.raises(ValidationError):
        _SavedEvidenceRow.model_validate({**document, "schema_version": "unexpected_format"})
    assert isinstance(row.record["entity_refs"], list)
    assert isinstance(row.record["processing_steps"], list)
    changed = row.model_copy(update={"sequence": "invalid"})
    with pytest.raises(ValidationError):
        _SavedEvidenceRow.model_validate(changed)
    row.__dict__["unregistered"] = "must-not-disappear"
    with pytest.raises(ValueError):
        _SavedEvidenceRow.model_validate(row)
