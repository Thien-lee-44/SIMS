"""Original B1 canonical ownership survives restart without constructing State."""

from dataclasses import replace

import pytest
from evidence_fixtures import evidence_fixture_runs
from pydantic import ValidationError

from incident_platform.contracts.raw_evidence import (
    RawSelectionKey,
    bind_raw_evidence,
    verify_raw_evidence,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.observed_raw_store import OwnedRawEvidenceStore, _RawCanonicalRow
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.ingestion.service import EvidenceIngestionService


def fixture():
    run = next(value for value in evidence_fixture_runs() if value.condition == "clean")
    submission = run.submissions[0]
    key = RawSelectionKey(run_id=submission.run_id, incident_id="raw-incident",
                          selection_id="complete", selection_policy_id="complete-canonical-ingestion",
                          selection_policy_version="1.0.0")
    return submission, key


async def test_original_raw_ingestion_is_readable_after_process_owner_restart(tmp_path, monkeypatch):
    submission, key = fixture()
    monkeypatch.setattr("incident_platform.state.assembly.create_initial_incident_state",
                        lambda **_: pytest.fail("raw canonical store must not construct State"))
    store = OwnedRawEvidenceStore(tmp_path / "raw-authority", key)
    assert (await EvidenceIngestionService(store).submit(submission)).status == "accepted"
    scope = bind_raw_evidence(key, store)
    original = verify_raw_evidence(scope, store)
    restarted = OwnedRawEvidenceStore(tmp_path / "raw-authority", key)
    assert verify_raw_evidence(scope, restarted) == original
    assert restarted.accepted == store.accepted
    later = replace(submission, event_id="later-delivery", sequence=submission.sequence + 1)
    assert (await EvidenceIngestionService(restarted).submit(later)).status == "duplicate"
    assert len(restarted.accepted) == 1
    assert restarted.accepted[0].delivery.event_id == submission.event_id


async def test_uncertain_row_or_other_selection_cannot_be_loaded_as_canonical_owner(tmp_path):
    submission, key = fixture()
    directory = tmp_path / "raw-authority"
    store = OwnedRawEvidenceStore(directory, key)
    await EvidenceIngestionService(store).submit(submission)
    changed = key.model_copy(update={"run_id": "other-run"})
    with pytest.raises(CheckpointConflictError):
        OwnedRawEvidenceStore(directory, changed)
    (directory / "00000001.evidence.pending").write_bytes(b"uncertain")
    with pytest.raises(CheckpointConflictError):
        store.resolve_selection(key)


async def test_canonical_payload_drift_is_rejected_without_importing_source_receipts(tmp_path):
    submission, key = fixture()
    directory = tmp_path / "raw-authority"
    store = OwnedRawEvidenceStore(directory, key)
    await EvidenceIngestionService(store).submit(submission)
    # Sequence tampering is refused even if the row remains syntactically valid.
    original = (directory / "00000000.evidence").read_text(encoding="utf-8")
    (directory / "00000000.evidence").write_text(
        original.replace('"sequence":0', '"sequence":1'), encoding="utf-8",
    )
    with pytest.raises(CheckpointConflictError):
        store.resolve_selection(key)


async def test_read_only_open_never_creates_authority_or_registers_more_evidence(tmp_path):
    submission, key = fixture()
    missing = tmp_path / "missing" / "raw-authority"
    with pytest.raises(CheckpointConflictError):
        OwnedRawEvidenceStore(missing, key, create=False)
    assert not missing.parent.exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CheckpointConflictError):
        OwnedRawEvidenceStore(empty, key, create=False)
    assert tuple(empty.iterdir()) == ()
    original = OwnedRawEvidenceStore(tmp_path / "original", key)
    await EvidenceIngestionService(original).submit(submission)
    read_only = OwnedRawEvidenceStore(tmp_path / "original", key, create=False)
    assert read_only.accepted == original.accepted
    before = tuple((path.name, path.read_bytes()) for path in sorted((tmp_path / "original").iterdir()))
    with pytest.raises(CheckpointConflictError):
        await EvidenceIngestionService(read_only).submit(submission)
    assert tuple((path.name, path.read_bytes()) for path in sorted((tmp_path / "original").iterdir())) == before


def test_raw_authority_refuses_symbolic_link_ancestors_before_creating_files(tmp_path):
    _, key = fixture()
    target = tmp_path / "actual"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(CheckpointConflictError):
        OwnedRawEvidenceStore(alias / "raw", key)
    assert tuple(target.iterdir()) == ()


async def test_conflict_preserves_original_canonical_content_and_first_delivery(tmp_path):
    submission, key = fixture()
    store = OwnedRawEvidenceStore(tmp_path / "raw", key)
    service = EvidenceIngestionService(store)
    await service.submit(submission)
    before = store.accepted
    changed = replace(submission, evidence_input=submission.evidence_input.model_copy(update={"source_id": "different-source"}))
    result = await service.submit(changed)
    assert result.status == "rejected" and result.detail["code"] == "EVIDENCE_ID_CONFLICT"
    assert store.accepted == before


async def test_private_raw_row_revalidates_mutated_models_without_dropping_extra_attributes(tmp_path):
    submission, key = fixture()
    store = OwnedRawEvidenceStore(tmp_path / "raw", key)
    await EvidenceIngestionService(store).submit(submission)
    document = strict_json_loads((tmp_path / "raw/00000000.evidence").read_bytes())
    row = _RawCanonicalRow.model_validate(document)
    assert isinstance(row.record["entity_refs"], list)
    assert isinstance(row.record["provenance"], list)
    changed = row.model_copy(update={"sequence": "invalid"})
    with pytest.raises(ValidationError):
        _RawCanonicalRow.model_validate(changed)
    row.__dict__["unregistered"] = "must-not-disappear"
    with pytest.raises(ValueError):
        _RawCanonicalRow.model_validate(row)
