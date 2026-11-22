"""Application-installed retained history, exact target and unchanged replay rules."""

import json
from dataclasses import replace

import pytest
from state_fixtures import delta, fire_history, initial_state

from incident_platform.state import (
    StateDelta,
    StateReplayError,
    parse_state_snapshot,
    replay_state_deltas,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.reconstruction import (
    CommittedHistoryUnavailable,
    CommittedSnapshotRecord,
    StateReconstructionService,
)
from incident_platform.state.snapshot_canonical import hash_state_snapshot


class RetainedHistory:
    """Synthetic independently installed source, not a production trust adapter."""

    def __init__(self, version: int = 3) -> None:
        self.history = fire_history()
        state = replay_state_deltas(initial_state(), self.history[:version]).state
        snapshot = parse_state_snapshot({
            "schema_id": "state_snapshot", "schema_version": "1.0.0",
            "snapshot_id": "snapshot-test", "captured_at": "2026-10-24T10:00:00Z",
            "state_binding": bind_incident_state(state),
            "delta_contract": {"schema_id": "state_delta", "schema_version": "1.0.0",
                               "transition_rules_version": "state-transition-r1"},
            "checkpoint": {"kind": "delta", "delta_id": self.history[version-1].delta_id}
                          if version else {"kind": "initial"},
            "state": state,
        })
        self.records = [CommittedSnapshotRecord(
            json.dumps(snapshot.model_dump(mode="json")).encode(), hash_state_snapshot(snapshot),
            snapshot.state_binding, snapshot.delta_contract, snapshot.checkpoint,
        )]
        self.checkpoints = [self.history[version-1]] if version else []
        self.suffix = self.history[version:]
        self.calls: list[str] = []
        self.unavailable: str | None = None

    def _called(self, stage: str) -> None:
        self.calls.append(stage)
        if stage == self.unavailable:
            raise CommittedHistoryUnavailable("private backend detail")

    def snapshot_records(self, snapshot_id: str) -> list[CommittedSnapshotRecord]:
        self._called("snapshot")
        assert snapshot_id == "snapshot-test"
        return self.records

    def checkpoint_deltas(self, binding: StateBinding, delta_id: str) -> list[StateDelta]:
        self._called("checkpoint")
        return self.checkpoints

    def suffix_deltas(self, root: StateBinding, target: StateBinding) -> list[StateDelta]:
        self._called("suffix")
        return self.suffix


def target(version: int = 6) -> StateBinding:
    return bind_incident_state(replay_state_deltas(initial_state(), fire_history()[:version]).state)


def error(source: RetainedHistory, binding: StateBinding | None = None) -> StateReplayError:
    with pytest.raises(StateReplayError) as raised:
        StateReconstructionService(source).reconstruct("snapshot-test", binding or target())
    return raised.value


@pytest.mark.parametrize("root", range(7))
def test_every_committed_root_reconstructs_the_same_exact_target(root: int) -> None:
    source = RetainedHistory(root)
    result = StateReconstructionService(source).reconstruct("snapshot-test", target())
    assert result.state_hash.value == target().state_hash.value
    assert result.state.state_version == 6
    assert result.applied_deltas == 6-root
    assert source.calls == ["snapshot", *(["checkpoint"] if root else []), "suffix"]


@pytest.mark.parametrize("stage", ["snapshot", "checkpoint", "suffix"])
def test_trusted_source_unavailability_fails_closed_without_details(stage: str) -> None:
    source = RetainedHistory()
    source.unavailable = stage
    failure = error(source)
    assert failure.violations[0].code == "SNAPSHOT_TRUST_UNAVAILABLE"
    assert "private" not in str(failure.to_dict())


@pytest.mark.parametrize("collection", ["records", "checkpoints"])
def test_absent_independent_anchor_or_checkpoint_is_not_trust(collection: str) -> None:
    source = RetainedHistory()
    setattr(source, collection, [])
    assert error(source).violations[0].code == "SNAPSHOT_TRUST_UNAVAILABLE"


@pytest.mark.parametrize("field", ["snapshot_hash", "state_binding", "delta_contract", "checkpoint"])
def test_every_independent_anchor_component_is_compared(field: str) -> None:
    source = RetainedHistory()
    record = source.records[0]
    other = RetainedHistory(0).records[0]
    replacement: object = getattr(other, field)
    if field == "delta_contract":
        replacement = record.delta_contract.model_copy(update={"transition_rules_version": "other"})
    source.records = [replace(record, **{field: replacement})]
    assert error(source).violations[0].code == "UNTRUSTED_SNAPSHOT"


def test_requested_capture_id_cannot_be_substituted_by_another_retained_capture() -> None:
    source = RetainedHistory()
    record = source.records[0]
    document = json.loads(record.snapshot_json)
    document["snapshot_id"] = "another-capture"
    changed = parse_state_snapshot(document)
    source.records = [replace(record, snapshot_json=json.dumps(document).encode(),
                              snapshot_hash=hash_state_snapshot(changed))]
    assert error(source).violations[0].code == "UNTRUSTED_SNAPSHOT"


def test_conflicting_authoritative_snapshot_candidates_fail_without_first_selection() -> None:
    source = RetainedHistory()
    source.records += RetainedHistory(0).records
    assert error(source).violations[0].code == "SNAPSHOT_TRUST_AMBIGUOUS"
    assert source.calls == ["snapshot"]


def test_identical_retained_candidates_are_compatible() -> None:
    source = RetainedHistory()
    source.records *= 2
    source.checkpoints *= 2
    assert StateReconstructionService(source).reconstruct("snapshot-test", target()).state.state_version == 6


@pytest.mark.parametrize("field,value", [
    ("delta_id", "different"), ("run_id", "other-run"), ("incident_id", "other-incident"),
])
def test_checkpoint_scope_and_identity_are_exact(field: str, value: str) -> None:
    source = RetainedHistory()
    source.checkpoints = [
        delta(2, [{"op": "increment_routing_counter", "counter": "retrieval"}], **{field: value})
    ]
    assert error(source).violations[0].code == "SNAPSHOT_CHECKPOINT_MISMATCH"


def test_wrong_adjacent_checkpoint_version_is_rejected() -> None:
    source = RetainedHistory()
    source.checkpoints = [source.history[1].model_copy(update={"delta_id": source.checkpoints[0].delta_id})]
    assert error(source).violations[0].code == "SNAPSHOT_CHECKPOINT_MISMATCH"


def test_incompatible_checkpoint_candidates_fail_without_first_selection() -> None:
    source = RetainedHistory()
    source.checkpoints += [source.checkpoints[0].model_copy(update={"cause": "Different cause."})]
    assert error(source).violations[0].code == "SNAPSHOT_TRUST_AMBIGUOUS"


@pytest.mark.parametrize("field,value,code", [
    ("run_id", "another-run", "RUN_ID_MISMATCH"),
    ("incident_id", "another-incident", "INCIDENT_ID_MISMATCH"),
    ("state_version", 2, "REPLAY_TARGET_BEFORE_ROOT"),
])
def test_invalid_target_is_rejected_before_suffix_read(field: str, value: object, code: str) -> None:
    source = RetainedHistory()
    assert error(source, target().model_copy(update={field: value})).violations[0].code == code
    assert source.calls == ["snapshot"]


@pytest.mark.parametrize("suffix,version,code", [
    ([], 6, "REPLAY_TARGET_NOT_REACHED"),
    ([3, 4], 6, "REPLAY_TARGET_NOT_REACHED"),
    ([3, 4, 5], 5, "REPLAY_TARGET_EXCEEDED"),
])
def test_complete_explicit_target_is_required(suffix: list[int], version: int, code: str) -> None:
    source = RetainedHistory()
    source.suffix = [source.history[i] for i in suffix]
    assert error(source, target(version)).violations[0].code == code


def test_empty_suffix_is_valid_only_at_matching_root() -> None:
    source = RetainedHistory()
    source.suffix = []
    assert StateReconstructionService(source).reconstruct("snapshot-test", target(3)).applied_deltas == 0
    wrong = target(3).model_copy(update={"state_hash": target(6).state_hash})
    assert error(source, wrong).violations[0].code == "REPLAY_HASH_MISMATCH"


@pytest.mark.parametrize("indices,code", [
    ([3, 5], "STATE_VERSION_GAP"), ([3, 3], "DUPLICATE_DELTA_ID"),
    ([4, 3, 5], "DELTA_OUT_OF_ORDER"), ([2, 3, 4], "STALE_DELTA"),
])
def test_existing_independent_history_diagnostics_are_preserved(indices: list[int], code: str) -> None:
    source = RetainedHistory()
    source.suffix = [source.history[i] for i in indices]
    assert code in {v.code for v in error(source).violations}


def test_malformed_capture_id_is_rejected_before_storage_access() -> None:
    source = RetainedHistory()
    with pytest.raises(StateReplayError):
        StateReconstructionService(source).reconstruct("", target())
    assert source.calls == []


def test_unexpected_backend_failure_is_not_relabelled_as_missing_or_unknown() -> None:
    class Broken(RetainedHistory):
        def suffix_deltas(self, root: StateBinding, target: StateBinding) -> list[StateDelta]:
            raise RuntimeError("unexpected adapter failure")

    with pytest.raises(RuntimeError, match="unexpected adapter failure"):
        StateReconstructionService(Broken()).reconstruct("snapshot-test", target())


@pytest.mark.parametrize("field,value,path", [
    ("state_version", -1, ("target", "state_version")),
    ("schema_version", "2.0.0", ("target", "schema_version")),
    ("schema_id", "other_schema", ("target", "schema_id")),
])
def test_nested_target_errors_retain_the_containing_boundary(
    field: str, value: object, path: tuple[str, ...]
) -> None:
    failure = error(RetainedHistory(), target().model_copy(update={field: value}))
    assert failure.violations[0].loc == path


@pytest.mark.parametrize("field,value,code", [
    ("snapshot_id", "", "string_pattern_mismatch"),
    ("schema_version", "2.0.0", "UNSUPPORTED_SCHEMA_VERSION"),
    ("schema_id", "other_schema", "UNKNOWN_SCHEMA_ID"),
])
def test_retained_snapshot_errors_keep_original_codes_and_indexed_paths(
    field: str, value: object, code: str
) -> None:
    source = RetainedHistory()
    document = json.loads(source.records[0].snapshot_json)
    document[field] = value
    source.records = [replace(source.records[0], snapshot_json=json.dumps(document).encode())]
    violation = error(source).violations[0]
    assert violation.loc == ("snapshots", 0, field)
    assert violation.code == code


def test_retained_anchor_and_checkpoint_errors_have_their_own_boundaries() -> None:
    source = RetainedHistory()
    source.records = [replace(source.records[0], state_binding=target().model_copy(
        update={"state_version": -1}
    ))]
    assert error(source).violations[0].loc == ("snapshots", 0, "state_binding", "state_version")
    source = RetainedHistory()
    source.checkpoints = [source.checkpoints[0].model_copy(update={"delta_id": ""})]
    assert error(source).violations[0].loc == ("checkpoint", 0, "delta_id")


def test_retained_strict_json_error_keeps_code_and_containing_snapshot() -> None:
    source = RetainedHistory()
    source.records = [replace(source.records[0], snapshot_json=b'{"a":0,"a":1}')]
    violation = error(source).violations[0]
    assert violation.code == "DUPLICATE_JSON_KEY"
    assert violation.loc == ("snapshots", 0)
