"""Application-installed saved history, exact target and unchanged replay rules."""

import json
from dataclasses import replace

import pytest
from incident_state_test_data import delta, fire_history, initial_state

from incident_platform.contracts.errors import INCIDENT_ID_MISMATCH, RUN_ID_MISMATCH
from incident_platform.contracts.strict_json import DUPLICATE_JSON_KEY
from incident_platform.state import (
    StateDelta,
    StateReplayError,
    parse_saved_state,
    replay_state_deltas,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.rebuild import (
    CommittedHistoryUnavailable,
    CommittedSavedState,
    StateRebuilder,
)
from incident_platform.state.saved_state_hash import hash_saved_state


class SavedHistory:
    """Synthetic independently installed source, not a production trust adapter."""

    def __init__(self, version: int = 3) -> None:
        self.history = fire_history()
        state = replay_state_deltas(initial_state(), self.history[:version]).state
        saved_state = parse_saved_state({
            "schema_id": "saved_incident_state",
            "saved_state_id": "saved_state_at_start", "saved_at": "2026-10-24T10:00:00Z",
            "state_binding": bind_incident_state(state),
            "delta_contract": {"schema_id": "state_delta",
                               "change_rule": "update_open_incident"},
            "checkpoint": {"kind": "delta", "delta_id": self.history[version-1].delta_id}
                          if version else {"kind": "initial"},
            "state": state,
        })
        self.records = [CommittedSavedState(
            json.dumps(saved_state.model_dump(mode="json")).encode(), hash_saved_state(saved_state),
            saved_state.state_binding, saved_state.delta_contract, saved_state.checkpoint,
        )]
        self.checkpoints = [self.history[version-1]] if version else []
        self.suffix = self.history[version:]
        self.calls: list[str] = []
        self.unavailable: str | None = None

    def _called(self, stage: str) -> None:
        self.calls.append(stage)
        if stage == self.unavailable:
            raise CommittedHistoryUnavailable("private backend detail")

    def saved_state_records(self, saved_state_id: str) -> list[CommittedSavedState]:
        self._called("saved_state")
        assert saved_state_id == "saved_state_at_start"
        return self.records

    def checkpoint_deltas(self, binding: StateBinding, delta_id: str) -> list[StateDelta]:
        self._called("checkpoint")
        return self.checkpoints

    def suffix_deltas(self, root: StateBinding, target: StateBinding) -> list[StateDelta]:
        self._called("suffix")
        return self.suffix


def target(version: int = 6) -> StateBinding:
    return bind_incident_state(replay_state_deltas(initial_state(), fire_history()[:version]).state)


def error(source: SavedHistory, binding: StateBinding | None = None) -> StateReplayError:
    with pytest.raises(StateReplayError) as raised:
        StateRebuilder(source).rebuild("saved_state_at_start", binding or target())
    return raised.value


@pytest.mark.parametrize("root", range(7))
def test_every_committed_root_reconstructs_the_same_exact_target(root: int) -> None:
    source = SavedHistory(root)
    result = StateRebuilder(source).rebuild("saved_state_at_start", target())
    assert result.state_hash.value == target().state_hash.value
    assert result.state.state_version == 6
    assert result.applied_deltas == 6-root
    assert source.calls == ["saved_state", *(["checkpoint"] if root else []), "suffix"]


@pytest.mark.parametrize("stage", ["saved_state", "checkpoint", "suffix"])
def test_trusted_source_unavailability_fails_closed_without_details(stage: str) -> None:
    source = SavedHistory()
    source.unavailable = stage
    failure = error(source)
    assert failure.violations[0].code == "SAVED_HISTORY_MISSING"
    assert "private" not in str(failure.to_dict())


@pytest.mark.parametrize("collection", ["records", "checkpoints"])
def test_absent_independent_anchor_or_checkpoint_is_not_trust(collection: str) -> None:
    source = SavedHistory()
    setattr(source, collection, [])
    assert error(source).violations[0].code == "SAVED_HISTORY_MISSING"


@pytest.mark.parametrize("field", ["saved_state_hash", "state_binding", "delta_contract", "checkpoint"])
def test_every_independent_anchor_component_is_compared(field: str) -> None:
    source = SavedHistory()
    record = source.records[0]
    other = SavedHistory(0).records[0]
    replacement: object = getattr(other, field)
    if field == "delta_contract":
        replacement = record.delta_contract.model_copy(update={"change_rule": "other"})
    source.records = [replace(record, **{field: replacement})]
    assert error(source).violations[0].code == "SAVED_STATE_HISTORY_MISMATCH"


def test_rebuild_rejects_a_different_saved_state_id() -> None:
    source = SavedHistory()
    record = source.records[0]
    document = json.loads(record.state_bytes)
    document["saved_state_id"] = "other_save"
    changed = parse_saved_state(document)
    source.records = [replace(record, state_bytes=json.dumps(document).encode(),
                              saved_state_hash=hash_saved_state(changed))]
    assert error(source).violations[0].code == "SAVED_STATE_HISTORY_MISMATCH"


def test_state_recovery_rejects_conflicting_saved_states_instead_of_picking_one() -> None:
    source = SavedHistory()
    source.records += SavedHistory(0).records
    assert error(source).violations[0].code == "SAVED_HISTORY_CONFLICT"
    assert source.calls == ["saved_state"]


def test_identical_saved_candidates_are_compatible() -> None:
    source = SavedHistory()
    source.records *= 2
    source.checkpoints *= 2
    assert StateRebuilder(source).rebuild("saved_state_at_start", target()).state.state_version == 6


@pytest.mark.parametrize("field,value", [
    ("delta_id", "different"), ("run_id", "other-run"), ("incident_id", "other-incident"),
])
def test_checkpoint_scope_and_identity_are_exact(field: str, value: str) -> None:
    source = SavedHistory()
    source.checkpoints = [
        delta(2, [{"op": "increment_routing_counter", "counter": "retrieval"}], **{field: value})
    ]
    assert error(source).violations[0].code == "SAVED_STATE_CHECKPOINT_MISMATCH"


def test_wrong_adjacent_checkpoint_version_is_rejected() -> None:
    source = SavedHistory()
    source.checkpoints = [source.history[1].model_copy(update={"delta_id": source.checkpoints[0].delta_id})]
    assert error(source).violations[0].code == "SAVED_STATE_CHECKPOINT_MISMATCH"


def test_incompatible_checkpoint_candidates_fail_without_first_selection() -> None:
    source = SavedHistory()
    source.checkpoints += [source.checkpoints[0].model_copy(update={"cause": "Different cause."})]
    assert error(source).violations[0].code == "SAVED_HISTORY_CONFLICT"


@pytest.mark.parametrize("field,value,code", [
    ("run_id", "another-run", RUN_ID_MISMATCH),
    ("incident_id", "another-incident", INCIDENT_ID_MISMATCH),
    ("state_version", 2, "REPLAY_TARGET_BEFORE_ROOT"),
])
def test_invalid_target_is_rejected_before_suffix_read(field: str, value: object, code: str) -> None:
    source = SavedHistory()
    assert error(source, target().model_copy(update={field: value})).violations[0].code == code
    assert source.calls == ["saved_state"]


@pytest.mark.parametrize("suffix,version,code", [
    ([], 6, "REPLAY_TARGET_NOT_REACHED"),
    ([3, 4], 6, "REPLAY_TARGET_NOT_REACHED"),
    ([3, 4, 5], 5, "REPLAY_TARGET_EXCEEDED"),
])
def test_complete_explicit_target_is_required(suffix: list[int], version: int, code: str) -> None:
    source = SavedHistory()
    source.suffix = [source.history[i] for i in suffix]
    assert error(source, target(version)).violations[0].code == code


def test_empty_suffix_is_valid_only_at_matching_root() -> None:
    source = SavedHistory()
    source.suffix = []
    assert StateRebuilder(source).rebuild("saved_state_at_start", target(3)).applied_deltas == 0
    wrong = target(3).model_copy(update={"state_hash": target(6).state_hash})
    assert error(source, wrong).violations[0].code == "REPLAY_HASH_MISMATCH"


@pytest.mark.parametrize("indices,code", [
    ([3, 5], "STATE_VERSION_GAP"), ([3, 3], "DUPLICATE_DELTA_ID"),
    ([4, 3, 5], "DELTA_OUT_OF_ORDER"), ([2, 3, 4], "STALE_DELTA"),
])
def test_existing_independent_history_errors_stay_the_same(indices: list[int], code: str) -> None:
    source = SavedHistory()
    source.suffix = [source.history[i] for i in indices]
    assert code in {v.code for v in error(source).violations}


def test_rebuild_rejects_a_bad_saved_state_id_before_reading() -> None:
    source = SavedHistory()
    with pytest.raises(StateReplayError):
        StateRebuilder(source).rebuild("", target())
    assert source.calls == []


def test_unexpected_backend_failure_is_not_relabelled_as_missing_or_unknown() -> None:
    class Broken(SavedHistory):
        def suffix_deltas(self, root: StateBinding, target: StateBinding) -> list[StateDelta]:
            raise RuntimeError("unexpected adapter failure")

    with pytest.raises(RuntimeError, match="unexpected adapter failure"):
        StateRebuilder(Broken()).rebuild("saved_state_at_start", target())


@pytest.mark.parametrize("field,value,path", [
    ("state_version", -1, ("target", "state_version")),
    ("schema_version", "unexpected_format", ("target", "schema_version")),
    ("schema_id", "other_schema", ("target", "schema_id")),
])
def test_nested_errors_point_to_the_containing_field(
    field: str, value: object, path: tuple[str, ...]
) -> None:
    failure = error(SavedHistory(), target().model_copy(update={field: value}))
    assert failure.violations[0].loc == path


@pytest.mark.parametrize("field,value,code", [
    ("saved_state_id", "", "string_pattern_mismatch"),
    ("schema_version", "unexpected_format", "extra_forbidden"),
    ("schema_id", "other_schema", "literal_error"),
])
def test_invalid_saved_states_report_their_original_codes_and_positions(
    field: str, value: object, code: str
) -> None:
    source = SavedHistory()
    document = json.loads(source.records[0].state_bytes)
    document[field] = value
    source.records = [replace(source.records[0], state_bytes=json.dumps(document).encode())]
    violation = error(source).violations[0]
    assert violation.loc == ("saved_states", 0, field)
    assert violation.code == code


def test_saved_history_and_checkpoint_errors_use_separate_limits() -> None:
    source = SavedHistory()
    source.records = [replace(source.records[0], state_binding=target().model_copy(
        update={"state_version": -1}
    ))]
    assert error(source).violations[0].loc == ("saved_states", 0, "state_binding", "state_version")
    source = SavedHistory()
    source.checkpoints = [source.checkpoints[0].model_copy(update={"delta_id": ""})]
    assert error(source).violations[0].loc == ("checkpoint", 0, "delta_id")


def test_saved_state_json_error_keeps_the_error_code_and_record_position() -> None:
    source = SavedHistory()
    source.records = [replace(source.records[0], state_bytes=b'{"a":0,"a":1}')]
    violation = error(source).violations[0]
    assert violation.code == DUPLICATE_JSON_KEY
    assert violation.loc == ("saved_states", 0)
