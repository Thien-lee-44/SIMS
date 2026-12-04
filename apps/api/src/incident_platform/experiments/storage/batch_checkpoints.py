"""Check earlier saved campaigns and compare the records of a running attempt."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.settings import ObservedNativeConfig, ObservedNativePlan
from incident_platform.experiments.storage.archive import (
    COMPARISON_ATTEMPT,
    COMPARISON_RESULT,
    CheckSavedAttempt,
    InspectedObservedArchive,
    ObservedNativeAttempt,
    SavedComparisonAttempt,
    SelectedB4AttemptPayload,
    SourceLoader,
    UnfinishedCaseAttempt,
    _check_finished_attempts,
    _inspect_observed_archive,
    _inventory,
    _load_observed_archive_manifest,
)
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    _export_files,
    _json_bytes,
)
from incident_platform.experiments.storage.checkpoint_checks import (
    SavedRunCheckpoint,
    _Receipt,
)
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
from incident_platform.experiments.storage.publish_files import list_archive_files
from incident_platform.experiments.storage.run_records import RUN_UNRESOLVED, STATE_SAVE_UNCONFIRMED
from incident_platform.sop.source_profile import reuse_case_source_checks

ObservedCheckpoint = SavedRunCheckpoint[InspectedObservedArchive]


def observed_checkpoint_directory(authority_directory: Path, plan: ObservedNativePlan) -> Path:
    return authority_directory / "campaign-checkpoints" / hash_bytes(write_model_json(plan))


def _original_payload_fields(attempt: ObservedNativeAttempt) -> dict[str, object]:
    return {
        "record": attempt.record, "scenario": attempt.scenario, "action_trace": attempt.action_trace,
        "ingestion_trace": attempt.ingestion_trace, "auxiliary_traces": attempt.auxiliary_traces,
        "execution": attempt.execution, "inputs": {key: raw.decode() for key, raw in attempt.inputs.items()},
        "role_history_files": {key: raw.decode() for key, raw in attempt.role_history_files.items()},
        "decision_files": {key: raw.decode() for key, raw in attempt.decision_files.items()},
    }


def attempt_payload(attempt: ObservedNativeAttempt) -> SavedComparisonAttempt:
    return SavedComparisonAttempt.model_validate(
        _original_payload_fields(attempt) | {"schema_id": COMPARISON_ATTEMPT}
    )


def selected_b4_attempt_payload(attempt: ObservedNativeAttempt) -> SelectedB4AttemptPayload:
    return SelectedB4AttemptPayload.model_validate(_original_payload_fields(attempt))


def check_attempt_progress(before: UnfinishedCaseAttempt, after: UnfinishedCaseAttempt) -> None:
    for name in ("incident_id", "ingestion_trace_id", "execution_id", "started_at", "scenario"):
        if getattr(before, name) != getattr(after, name):
            raise CheckpointConflictError("The unfinished attempt changed its IDs or source.")
    if before.reservation.model_copy(update={"usage": after.reservation.usage}) != after.reservation:
        raise CheckpointConflictError("original dispatch reservation changed")
    if before.initial_saved_state_id is not None and before.initial_saved_state_id != after.initial_saved_state_id:
        raise CheckpointConflictError("The saved starting state ID changed.")
    for name in ("inputs", "role_history_files", "decision_files"):
        for key, raw in getattr(before, name).items():
            # The execution row advances; immutable event rows keep its history.
            if name == "role_history_files" and key == "role/execution.json":
                continue
            if getattr(after, name).get(key) != raw:
                raise CheckpointConflictError("original saved artifact changed")
    for name in ("action_trace", "ingestion_trace"):
        old, new = getattr(before, name), getattr(after, name)
        if old is not None and (
            new is None
            or old.model_copy(update={"events": (), "trace_status": "open"})
            != new.model_copy(update={"events": (), "trace_status": "open"})
            or new.events[:len(old.events)] != old.events
        ):
            raise CheckpointConflictError("original trace identity/prefix changed")
    old, new = before.execution, after.execution
    if old is None:
        if new is not None and any(call.result is not None for call in new.call_prefix):
            raise CheckpointConflictError("observed result requires an earlier private reservation")
    else:
        if new is None or (old.run_id, old.incident_id) != (new.run_id, new.incident_id):
            raise CheckpointConflictError("original execution disappeared")
        a, b = old.call_prefix, new.call_prefix
        if len(b) < len(a) or len(b) > len(a) + 1:
            raise CheckpointConflictError("call reservations must advance one at a time")
        for left, right in zip(a, b):
            if left.request != right.request or left.scope != right.scope or (left.result is not None and left != right):
                raise CheckpointConflictError("original request/result changed")
            if left.result is None and len(b) != len(a):
                raise CheckpointConflictError("unknown original call cannot be bypassed")
        if len(b) > len(a) and b[-1].result is not None:
            raise CheckpointConflictError("dispatch must first reserve an unobserved result")
        for name in ("tools", "source_receipts"):
            prior, current = getattr(old, name), getattr(new, name)
            if current[:len(prior)] != prior:
                raise CheckpointConflictError("original source/tool prefix changed")
        for name in ("candidate", "acceptance", "planning_call_id", "verifier_call_id"):
            prior = getattr(old, name)
            if prior is not None and prior != getattr(new, name):
                raise CheckpointConflictError("original acceptance observation changed")
    if before.completed_attempt is not None and before.completed_attempt != after.completed_attempt:
        raise CheckpointConflictError("original completed payload changed")


def observed_progress(previous: ObservedCheckpoint | None, current: InspectedObservedArchive) -> None:
    manifest = current.manifest
    if previous is None:
        if manifest.checkpoint_sequence != 0 or current.attempts or manifest.in_flight is not None:
            raise CheckpointConflictError("The progress store must start with the exact plan before it runs.")
        return
    prior = previous.verified
    if manifest.checkpoint_sequence != previous.sequence + 1 or manifest.parent_manifest_sha256 != previous.manifest_sha256 or manifest.plan != prior.manifest.plan:
        raise CheckpointConflictError("checkpoint changed original parent/plan")
    for key, raw in prior.content.items():
        if key != MANIFEST_PATH and current.content.get(key) != raw:
            raise CheckpointConflictError("checkpoint rewrote an immutable archive artifact")
    if manifest.runs[:len(prior.manifest.runs)] != prior.manifest.runs:
        raise CheckpointConflictError("original attempt inventory changed")
    added = current.attempts[len(prior.attempts):]
    old, new = prior.manifest.in_flight, manifest.in_flight
    if old is None:
        if added or new is None or new.execution is not None or new.completed_attempt is not None or new.stage != "reserved":
            raise CheckpointConflictError("new work must begin with an empty original reservation")
    elif new is not None:
        if added:
            raise CheckpointConflictError("An attempt cannot be published while it is still in progress.")
        check_attempt_progress(old, new)
    elif len(added) != 1 or old.completed_attempt is None or attempt_payload(added[0]) != old.completed_attempt:
        raise CheckpointConflictError("publication requires the privately saved original completed payload")


@dataclass
class _SavedCampaignRead:
    authority: Path
    plan: ObservedNativePlan
    parent: ObservedCheckpoint | None
    original_tail: ObservedCheckpoint | None = None


def _head_attempt(parent: ObservedCheckpoint, run_id: str) -> UnfinishedCaseAttempt | ObservedNativeAttempt:
    for attempt in parent.verified.attempts:
        if attempt.record.run_id == run_id:
            return attempt
    unfinished_attempt = parent.verified.manifest.in_flight
    if unfinished_attempt is not None and unfinished_attempt.reservation.run_id == run_id:
        return unfinished_attempt
    raise CheckpointConflictError("candidate has no original reservation in the verified parent")


_active_cold_origin: ContextVar[_SavedCampaignRead | None] = ContextVar(
    "checked_batch_root", default=None,
)


@contextmanager
def _use_cold_origin(authority: Path, plan: ObservedNativePlan,
                     prior: ObservedCheckpoint | None) -> Iterator[_SavedCampaignRead]:
    # Reuse a predecessor that has already passed verification in this read.
    scope = _SavedCampaignRead(authority.resolve(), plan, prior)
    token = _active_cold_origin.set(scope)
    try:
        yield scope
    finally:
        scope.parent = None
        scope.original_tail = None
        _active_cold_origin.reset(token)


def _prior_cold_original(authority: Path, plan: ObservedNativePlan,
                         run_id: str) -> UnfinishedCaseAttempt | ObservedNativeAttempt | None:
    scope = _active_cold_origin.get()
    if scope is None or scope.parent is None:
        return None
    if scope.plan != plan or scope.authority != authority.resolve():
        return None
    previous = scope.parent
    manifest = previous.verified.manifest
    path = MANIFEST_PATH
    original: UnfinishedCaseAttempt | ObservedNativeAttempt | None = None
    for ref, saved in zip(manifest.runs, previous.verified.attempts, strict=True):
        if saved.record.run_id == run_id:
            if saved.record.execution_status == RUN_UNRESOLVED or saved.record.state_commit_status == STATE_SAVE_UNCONFIRMED:
                return None
            path, original = ref, saved
            break
    if original is None:
        unfinished_attempt = manifest.in_flight
        if (unfinished_attempt is None or unfinished_attempt.reservation.run_id != run_id
            or unfinished_attempt.completed_attempt is None
            or unfinished_attempt.completed_attempt.record.execution_status == RUN_UNRESOLVED
            or unfinished_attempt.completed_attempt.record.state_commit_status == STATE_SAVE_UNCONFIRMED):
            return None
        original = unfinished_attempt

    _require_cold_origin_file(authority, plan, previous, path)
    return original


def _require_cold_origin_file(authority: Path, plan: ObservedNativePlan,
                              checkpoint: ObservedCheckpoint, path: str) -> None:
    # Verify the selected bytes at consumption, in addition to the final
    # full audit of the private receipt generation.
    previous = checkpoint
    manifest = previous.verified.manifest
    expected_receipt = _Receipt(
        sequence=previous.sequence, directory=str(previous.directory),
        manifest_sha256=previous.manifest_sha256,
        parent_manifest_sha256=manifest.parent_manifest_sha256,
        plan_sha256=hash_bytes(write_model_json(plan)),
    )
    receipt = authority / f"{previous.sequence:08d}.commit"
    if (receipt.read_bytes() != _json_bytes(expected_receipt.model_dump(mode="json"))
        or (previous.directory / path).read_bytes() != previous.verified.content[path]):
        raise CheckpointConflictError("prior cold origin receipt or payload changed")


def _scoped_tail_original(authority: Path, plan: ObservedNativePlan, run_id: str,
                          ) -> UnfinishedCaseAttempt | ObservedNativeAttempt | None:
    scope = _active_cold_origin.get()
    if scope is None or scope.plan != plan or scope.authority != authority.resolve():
        return None
    if scope.original_tail is None:
        # Runs cannot disappear along an authenticated private chain: they
        # stay unfinished under the same ID or be saved as finished runs.
        # Exhaust the stream once, keeping only its last original archive.
        for value in _private_chain(authority, plan):
            scope.original_tail = value
    tail = scope.original_tail
    if tail is None:
        raise CheckpointConflictError("cold audit has no private original")
    original = _head_attempt(tail, run_id)
    path = MANIFEST_PATH
    if isinstance(original, ObservedNativeAttempt):
        path = next(ref for ref, attempt in zip(tail.verified.manifest.runs,
                    tail.verified.attempts, strict=True) if attempt.record.run_id == run_id)
    _require_cold_origin_file(authority, plan, tail, path)
    return original


def _private_chain(authority_directory: Path, plan: ObservedNativePlan, *,
                   reuse_structure: bool = True) -> Iterator[ObservedCheckpoint]:
    """Stream independently checked receipts; exhaust before trusting the result."""
    root = authority_directory.resolve()
    names = _export_files(root) - {".coordinator.lock"}
    if names != {f"{index:08d}.commit" for index in range(len(names))}:
        raise CheckpointConflictError("private original receipt chain has a gap/unknown file")
    receipt_bytes = {name: (root / name).read_bytes() for name in names}
    # Each receipt refers to the same plan; every scan still checks current bytes.
    plan_digest = hash_bytes(write_model_json(plan)) if names else None
    previous: ObservedCheckpoint | None = None
    for index in range(len(names)):
        row = _Receipt.model_validate(strict_json_loads(receipt_bytes[f"{index:08d}.commit"]))
        directory = Path(row.directory)
        if not directory.is_absolute() or directory.resolve().is_relative_to(root) or root.is_relative_to(directory.resolve()):
            raise CheckpointConflictError("private authority and archive must remain separate")
        if row.sequence != index or row.plan_sha256 != plan_digest or row.parent_manifest_sha256 != (previous.manifest_sha256 if previous else None):
            raise CheckpointConflictError("private receipt differs from original plan/parent")
        files = list_archive_files(directory, expected_kind=COMPARISON_RESULT, expected_entry=MANIFEST_PATH)
        content = {name: (directory / name).read_bytes() for name in files}
        final_path = directory / FINAL_RESULT_NAME
        final_record = final_path.read_bytes() if final_path.is_file() else None
        if final_record is not None and index != len(names) - 1:
            raise CheckpointConflictError("a final comparison cannot have a later checkpoint")
        if hash_bytes(content[MANIFEST_PATH]) != row.manifest_sha256:
            raise CheckpointConflictError("original manifest differs from private receipt")
        manifest = _load_observed_archive_manifest(content[MANIFEST_PATH])
        entries = {entry.path: entry.sha256 for entry in manifest.artifact_index}
        prefix = previous.verified if reuse_structure and previous is not None else None
        old_index = {entry.path: entry.sha256 for entry in prefix.manifest.artifact_index} if prefix else {}
        # Read the files from disk. Reuse checks on the exact
        # bytes with the same digest independently verified one generation ago.
        unchanged = {path for path, digest in entries.items()
                     if old_index.get(path) == digest and path in content
                     and prefix is not None and prefix.content.get(path) == content[path]}
        if manifest.plan != plan or set(entries) != files - {MANIFEST_PATH} or any(
            hash_bytes(content[path]) != digest for path, digest in entries.items() if path not in unchanged
        ):
            raise CheckpointConflictError("private original archive inventory differs")
        old_runs = dict(zip(prefix.manifest.runs, prefix.attempts, strict=True)) if prefix else {}
        attempts = tuple(
            old_runs[path] if path in unchanged and path in old_runs else
            SavedComparisonAttempt.model_validate(strict_json_loads(content[path])).restored()
            for path in manifest.runs
        )
        verified = InspectedObservedArchive(manifest, attempts, content, final_record)
        _inventory(plan, verified.attempts, manifest.in_flight)
        if final_record is not None:
            _check_finished_attempts(plan, verified.attempts, manifest.in_flight)
        observed_progress(previous, verified)
        archive_files = verified.file_bytes
        if _export_files(directory) != archive_files.keys() or any(
            (directory / path).read_bytes() != raw for path, raw in archive_files.items()
        ):
            raise CheckpointConflictError("private original archive changed while reading")
        previous = SavedRunCheckpoint(directory, row.manifest_sha256, index, verified)
        yield previous
    if _export_files(root) - {".coordinator.lock"} != names or any((root / path).read_bytes() != raw for path, raw in receipt_bytes.items()):
        raise CheckpointConflictError("private receipt chain changed while reading")


def _find_private_observed_attempt(authority_directory: Path, plan: ObservedNativePlan,
                                   run_id: str, *, reuse_structure: bool) -> UnfinishedCaseAttempt | ObservedNativeAttempt:
    chain = _private_chain(observed_checkpoint_directory(authority_directory, plan), plan,
                           reuse_structure=reuse_structure)
    original: UnfinishedCaseAttempt | ObservedNativeAttempt | None = None
    for checkpoint in chain:
        attempt = next((value for value in checkpoint.verified.attempts
                        if value.record.run_id == run_id), None)
        if attempt is not None:
            original = attempt
        else:
            unfinished_attempt = checkpoint.verified.manifest.in_flight
            if unfinished_attempt is not None and unfinished_attempt.reservation.run_id == run_id:
                original = unfinished_attempt
    # A match does not exempt any later receipt or the final generation check.
    if original is not None:
        return original
    raise CheckpointConflictError("original attempt has no installed private reservation")


def read_private_observed_attempt(authority_directory: Path, plan: ObservedNativePlan,
                                  run_id: str) -> UnfinishedCaseAttempt | ObservedNativeAttempt:
    # Public reads must return independent parsed values, including deeply
    # immutable fields (such as read-only Digital Twin attributes) that cannot be deep-copied.
    return _find_private_observed_attempt(authority_directory, plan, run_id, reuse_structure=False)


async def inspect_private_observed_checkpoint(authority_directory: Path, plan: ObservedNativePlan,
    *, source: SourceLoader, check_run_artifacts: CheckSavedAttempt,
) -> ObservedCheckpoint | None:
    """Inspect the saved files without taking locks, creating files or replaying a run."""
    directory = observed_checkpoint_directory(authority_directory, plan)
    if not directory.exists():
        return None
    with reuse_case_source_checks():
        identities: list[tuple[int, str, Path]] = []
        final = None
        with _use_cold_origin(directory, plan, None) as audit:
            for value in _private_chain(directory, plan):
                identities.append((value.sequence, value.manifest_sha256, value.directory))
                audit.parent = final
                # Reuse only exact settled prefix bytes from this same cold audit.
                checked = await _inspect_observed_archive(value.directory, expected_plan=plan,
                    source=source, check_run_artifacts=check_run_artifacts,
                    authenticated_parent=final.verified if final is not None else None,
                    reverify_unresolved_parent=True, checked_archive=value.verified)
                final = SavedRunCheckpoint(value.directory, value.manifest_sha256, value.sequence, checked)
            tail = audit.original_tail
            if tail is not None and (final is None or final.sequence != tail.sequence
                                     or final.manifest_sha256 != tail.manifest_sha256
                                     or final.directory != tail.directory):
                raise CheckpointConflictError("cold origin generation differs from independently verified head")
        # Exhaust the independent structural pass. Keep only receipt identities,
        # never a second in-memory copy of all cumulative archive payloads.
        repeated = [(value.sequence, value.manifest_sha256, value.directory)
                    for value in _private_chain(directory, plan)]
        if repeated != identities:
            raise CheckpointConflictError("private checkpoint changed during read-only inspection")
        return final


async def verify_private_observed_origin(authority_directory: Path, plan: ObservedNativePlan,
                                         config: ObservedNativeConfig, attempt: ObservedNativeAttempt) -> None:
    if config not in plan.configs or attempt.record.config_id != config.config_id:
        raise CheckpointConflictError("original attempt differs from private saved plan")
    # This synchronous comparison neither returns nor mutates the parsed original.
    authority = observed_checkpoint_directory(authority_directory, plan)
    original = _prior_cold_original(authority, plan, attempt.record.run_id)
    if original is None:
        original = _scoped_tail_original(authority, plan, attempt.record.run_id)
    if original is None:
        original = _find_private_observed_attempt(
            authority_directory, plan, attempt.record.run_id, reuse_structure=True,
        )
    verify_observed_original_payload(original, attempt)


def verify_observed_original_payload(
    original: UnfinishedCaseAttempt | ObservedNativeAttempt, attempt: ObservedNativeAttempt,
) -> None:
    """Compare the candidate with the separately saved original."""
    payload = attempt_payload(attempt)
    if isinstance(original, ObservedNativeAttempt):
        if attempt_payload(original) != payload:
            raise CheckpointConflictError("archive differs from privately completed original attempt")
        return
    if original.completed_attempt is not None:
        if original.completed_attempt != payload:
            raise CheckpointConflictError("archive differs from original completion awaiting publication")
        return
    _verify_attempt_progress(original, payload)


def check_selected_b4_against_progress(original: UnfinishedCaseAttempt, attempt: ObservedNativeAttempt) -> None:
    if original.completed_attempt is not None:
        raise CheckpointConflictError("selected B4 results cannot use a completed campaign checkpoint")
    _verify_attempt_progress(original, selected_b4_attempt_payload(attempt))


def _verify_attempt_progress(
    original: UnfinishedCaseAttempt,
    payload: SavedComparisonAttempt | SelectedB4AttemptPayload,
) -> None:
    record = payload.record
    if (record.config_id, record.run_id, record.trace_id, record.incident_id,
        record.ingestion_trace_id, record.retry_of_run_id, record.started_at) != (
        original.reservation.config_id, original.reservation.run_id, original.reservation.trace_id,
        original.incident_id, original.ingestion_trace_id, original.reservation.retry_of_run_id,
        original.started_at):
        raise CheckpointConflictError("completion changed original reserved identity")
    if (payload.auxiliary_traces or payload.execution != original.execution or payload.scenario != original.scenario
        or payload.action_trace != original.action_trace or payload.ingestion_trace != original.ingestion_trace
        or payload.inputs != original.inputs or payload.role_history_files != original.role_history_files
        or payload.decision_files != original.decision_files):
        raise CheckpointConflictError("completion contains observations absent from original private checkpoints")
