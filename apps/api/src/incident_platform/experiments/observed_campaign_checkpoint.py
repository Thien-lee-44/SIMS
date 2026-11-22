"""Private operational receipt authority for native observation campaigns.

Reading these receipts is deliberately independent of the archive's owner
callback: an exported archive must never authenticate its own call provenance.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.checkpoint_receipts import CheckpointBytes, OwnedCheckpoint, OwnedCheckpointStore, _Receipt
from incident_platform.experiments.export import MANIFEST_PATH, _export_files, _json_bytes
from incident_platform.experiments.observed_native_archive import (
    InspectedObservedArchive, ObservedAttemptPayload, ObservedB4DiagnosticAttemptPayload,
    ObservedNativeAttempt, ObservedPendingAttempt, OwnedArtifactVerifier, SourceLoader,
    _inspect_observed_archive, _inventory, _load_observed_archive_manifest, inspect_observed_archive,
)
from incident_platform.experiments.observed_native_records import ObservedNativeConfig, ObservedNativePlan, exact
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.sop.development_profile import memoize_development_source_inspection

ObservedCheckpoint = OwnedCheckpoint[InspectedObservedArchive]


def observed_checkpoint_directory(authority_directory: Path, plan: ObservedNativePlan) -> Path:
    return authority_directory / "campaign-checkpoints" / sha256(exact(plan)).hexdigest()


def _original_payload_fields(attempt: ObservedNativeAttempt) -> dict[str, object]:
    return dict(record=attempt.record, scenario=attempt.scenario, action_trace=attempt.action_trace,
        ingestion_trace=attempt.ingestion_trace, auxiliary_traces=attempt.auxiliary_traces,
        execution=attempt.execution, inputs={key: raw.decode() for key, raw in attempt.inputs.items()},
        journals={key: raw.decode() for key, raw in attempt.journals.items()},
        terminal_artifacts={key: raw.decode() for key, raw in attempt.terminal_artifacts.items()})


def attempt_payload(attempt: ObservedNativeAttempt) -> ObservedAttemptPayload:
    return ObservedAttemptPayload.model_validate(
        _original_payload_fields(attempt) | {"schema_id": "observed_native_attempt", "schema_version": "1.0.0"}
    )


def b4_diagnostic_attempt_payload(attempt: ObservedNativeAttempt) -> ObservedB4DiagnosticAttemptPayload:
    return ObservedB4DiagnosticAttemptPayload.model_validate(_original_payload_fields(attempt))


def pending_progress(before: ObservedPendingAttempt, after: ObservedPendingAttempt) -> None:
    for name in ("incident_id", "ingestion_trace_id", "execution_id", "reference_b3_run_id", "started_at", "scenario"):
        if getattr(before, name) != getattr(after, name):
            raise CheckpointConflictError("original pending identity/source changed")
    if before.reservation.model_copy(update={"usage": after.reservation.usage}) != after.reservation:
        raise CheckpointConflictError("original dispatch reservation changed")
    if before.initial_snapshot_id is not None and before.initial_snapshot_id != after.initial_snapshot_id:
        raise CheckpointConflictError("original initial State snapshot changed")
    for name in ("inputs", "journals", "terminal_artifacts"):
        for key, raw in getattr(before, name).items():
            # The execution row advances; immutable event rows retain its history.
            if name == "journals" and key == "role/execution.json":
                continue
            if getattr(after, name).get(key) != raw:
                raise CheckpointConflictError("original retained artifact changed")
    for name in ("action_trace", "ingestion_trace"):
        old, new = getattr(before, name), getattr(after, name)
        if old is not None:
            if new is None or old.model_copy(update={"events": (), "capture_status": "open"}) != new.model_copy(update={"events": (), "capture_status": "open"}) or new.events[:len(old.events)] != old.events:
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
            raise CheckpointConflictError("private owner must begin with the unexecuted exact plan")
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
            raise CheckpointConflictError("cannot publish and retain the same attempt")
        pending_progress(old, new)
    elif len(added) != 1 or old.completed_attempt is None or attempt_payload(added[0]) != old.completed_attempt:
        raise CheckpointConflictError("publication requires the privately retained original completed payload")


class _PrivateStructureIndex:
    def __init__(self) -> None:
        self.archives: dict[tuple[Path, int], InspectedObservedArchive] = {}
        self.bytes = 0

    def remember(self, key: tuple[Path, int], archive: InspectedObservedArchive) -> None:
        size = sum(len(data) for data in archive.content.values())
        if key not in self.archives and len(self.archives) < 64 and self.bytes + size <= 64 * 1024 * 1024:
            self.archives[key] = archive
            self.bytes += size


_private_structure_index: ContextVar[_PrivateStructureIndex | None] = ContextVar(
    "observed_private_structure_index", default=None,
)


@contextmanager
def index_private_checkpoint_structure() -> Iterator[None]:
    """Reuse only pure structure within one staged or receipt-store operation."""
    index = _PrivateStructureIndex()
    token = _private_structure_index.set(index)
    try:
        yield
    finally:
        index.archives.clear()
        _private_structure_index.reset(token)


@dataclass
class _VerifiedParentScope:
    authority: Path
    plan: ObservedNativePlan
    parent: ObservedCheckpoint | None
    original_tail: ObservedCheckpoint | None = None


_active_verified_parent: ContextVar[_VerifiedParentScope | None] = ContextVar(
    "dev30_active_verified_parent", default=None,
)


@contextmanager
def _use_verified_parent(
    authority: Path, plan: ObservedNativePlan, parent: ObservedCheckpoint,
) -> Iterator[None]:
    scope = _VerifiedParentScope(authority.resolve(), plan, parent)
    token = _active_verified_parent.set(scope)
    try:
        yield
    finally:
        scope.parent = None
        _active_verified_parent.reset(token)


def _head_attempt(parent: ObservedCheckpoint, run_id: str) -> ObservedPendingAttempt | ObservedNativeAttempt:
    for attempt in parent.verified.attempts:
        if attempt.record.run_id == run_id:
            return attempt
    pending = parent.verified.manifest.in_flight
    if pending is not None and pending.reservation.run_id == run_id:
        return pending
    raise CheckpointConflictError("candidate has no original reservation in the verified parent")


_active_cold_origin: ContextVar[_VerifiedParentScope | None] = ContextVar(
    "dev30_active_cold_origin", default=None,
)


@contextmanager
def _use_cold_origin(authority: Path, plan: ObservedNativePlan,
                     prior: ObservedCheckpoint | None) -> Iterator[_VerifiedParentScope]:
    # Separate from the hot writer trust model: this predecessor must have
    # independently passed cold verification in this exact audit.
    scope = _VerifiedParentScope(authority.resolve(), plan, prior)
    token = _active_cold_origin.set(scope)
    try:
        yield scope
    finally:
        scope.parent = None
        scope.original_tail = None
        _active_cold_origin.reset(token)


def _prior_cold_original(authority: Path, plan: ObservedNativePlan,
                         run_id: str) -> ObservedPendingAttempt | ObservedNativeAttempt | None:
    scope = _active_cold_origin.get()
    if scope is None or scope.parent is None:
        return None
    if scope.plan != plan or scope.authority != authority.resolve():
        return None
    previous = scope.parent
    manifest = previous.verified.manifest
    path = MANIFEST_PATH
    original: ObservedPendingAttempt | ObservedNativeAttempt | None = None
    for ref, retained in zip(manifest.runs, previous.verified.attempts, strict=True):
        if retained.record.run_id == run_id:
            if retained.record.execution_status == "unresolved" or retained.record.state_commit_status == "unresolved":
                return None
            path, original = ref, retained
            break
    if original is None:
        pending = manifest.in_flight
        if (pending is None or pending.reservation.run_id != run_id
            or pending.completed_attempt is None
            or pending.completed_attempt.record.execution_status == "unresolved"
            or pending.completed_attempt.record.state_commit_status == "unresolved"):
            return None
        original = pending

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
        plan_sha256=sha256(exact(plan)).hexdigest(),
    )
    receipt = authority / f"{previous.sequence:08d}.commit"
    if (receipt.read_bytes() != _json_bytes(expected_receipt.model_dump(mode="json"))
        or (previous.directory / path).read_bytes() != previous.verified.content[path]):
        raise CheckpointConflictError("prior cold origin receipt or payload changed")


def _scoped_tail_original(authority: Path, plan: ObservedNativePlan, run_id: str,
                          ) -> ObservedPendingAttempt | ObservedNativeAttempt | None:
    scope = _active_cold_origin.get()
    if scope is None or scope.plan != plan or scope.authority != authority.resolve():
        return None
    if scope.original_tail is None:
        # Runs cannot disappear along an authenticated private chain: they
        # remain pending under the same identity or publish as retained runs.
        # Exhaust the stream once, retaining only its last original archive.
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


class ObservedCheckpointStore(OwnedCheckpointStore[ObservedNativePlan, InspectedObservedArchive]):
    def __init__(self, authority_directory: Path, *, source: SourceLoader,
                 verify_owned_artifacts: OwnedArtifactVerifier) -> None:
        async def verify(directory: Path, plan: ObservedNativePlan) -> InspectedObservedArchive:
            return await inspect_observed_archive(directory, expected_plan=plan, source=source,
                                                  verify_owned_artifacts=verify_owned_artifacts)
        self._source = source
        self._owned = verify_owned_artifacts
        super().__init__(authority_directory, plan_bytes=exact, verify=verify,
            metadata=lambda value: CheckpointBytes(value.manifest.checkpoint_sequence,
                value.manifest.parent_manifest_sha256, value.content), progress=observed_progress)

    async def commit(self, directory: Path, *, plan: ObservedNativePlan,
                     parent: ObservedCheckpoint | None) -> ObservedCheckpoint:
        # All owner callbacks invoked by super().commit are inside its
        # coordinator lock; staging never shares this structural index.
        with index_private_checkpoint_structure():
            return await super().commit(directory, plan=plan, parent=parent)


    def require_current_head(self, plan: ObservedNativePlan, parent: ObservedCheckpoint) -> ObservedCheckpoint:
        """Authenticate only the previously verified producer head against current exact files."""
        receipt_names = _export_files(self._root) - {".coordinator.lock"}
        if receipt_names != {f"{i:08d}.commit" for i in range(parent.sequence + 1)}:
            raise CheckpointConflictError("checkpoint writer has a stale/foreign parent")
        directory = parent.directory
        self._separate(directory)
        manifest = parent.verified.manifest
        row = _Receipt(sequence=parent.sequence, directory=str(directory), manifest_sha256=parent.manifest_sha256,
            parent_manifest_sha256=manifest.parent_manifest_sha256, plan_sha256=sha256(exact(plan)).hexdigest())
        expected_receipt = _json_bytes(row.model_dump(mode="json"))
        receipt = self._root / f"{parent.sequence:08d}.commit"
        if (manifest.plan != plan or manifest.checkpoint_sequence != parent.sequence
            or receipt.read_bytes() != expected_receipt):
            raise CheckpointConflictError("checkpoint writer has a stale/foreign parent")
        content = parent.verified.content
        index = {entry.path: entry.sha256 for entry in manifest.artifact_index}
        if (sha256(content[MANIFEST_PATH]).hexdigest() != parent.manifest_sha256
            or set(index) != set(content) - {MANIFEST_PATH}
            or any(sha256(content[path]).hexdigest() != digest for path, digest in index.items())
            or _export_files(directory) != set(content)
            or any((directory / path).read_bytes() != raw for path, raw in content.items())
            or receipt.read_bytes() != expected_receipt
            or _export_files(self._root) - {".coordinator.lock"} != receipt_names):
            raise CheckpointConflictError("current checkpoint bytes changed after full verification")
        return parent

    async def _commit_current(self, directory: Path, *, plan: ObservedNativePlan,
                              parent: ObservedCheckpoint) -> ObservedCheckpoint:
        # Public commit() remains a cold audit and does not trust caller-supplied heads.
        async def verify_candidate(path: Path, checked_plan: ObservedNativePlan) -> InspectedObservedArchive:
            with _use_verified_parent(self._root, checked_plan, parent):
                return await _inspect_observed_archive(path, expected_plan=checked_plan, source=self._source,
                    verify_owned_artifacts=self._owned, authenticated_parent=parent.verified)

        return await self._commit_verified(directory, plan=plan, parent=parent,
            check_live_parent=lambda: self.require_current_head(plan, parent), verify_candidate=verify_candidate)


def _private_chain(authority_directory: Path, plan: ObservedNativePlan, *,
                   reuse_structure: bool = True) -> Iterator[ObservedCheckpoint]:
    """Stream independently checked receipts; exhaust before trusting the result."""
    root = authority_directory.resolve()
    names = _export_files(root) - {".coordinator.lock"}
    if names != {f"{index:08d}.commit" for index in range(len(names))}:
        raise CheckpointConflictError("private original receipt chain has a gap/unknown file")
    snapshots = {name: (root / name).read_bytes() for name in names}
    # Each receipt refers to the same plan; every scan still checks current bytes.
    plan_digest = sha256(exact(plan)).hexdigest() if names else None
    structural_index = _private_structure_index.get() if reuse_structure else None
    previous = None
    for index in range(len(names)):
        row = _Receipt.model_validate(strict_json_loads(snapshots[f"{index:08d}.commit"]))
        directory = Path(row.directory)
        if not directory.is_absolute() or directory.resolve().is_relative_to(root) or root.is_relative_to(directory.resolve()):
            raise CheckpointConflictError("private authority and archive must remain separate")
        if row.sequence != index or row.plan_sha256 != plan_digest or row.parent_manifest_sha256 != (previous.manifest_sha256 if previous else None):
            raise CheckpointConflictError("private receipt differs from original plan/parent")
        files = _export_files(directory)
        content = {name: (directory / name).read_bytes() for name in files}
        if sha256(content[MANIFEST_PATH]).hexdigest() != row.manifest_sha256:
            raise CheckpointConflictError("original manifest differs from private receipt")
        key = (root, index)
        prior = structural_index.archives.get(key) if structural_index is not None else None
        # Use exact bytes, not paths/timestamps/digests alone, to identify pure
        # decoded structure. Every receipt and inventory still gets rechecked.
        reuse = prior is not None and prior.content == content
        manifest = (prior.manifest if reuse and prior is not None else
                    _load_observed_archive_manifest(content[MANIFEST_PATH]))
        entries = {entry.path: entry.sha256 for entry in manifest.artifact_index}
        prefix = previous.verified if reuse_structure and previous is not None else None
        old_index = {entry.path: entry.sha256 for entry in prefix.manifest.artifact_index} if prefix else {}
        # Every snapshot is read from disk. Reuse only computations on exact
        # bytes with the same digest independently verified one generation ago.
        unchanged = {path for path, digest in entries.items()
                     if old_index.get(path) == digest and path in content
                     and prefix is not None and prefix.content.get(path) == content[path]}
        if manifest.plan != plan or set(entries) != files - {MANIFEST_PATH} or any(
            sha256(content[path]).hexdigest() != digest for path, digest in entries.items() if path not in unchanged
        ):
            raise CheckpointConflictError("private original archive inventory differs")
        if reuse and prior is not None:
            verified = prior
        else:
            old_runs = dict(zip(prefix.manifest.runs, prefix.attempts, strict=True)) if prefix else {}
            attempts = tuple(old_runs[path] if path in unchanged and path in old_runs else
                ObservedAttemptPayload.model_validate(strict_json_loads(content[path])).restored()
                for path in manifest.runs)
            verified = InspectedObservedArchive(manifest, attempts, content)
        _inventory(plan, verified.attempts, manifest.in_flight)
        observed_progress(previous, verified)
        if _export_files(directory) != files or any((directory / path).read_bytes() != raw for path, raw in content.items()):
            raise CheckpointConflictError("private original archive changed while reading")
        if structural_index is not None and not reuse:
            structural_index.remember(key, verified)
        previous = OwnedCheckpoint(directory, row.manifest_sha256, index, verified)
        yield previous
    if _export_files(root) - {".coordinator.lock"} != names or any((root / path).read_bytes() != raw for path, raw in snapshots.items()):
        raise CheckpointConflictError("private receipt chain changed while reading")


def _find_private_observed_attempt(authority_directory: Path, plan: ObservedNativePlan,
                                   run_id: str, *, reuse_structure: bool) -> ObservedPendingAttempt | ObservedNativeAttempt:
    chain = _private_chain(observed_checkpoint_directory(authority_directory, plan), plan,
                           reuse_structure=reuse_structure)
    original: ObservedPendingAttempt | ObservedNativeAttempt | None = None
    for checkpoint in chain:
        attempt = next((value for value in checkpoint.verified.attempts
                        if value.record.run_id == run_id), None)
        if attempt is not None:
            original = attempt
        else:
            pending = checkpoint.verified.manifest.in_flight
            if pending is not None and pending.reservation.run_id == run_id:
                original = pending
    # A match does not exempt any later receipt or the final generation check.
    if original is not None:
        return original
    raise CheckpointConflictError("original attempt has no installed private reservation")


def read_private_observed_attempt(authority_directory: Path, plan: ObservedNativePlan,
                                  run_id: str) -> ObservedPendingAttempt | ObservedNativeAttempt:
    # Public reads must return independent parsed values, including deeply
    # immutable fields (e.g. DT MappingProxyType) that cannot be deep-copied.
    return _find_private_observed_attempt(authority_directory, plan, run_id, reuse_structure=False)


async def inspect_private_observed_checkpoint(authority_directory: Path, plan: ObservedNativePlan,
    *, source: SourceLoader, verify_owned_artifacts: OwnedArtifactVerifier,
) -> ObservedCheckpoint | None:
    """Read-only inspection: no lock files, mkdir, receipt creation or owner replay."""
    directory = observed_checkpoint_directory(authority_directory, plan)
    if not directory.exists():
        return None
    with memoize_development_source_inspection():
        identities: list[tuple[int, str, Path]] = []
        final = None
        with _use_cold_origin(directory, plan, None) as audit:
            for value in _private_chain(directory, plan):
                identities.append((value.sequence, value.manifest_sha256, value.directory))
                audit.parent = final
                # Reuse only exact settled prefix bytes from this same cold audit.
                checked = await _inspect_observed_archive(value.directory, expected_plan=plan,
                    source=source, verify_owned_artifacts=verify_owned_artifacts,
                    authenticated_parent=final.verified if final is not None else None,
                    reverify_unresolved_parent=True, private_snapshot=value.verified)
                final = OwnedCheckpoint(value.directory, value.manifest_sha256, value.sequence, checked)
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
        raise CheckpointConflictError("original attempt differs from private frozen plan")
    # This synchronous comparison neither returns nor mutates the parsed original.
    current = _active_verified_parent.get()
    if current is not None:
        if (current.parent is None or current.plan != plan
            or current.authority != observed_checkpoint_directory(authority_directory, plan).resolve()):
            raise CheckpointConflictError("candidate differs from the active verified parent scope")
        original = _head_attempt(current.parent, attempt.record.run_id)
    else:
        original = _prior_cold_original(
            observed_checkpoint_directory(authority_directory, plan), plan, attempt.record.run_id,
        )
        if original is None:
            original = _scoped_tail_original(
                observed_checkpoint_directory(authority_directory, plan), plan, attempt.record.run_id,
            )
        if original is None:
            original = _find_private_observed_attempt(authority_directory, plan, attempt.record.run_id, reuse_structure=True)
    verify_observed_original_payload(original, attempt)


def verify_observed_original_payload(
    original: ObservedPendingAttempt | ObservedNativeAttempt, attempt: ObservedNativeAttempt,
) -> None:
    """Compare with a separately retained original, not with the candidate itself."""
    payload = attempt_payload(attempt)
    if isinstance(original, ObservedNativeAttempt):
        if attempt_payload(original) != payload:
            raise CheckpointConflictError("archive differs from privately completed original attempt")
        return
    if original.completed_attempt is not None:
        if original.completed_attempt != payload:
            raise CheckpointConflictError("archive differs from original completion awaiting publication")
        return
    _verify_pending_payload(original, payload)


def verify_b4_diagnostic_pending(original: ObservedPendingAttempt, attempt: ObservedNativeAttempt) -> None:
    if original.completed_attempt is not None:
        raise CheckpointConflictError("B4 diagnostic cannot use a native completed checkpoint")
    _verify_pending_payload(original, b4_diagnostic_attempt_payload(attempt))


def _verify_pending_payload(
    original: ObservedPendingAttempt,
    payload: ObservedAttemptPayload | ObservedB4DiagnosticAttemptPayload,
) -> None:
    record = payload.record
    if (record.config_id, record.run_id, record.trace_id, record.incident_id,
        record.ingestion_trace_id, record.retry_of_run_id, record.reference_b3_run_id, record.started_at) != (
        original.reservation.config_id, original.reservation.run_id, original.reservation.trace_id,
        original.incident_id, original.ingestion_trace_id, original.reservation.retry_of_run_id,
        original.reference_b3_run_id, original.started_at):
        raise CheckpointConflictError("completion changed original reserved identity")
    if (payload.auxiliary_traces or payload.execution != original.execution or payload.scenario != original.scenario
        or payload.action_trace != original.action_trace or payload.ingestion_trace != original.ingestion_trace
        or payload.inputs != original.inputs or payload.journals != original.journals
        or payload.terminal_artifacts != original.terminal_artifacts):
        raise CheckpointConflictError("completion contains observations absent from original private checkpoints")
