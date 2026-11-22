"""Private DEV30 B4 dispatch journal over original config7 owner archives.

Internal journal v1 is application bookkeeping, not an accepted experiment wire
contract or imported-archive authority. A reservation precedes all ingestion and
dispatch. Process restart never repeats reserved work: only an installed original
owner reconciler can recover it. Missing owner/trace artifacts remain pending.

Like the existing checkpoint store, an abandoned coordinator lock requires explicit
operator reconciliation; this module never steals a lock or claims power-loss
durability. Nonterminal/uncertain archived results stop the batch, without becoming
failures or receiving automatic retries.
"""

import os
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Self

import rfc8785
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.b4_native_archive import (
    B4ArchiveManifestV7,
    verify_b4_native_archive,
)
from incident_platform.experiments.b4_native_records import (
    B4NativeRunV7,
    parse_b4_native_config_json,
    parse_b4_native_run_json,
)
from incident_platform.experiments.b4_native_runner import B4NativeAttempt
from incident_platform.experiments.dev30_b4 import (
    Dev30B4AttemptIds,
    Dev30B4Batch,
    Dev30B4Cell,
    publish_dev30_b4_cell,
)
from incident_platform.experiments.export import _export_files
from incident_platform.experiments.paired_checkpoint import (
    CheckpointConflictError,
    exclusive_checkpoint_directory,
)
from incident_platform.experiments.paired_execution import UncertainExecutionError
from incident_platform.experiments.records import Sha256Hex
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.inference.model import NonNegativeInt
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.tracing.model import TraceRecordV7

B4Executor = Callable[[Dev30B4Cell, Dev30B4AttemptIds], Awaitable[B4NativeAttempt]]
B4Reconciler = Callable[[Dev30B4Cell, Dev30B4AttemptIds], Awaitable[B4NativeAttempt | None]]
_SETTLED = frozenset({"assessed_terminal", "policy_terminal", "failed", "cancelled", "ingestion_failed"})


class _Ids(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    run_id: StableId
    incident_id: StableId
    trace_id: StableId
    ingestion_trace_id: StableId
    workflow_id: StableId
    reference_b3_incident_id: StableId
    retry_of_run_id: StableId | None

    def original(self) -> Dev30B4AttemptIds:
        return Dev30B4AttemptIds(**self.model_dump())


class _JournalRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    schema_id: Literal["dev30_b4_dispatch_journal"]
    schema_version: Literal["1.0.0"]
    sequence: NonNegativeInt
    parent_sha256: Sha256Hex | None
    plan_sha256: Sha256Hex
    kind: Literal["reserve", "complete"]
    config_id: StableId
    ids: _Ids
    manifest_sha256: Sha256Hex | None

    @model_validator(mode="after")
    def _original(self) -> Self:
        self.ids.original()
        if (self.kind == "reserve") != (self.manifest_sha256 is None):
            raise ValueError("journal completion requires its original archive digest")
        return self


@dataclass(frozen=True)
class B4Reservation:
    cell: Dev30B4Cell
    ids: Dev30B4AttemptIds
    sequence: int
    directory: Path


@dataclass(frozen=True)
class B4CompletedCell:
    reservation: B4Reservation
    manifest_sha256: str
    original: B4NativeRunV7


@dataclass(frozen=True)
class B4CampaignCheckpoint:
    completed: tuple[B4CompletedCell, ...]
    pending: B4Reservation | None
    remaining_config_ids: tuple[str, ...]

    @property
    def blocked(self) -> B4CompletedCell | None:
        if self.completed and self.completed[-1].original.workflow_disposition not in _SETTLED:
            return self.completed[-1]
        return None


class OwnedDev30B4Producer:
    """Application-installed executor/reconciler; no register-imported-result API.

    Callbacks must use the original case-bound owners. They receive the immutable
    cell and already committed IDs; a serialized readiness flag cannot install
    them. This scheduler does not select providers, authorize B4 after DEV analysis,
    change verifier/routing policy, or replace the native source compatibility gate.
    The full campaign must install bind_dev30_b4_attempt_ids as its async ID factory
    so the reference B3 incident comes from independently verified original work.
    Generic callback injection alone cannot attest that provenance.
    """

    def __init__(
        self, batch: Dev30B4Batch, *, authority_directory: Path, bundle_directory: Path,
        executor: B4Executor,
        ids_for: Callable[[Dev30B4Cell], Dev30B4AttemptIds | Awaitable[Dev30B4AttemptIds]],
        reconciler: B4Reconciler | None = None,
    ) -> None:
        if not batch.cells or len({cell.config.config_id for cell in batch.cells}) != len(batch.cells):
            raise ValueError("B4 scheduler requires distinct original planned cells")
        for cell in batch.cells:
            Dev30B4Cell(cell.condition, cell.case, cell.config)
            if cell.condition != batch.condition or cell.config.reference_b3.batch_id != batch.batch_id:
                raise ValueError("B4 scheduler cell differs from its condition batch")
        self._batch = batch
        self._root = authority_directory.absolute()
        self._bundles = bundle_directory.absolute()
        if self._root.resolve().is_relative_to(self._bundles.resolve()) or self._bundles.resolve().is_relative_to(self._root.resolve()):
            raise CheckpointConflictError("B4 authority must be separate from artifact bundles")
        self._root.mkdir(parents=True, exist_ok=True)
        self._executor, self._ids_for, self._reconciler = executor, ids_for, reconciler
        projection: dict[str, JsonValue] = {
            "condition": batch.condition, "batch_id": batch.batch_id,
            "repetitions": list(batch.repetitions), "bundle_directory": str(self._bundles),
            "cells": [{"config": cell.config.model_dump(mode="json"),
                       "scenario": cell.case.scenario.model_dump(mode="json")}
                      for cell in batch.cells],
        }
        self._plan_sha256 = sha256(rfc8785.dumps(projection)).hexdigest()

    def _archive(self, reservation: B4Reservation) -> B4CompletedCell:
        directory, cell = reservation.directory, reservation.cell
        raw = (directory / "manifest.json").read_bytes()
        selected = B4ArchiveManifestV7.model_validate(strict_json_loads(raw))
        manifest = verify_b4_native_archive(directory)
        if selected != manifest or manifest.planned_run_ids != (reservation.ids.run_id,) or manifest.retained_run_ids != (reservation.ids.run_id,):
            raise CheckpointConflictError("B4 archive differs from original reserved inventory")
        entries = {entry.path: entry for entry in manifest.files}

        def read(path: str) -> bytes:
            content = (directory / path).read_bytes()
            entry = entries[path]
            if len(content) != entry.size or sha256(content).hexdigest() != entry.sha256:
                raise CheckpointConflictError("B4 original archive changed during inspection")
            return content

        config = parse_b4_native_config_json(read("config.json"))
        if typed_bytes(config) != typed_bytes(cell.config):
            raise CheckpointConflictError("B4 archive differs from original frozen cell")
        prefix = f"runs/{reservation.ids.run_id}"
        scenario = ScenarioDefinition.model_validate(strict_json_loads(read(f"{prefix}/scenario.json")))
        if scenario != cell.case.scenario:
            raise CheckpointConflictError("B4 archive differs from original selected case")
        record = parse_b4_native_run_json(read(f"{prefix}/run.json"))
        ingestion = TraceRecordV7.model_validate(strict_json_loads(read(f"{prefix}/ingestion-trace.json")))
        ids = reservation.ids
        if (record.run_id, record.incident_id, record.trace_id, record.retry_of_run_id) != (
            ids.run_id, ids.incident_id, ids.trace_id, ids.retry_of_run_id,
        ) or (record.workflow_id is not None and record.workflow_id != ids.workflow_id):
            raise CheckpointConflictError("B4 archived attempt differs from its committed reservation")
        if ingestion.trace_id != ids.ingestion_trace_id:
            raise CheckpointConflictError("B4 ingestion trace differs from its committed reservation")
        if (directory / "manifest.json").read_bytes() != raw:
            raise CheckpointConflictError("B4 manifest changed during original inspection")
        return B4CompletedCell(reservation, sha256(raw).hexdigest(), record)

    def _read(self) -> tuple[list[_JournalRow], B4CampaignCheckpoint]:
        files = _export_files(self._root) - {".coordinator.lock"}
        if files != {f"{index:08d}.commit" for index in range(len(files))}:
            raise CheckpointConflictError("B4 journal contains a gap, partial or unknown record")
        rows: list[_JournalRow] = []
        completed: list[B4CompletedCell] = []
        pending = None
        previous = None
        used: set[str] = set()
        for index in range(len(files)):
            raw = (self._root / f"{index:08d}.commit").read_bytes()
            row = _JournalRow.model_validate(strict_json_loads(raw))
            if row.sequence != index or row.parent_sha256 != previous or row.plan_sha256 != self._plan_sha256:
                raise CheckpointConflictError("B4 journal differs from original frozen plan/chain")
            if row.kind == "reserve":
                if pending is not None or len(completed) >= len(self._batch.cells) or (
                    completed and completed[-1].original.workflow_disposition not in _SETTLED
                ):
                    raise CheckpointConflictError("uncertain B4 work cannot authorize another reservation")
                cell = self._batch.cells[len(completed)]
                ids = row.ids.original()
                identities = {value.casefold() for value in (
                    ids.run_id, ids.incident_id, ids.trace_id, ids.ingestion_trace_id, ids.workflow_id,
                )}
                if len(identities) != 5 or identities & used or row.config_id != cell.config.config_id:
                    raise CheckpointConflictError("B4 reservation changed or reused original owner identities")
                if ids.retry_of_run_id is not None:
                    raise CheckpointConflictError("B4 scheduler does not infer or introduce retry policy")
                used.update(identities)
                pending = B4Reservation(cell, ids, index, self._bundles / f"attempt-{index:08d}")
            else:
                if pending is None or row.config_id != pending.cell.config.config_id or row.ids.original() != pending.ids:
                    raise CheckpointConflictError("B4 completion lacks its original reservation")
                actual = self._archive(pending)
                if actual.manifest_sha256 != row.manifest_sha256:
                    raise CheckpointConflictError("B4 archive differs from independent completion receipt")
                completed.append(actual)
                pending = None
            previous = sha256(raw).hexdigest()
            rows.append(row)
        remaining = tuple(cell.config.config_id for cell in self._batch.cells[len(completed):])
        return rows, B4CampaignCheckpoint(tuple(completed), pending, remaining)

    def inspect(self) -> B4CampaignCheckpoint:
        """Reinspect original receipts/archives; never invoke executor or reconciler."""
        with exclusive_checkpoint_directory(self._root):
            return self._read()[1]

    def _append(self, rows: list[_JournalRow], reservation: B4Reservation, digest: str | None) -> None:
        previous = (sha256((self._root / f"{len(rows) - 1:08d}.commit").read_bytes()).hexdigest()
                    if rows else None)
        row = _JournalRow(schema_id="dev30_b4_dispatch_journal", schema_version="1.0.0",
                          sequence=len(rows), parent_sha256=previous, plan_sha256=self._plan_sha256,
                          kind="reserve" if digest is None else "complete",
                          config_id=reservation.cell.config.config_id,
                          ids=_Ids.model_validate(asdict(reservation.ids)), manifest_sha256=digest)
        temporary = self._root / f".{row.sequence:08d}.partial"
        target = self._root / f"{row.sequence:08d}.commit"
        if target.exists():
            raise CheckpointConflictError("B4 receipt already exists")
        with temporary.open("xb") as stream:
            stream.write(rfc8785.dumps(row.model_dump(mode="json")))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(target)

    def _publish(self, pending: B4Reservation, attempt: B4NativeAttempt) -> B4CompletedCell:
        ids, record = pending.ids, attempt.record
        if (record.run_id, record.incident_id, record.trace_id, record.retry_of_run_id) != (
            ids.run_id, ids.incident_id, ids.trace_id, ids.retry_of_run_id,
        ) or (record.workflow_id is not None and record.workflow_id != ids.workflow_id):
            raise CheckpointConflictError("B4 owner result differs from committed attempt identities")
        if attempt.ingestion_trace is None or attempt.ingestion_trace.trace_id != ids.ingestion_trace_id:
            raise CheckpointConflictError("B4 owner result lacks its original reserved ingestion trace")
        publish_dev30_b4_cell(pending.directory, pending.cell,
                             planned_run_ids=(ids.run_id,), attempts=(attempt,))
        return self._archive(pending)

    async def execute(self) -> B4CampaignCheckpoint:
        """Run never-reserved cells only; existing reserved work requires resume()."""
        return await self._drive(reconcile=False)

    async def resume(self) -> B4CampaignCheckpoint:
        """Recover original reserved work; never redispatch that cell's model calls."""
        return await self._drive(reconcile=True)

    async def _drive(self, *, reconcile: bool) -> B4CampaignCheckpoint:
        with exclusive_checkpoint_directory(self._root):
            rows, state = self._read()
            if state.pending is not None:
                if not reconcile:
                    raise UncertainExecutionError("original B4 reservation requires owned recovery, never redispatch")
                pending = state.pending
                if pending.directory.exists():
                    recovered = self._archive(pending)
                elif self._reconciler is not None:
                    attempt = await self._reconciler(pending.cell, pending.ids)
                    if attempt is None:
                        return state
                    recovered = self._publish(pending, attempt)
                else:
                    return state
                self._append(rows, pending, recovered.manifest_sha256)
                rows, state = self._read()
            while state.remaining_config_ids and state.blocked is None:
                cell = self._batch.cells[len(state.completed)]
                proposed = self._ids_for(cell)
                ids = await proposed if isinstance(proposed, Awaitable) else proposed
                selected = {value.casefold() for value in (
                    ids.run_id, ids.incident_id, ids.trace_id, ids.ingestion_trace_id, ids.workflow_id,
                )}
                previous = {value.casefold() for row in rows if row.kind == "reserve"
                            for value in (row.ids.run_id, row.ids.incident_id, row.ids.trace_id,
                                          row.ids.ingestion_trace_id, row.ids.workflow_id)}
                if len(selected) != 5 or selected & previous or ids.retry_of_run_id is not None:
                    raise CheckpointConflictError("new B4 reservation requires distinct original IDs and no inferred retry")
                pending = B4Reservation(cell, ids, len(rows), self._bundles / f"attempt-{len(rows):08d}")
                self._append(rows, pending, None)
                rows, state = self._read()
                # Reservation validation and durable publication precede even the
                # caller's actual ingestion/adapter installation callback.
                attempt = await self._executor(cell, ids)
                completed = self._publish(pending, attempt)
                self._append(rows, pending, completed.manifest_sha256)
                rows, state = self._read()
            return state
