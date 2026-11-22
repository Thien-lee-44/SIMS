"""Installed filesystem completion ownership feeding the existing PostgreSQL CAS.

The exclusive filesystem window is deliberately not a distributed transaction.
Unknown filesystem/commit outcomes retain their receipts and never rerun a verifier.
"""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from sqlalchemy import select
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.benchmark_archive import inspect_benchmark
from incident_platform.experiments.benchmark_checkpoint import BenchmarkCheckpointStore
from incident_platform.experiments.benchmark_config import ExperimentConfigV6, exact
from incident_platform.experiments.benchmark_observations import check_execution_resources
from incident_platform.experiments.benchmark_plan import (
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
)
from incident_platform.experiments.checkpoint_receipts import _Receipt
from incident_platform.experiments.export import _export_files
from incident_platform.experiments.paired_checkpoint import exclusive_checkpoint_directory
from incident_platform.experiments.terminal_action import (
    CommonTerminalRequest,
    TerminalServiceResult,
)
from incident_platform.output.neutral_verifier import NeutralVerifierInput
from incident_platform.output.terminal import _prepare_observed_output3
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.records import source_document
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.schema import terminal_commands, terminal_preparations
from incident_platform.persistence.store import _state, _version
from incident_platform.persistence.terminal_commands import TerminalCommandStore, _document, _wire
from incident_platform.persistence.terminal_records import (
    CommandAcceptance,
    TerminalCommandPreparation,
    TerminalCommandRequest,
)
from incident_platform.persistence.terminal_sources import load_terminal_sources
from incident_platform.persistence.transaction import read_transaction, write_transaction


class _LockedCompletion:
    def __init__(self, request: TerminalCommandRequest, files: dict[Path, bytes], sources: SourceObservationStore, guard: Callable[[], None]) -> None:
        self.request = TerminalCommandRequest.model_validate(source_document(request))
        self.files, self.sources, self.guard = files, sources, guard

    def verify_on(self, connection: Connection, request: TerminalCommandRequest) -> None:
        self.guard()
        if connection.engine is not self.sources.engine.sync_engine or not connection.in_transaction():
            raise PersistenceError("COMMON_TERMINAL_CONNECTION", "actual installed transaction required")
        if _wire(self.request) != _wire(request) or any(path.read_bytes() != raw for path, raw in self.files.items()):
            raise PersistenceError("COMMON_TERMINAL_OWNER_DRIFT", "original installed completion ownership changed")


class CommonTerminalStore:
    """Lookup-only B2 admission; no imported accepted flag, preparation or trace."""

    def __init__(self, checkpoints: BenchmarkCheckpointStore, plan: FrozenBenchmarkPlan,
                 sources: SourceObservationStore, *, owner_id: str, clock: Callable[[], str]) -> None:
        self._checkpoints, self._plan, self._sources = checkpoints, FrozenBenchmarkPlan.model_validate(plan), sources
        self._owner_id, self._clock = owner_id, clock
        self._installed_plan = exact(self._plan)
        self._installed_source = checkpoints.source
        self._installed_engine = sources.engine

    def _check(self) -> None:
        if (exact(self._plan) != self._installed_plan
            or self._checkpoints.source is not self._installed_source
            or self._sources.engine is not self._installed_engine):
            raise PersistenceError("COMMON_TERMINAL_INSTALLATION", "actual installed ownership resources changed")

    @asynccontextmanager
    async def _selected(self, value: CommonTerminalRequest) -> AsyncIterator[tuple[CommonTerminalRequest, PendingBenchmarkAttempt, ExperimentConfigV6, dict[Path, bytes]]]:
        self._check()
        selector = CommonTerminalRequest.model_validate(source_document(value))
        if selector.owner_id != self._owner_id:
            raise PersistenceError("COMMON_TERMINAL_OWNER", "selector names another installed owner")
        root = self._checkpoints._root
        with exclusive_checkpoint_directory(root):
            # Deliberately use the under-lock reader, not latest()'s recursive lock.
            latest = await self._checkpoints._read(self._plan)
            if latest is None or selector.checkpoint_sequence > latest.sequence:
                raise PersistenceError("COMMON_TERMINAL_PREFIX", "original owned completion prefix unavailable")
            row_path = root / f"{selector.checkpoint_sequence:08d}.commit"
            row = _Receipt.model_validate(strict_json_loads(row_path.read_bytes()))
            if row.manifest_sha256 != selector.checkpoint_hash.value:
                raise PersistenceError("COMMON_TERMINAL_PREFIX", "selector differs from actual receipt")
            directory = Path(row.directory)
            selected = await inspect_benchmark(directory, source=self._checkpoints.source, expected_plan=self._plan)
            pending = selected.manifest.in_flight
            if (pending is None or pending.reservation.run_id != selector.run_id or pending.execution is None
                or pending.execution.adapter_id != "owned-neutral-single-agent" or pending.execution.acceptance is None
                or pending.execution.candidate is None or pending.recovery is None
                or pending.execution.acceptance.context.basis.kind != "state"
                or pending.execution.acceptance.result.outcome not in {"accepted_recommendation", "human_handoff"}
                or pending.execution.verifier_call_id is None or any(item.result is None for item in pending.execution.call_prefix)):
                raise PersistenceError("COMMON_TERMINAL_COMPLETION", "actual complete State acceptance prefix required")
            config = next(config for config in self._plan.configs if config.config_id == pending.reservation.config_id)
            if config.configuration != "B2" or exact(config.common_factors.acceptance) != exact(pending.execution.acceptance.context.bundle):
                raise PersistenceError("COMMON_TERMINAL_CONFIG", "original B2 effective acceptance differs")
            check_execution_resources(config, pending.execution)
            if pending.active_history is None or pending.active_history.target != pending.execution.acceptance.context.basis.state:
                raise PersistenceError("COMMON_TERMINAL_HISTORY", "original owned active history required")
            if pending.recovery.pending_observation_receipt is not None or pending.recovery.pending_state_receipt is not None:
                raise PersistenceError("COMMON_TERMINAL_UNCERTAIN", "source/State observation is unresolved")
            # _read verified every progression to latest. Retain actual installed
            # receipt and both selected/current bundle bytes across DB callbacks.
            files = {root / path: (root / path).read_bytes() for path in _export_files(root) if path != ".coordinator.lock"}
            for bundle, content in ((directory, selected.content), (latest.directory, latest.verified.content)):
                files.update({bundle / path: raw for path, raw in content.items()})
            self._check()
            yield selector, pending, config, files

    async def _request(self, connection: AsyncConnection, pending: PendingBenchmarkAttempt) -> TerminalCommandRequest:
        execution, recovery = pending.execution, pending.recovery
        assert execution is not None and recovery is not None and execution.acceptance is not None and execution.candidate is not None
        ctx = execution.acceptance.context
        assert ctx.basis.kind == "state"
        expected = (*ctx.sop_evaluations, *ctx.dt_contexts)
        ids = []
        for receipt_id in recovery.observation_receipt_ids:
            receipt = await _known(connection, receipt_id)
            if receipt is None:
                raise PersistenceError("COMMON_TERMINAL_SOURCE", "original owned source receipt unavailable")
            if receipt.basis == ctx.basis.state and receipt.reference in expected:
                ids.append(receipt_id)
        command_id = identity("common-terminal", json.dumps([self._owner_id, execution.run_id], separators=(",", ":")), 0)
        config = next(config for config in self._plan.configs if config.config_id == pending.reservation.config_id)
        return TerminalCommandRequest.model_validate({"schema_id": "terminal_command_request", "schema_version": "1.0.0",
            "command_id": command_id, "delta_id": command_id, "event_id": command_id, "service_id": self._owner_id,
            "reason": "Original owned common benchmark acceptance.", "intent": {"kind": "output3",
                "execution": {"owner_id": self._owner_id, "execution_id": execution.run_id,
                    "config_hash": {"value": config.config_hash.value, "hash_algorithm": "sha-256", "canonicalization_id": "plan04-jcs-rfc8785-v1"}},
                "candidate": execution.candidate, "context": ctx, "source_receipt_ids": ids}})

    async def _preparation(self, connection: AsyncConnection, commands: TerminalCommandStore,
                           request: TerminalCommandRequest, pending: PendingBenchmarkAttempt,
                           created: str, material: bytes) -> TerminalCommandPreparation:
        execution = pending.execution
        assert execution is not None and execution.acceptance is not None and execution.candidate is not None
        observed = execution.acceptance.result
        assert request.intent.kind == "output3" and request.intent.context.basis.kind == "state"
        state = _state(await _version(connection, request.intent.context.basis.state))
        prepared = _prepare_observed_output3(execution.candidate, state, execution.acceptance.context,
            observed.restored(), assessment_id=request.command_id, decision_id=request.command_id, reason=request.reason)
        assert prepared.assessment is not None
        accepted = CommandAcceptance(outcome=observed.outcome, observation=prepared.assessment.observation,
            violations=prepared.assessment.violations, operator_decision_requested=observed.operator_decision_requested)
        return commands._observed_preparation(request, created, prepared.assessment, accepted, prepared.decision, material)

    @staticmethod
    def _original_claims(pending: PendingBenchmarkAttempt, material: bytes) -> None:
        execution = pending.execution
        assert execution is not None
        request = execution.requests[-1]
        original = NeutralVerifierInput.model_validate(strict_json_loads(request.messages[1].content))
        value = strict_json_loads(material)
        if not isinstance(value, dict) or value.get("claims") != original.claim_material_json:
            raise PersistenceError("COMMON_TERMINAL_SOURCE_DRIFT", "current sources differ from original one-verifier claim material")

    async def submit(self, value: CommonTerminalRequest) -> TerminalServiceResult:
        async with self._selected(value) as (_, pending, _config, files):
            async with write_transaction(self._sources.engine) as connection:
                request = await self._request(connection, pending)
                owner = _LockedCompletion(request, files, self._sources, self._check)
                commands = TerminalCommandStore(self._sources, service_id=self._owner_id, clock=self._clock, execution_owner=owner)
                prior = (await connection.execute(select(terminal_commands).where(
                    terminal_commands.c.command_id == request.command_id))).mappings().one_or_none()
                if prior is not None:
                    owned = await commands._owned_request(connection, request)
                    stored = (await connection.execute(select(terminal_preparations).where(
                        terminal_preparations.c.command_id == request.command_id))).mappings().one_or_none()
                    if stored is None:
                        raise PersistenceError("COMMON_TERMINAL_PREPARATION", "original preparation unavailable; never reassess")
                    actual = _document(stored, TerminalCommandPreparation)
                    self._original_claims(pending, actual.source_material.encode())
                    expected = await self._preparation(connection, commands, request, pending, cast(str, owned["created_at"]), actual.source_material.encode())
                    if _wire(actual) != _wire(expected):
                        raise PersistenceError("COMMON_TERMINAL_PREPARATION", "retained preparation differs from original completion")
                    await connection.run_sync(owner.verify_on, request)
                    existing = await commands._outcome(connection, request.command_id)
                else:
                    _, created = await commands._reserve_on(connection, request)
                    loaded = await load_terminal_sources(self._sources, connection, request)
                    material = loaded.material(request)
                    self._original_claims(pending, material)
                    preparation = await self._preparation(connection, commands, request, pending, created, material)
                    await commands._retain_preparation_on(connection, request, preparation)
                    loaded = await load_terminal_sources(self._sources, connection, request)
                    if loaded.material(request) != material:
                        raise PersistenceError("COMMON_TERMINAL_SOURCE_DRIFT", "current sources changed before preparation publication")
                    await connection.run_sync(owner.verify_on, request)
                    existing = None
            outcome = existing if existing is not None else await commands._finish(request)
            return TerminalServiceResult(request, outcome)

    async def outcome(self, value: CommonTerminalRequest) -> TerminalServiceResult | None:
        """Historical receipt inspection at original n; never current approval at n+1."""
        async with self._selected(value) as (_, pending, _config, files):
            async with read_transaction(self._sources.engine) as connection:
                request = await self._request(connection, pending)
                owner = _LockedCompletion(request, files, self._sources, self._check)
                commands = TerminalCommandStore(self._sources, service_id=self._owner_id, clock=self._clock, execution_owner=owner)
                await connection.run_sync(owner.verify_on, request)
                result = await commands._outcome(connection, request.command_id)
            return None if result is None else TerminalServiceResult(request, result)
