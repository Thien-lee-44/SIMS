"""Match saved completion files to the database decision."""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from sqlalchemy import select
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.baselines import B2
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.benchmark_plan import (
    BenchmarkPlan,
    UnfinishedBenchmarkAttempt,
)
from incident_platform.experiments.inputs.benchmark_settings import ModelBenchmarkRunSettings
from incident_platform.experiments.runs.finish_case import (
    CheckpointFinishRequest,
    RunFinishResult,
)
from incident_platform.experiments.storage.batch_export import _export_files
from incident_platform.experiments.storage.benchmark_archive import inspect_benchmark
from incident_platform.experiments.storage.benchmark_checkpoints import BenchmarkCheckpointStore
from incident_platform.experiments.storage.check_benchmark_history import check_execution_resources
from incident_platform.experiments.storage.checkpoint_checks import _Receipt
from incident_platform.experiments.storage.paired_checkpoints import exclusive_checkpoint_directory
from incident_platform.experiments.storage.run_records import SINGLE_AGENT_WITH_SOURCES
from incident_platform.output.final_decision import prepare_decision_from_review_result
from incident_platform.output.model import OutputKind
from incident_platform.output.shared_verifier import NeutralVerifierInput
from incident_platform.persistence.decisions.final_decision_commands import (
    DecisionCommandStore,
    _document,
    _wire,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_REQUEST,
    CommandAcceptance,
    DecisionCommandPreparation,
    DecisionCommandRequest,
    SharedReviewIntent,
)
from incident_platform.persistence.decisions.final_decision_sources import load_decision_sources
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observation_records import read_observation
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import source_document
from incident_platform.persistence.roles.role_execution_records import role_record_id
from incident_platform.persistence.schema import decision_commands, decision_preparations
from incident_platform.persistence.state_rows import read_state_row, state_from_row
from incident_platform.persistence.transaction import read_transaction, write_transaction


class _LockedCompletion:
    def __init__(self, request: DecisionCommandRequest, files: dict[Path, bytes], sources: SourceObservationStore, guard: Callable[[], None]) -> None:
        self.request = DecisionCommandRequest.model_validate(source_document(request))
        self.files, self.sources, self.guard = files, sources, guard

    def verify_on(self, connection: Connection, request: DecisionCommandRequest) -> None:
        self.guard()
        if connection.engine is not self.sources.engine.sync_engine or not connection.in_transaction():
            raise PersistenceError("COMMON_DECISION_CONNECTION", "actual installed transaction required")
        if _wire(self.request) != _wire(request) or any(path.read_bytes() != raw for path, raw in self.files.items()):
            raise PersistenceError("TOOL_COMPLETION_SERVICE_CHANGED", "The completion request or its saved files changed before the result was saved.")


class CommonFinishStore:
    """Lookup-only B2 admission; no imported accepted flag, preparation or trace."""

    def __init__(self, checkpoints: BenchmarkCheckpointStore, plan: BenchmarkPlan,
                 sources: SourceObservationStore, *, service_id: str, clock: Callable[[], str]) -> None:
        self._checkpoints, self._plan, self._sources = checkpoints, BenchmarkPlan.model_validate(plan), sources
        self._service_id, self._clock = service_id, clock
        self._installed_plan = write_model_json(self._plan)
        self._installed_source = checkpoints.source
        self._installed_engine = sources.engine

    def _check(self) -> None:
        if (write_model_json(self._plan) != self._installed_plan
            or self._checkpoints.source is not self._installed_source
            or self._sources.engine is not self._installed_engine):
            raise PersistenceError("COMMON_DECISION_INSTALLATION", "The installed run resources have changed.")

    @asynccontextmanager
    async def _selected(self, value: CheckpointFinishRequest) -> AsyncIterator[tuple[CheckpointFinishRequest, UnfinishedBenchmarkAttempt, ModelBenchmarkRunSettings, dict[Path, bytes]]]:
        self._check()
        selector = CheckpointFinishRequest.model_validate(source_document(value))
        if selector.service_id != self._service_id:
            raise PersistenceError("TOOL_COMPLETION_SERVICE_MISMATCH", "The request names a different completion service.")
        root = self._checkpoints._root
        with exclusive_checkpoint_directory(root):
            # Deliberately use the under-lock reader, not latest()'s recursive lock.
            latest = await self._checkpoints._read(self._plan)
            if latest is None or selector.checkpoint_sequence > latest.sequence:
                raise PersistenceError("COMMON_DECISION_PREFIX", "The earlier records needed to finish this run are unavailable.")
            row_path = root / f"{selector.checkpoint_sequence:08d}.commit"
            row = _Receipt.model_validate(strict_json_loads(row_path.read_bytes()))
            if row.manifest_sha256 != selector.checkpoint_hash.value:
                raise PersistenceError("COMMON_DECISION_PREFIX", "selector differs from actual receipt")
            directory = Path(row.directory)
            selected = await inspect_benchmark(directory, source=self._checkpoints.source, expected_plan=self._plan)
            unfinished_attempt = selected.manifest.in_flight
            if (unfinished_attempt is None or unfinished_attempt.reservation.run_id != selector.run_id or unfinished_attempt.execution is None
                or unfinished_attempt.execution.run_method != SINGLE_AGENT_WITH_SOURCES or unfinished_attempt.execution.acceptance is None
                or unfinished_attempt.execution.candidate is None or unfinished_attempt.recovery is None
                or unfinished_attempt.execution.acceptance.context.basis.kind != "state"
                or unfinished_attempt.execution.acceptance.result.outcome not in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF}
                or unfinished_attempt.execution.verifier_call_id is None or any(item.result is None for item in unfinished_attempt.execution.call_prefix)):
                raise PersistenceError("COMMON_DECISION_COMPLETION", "actual complete State acceptance prefix required")
            config = next(config for config in self._plan.configs if config.config_id == unfinished_attempt.reservation.config_id)
            if config.configuration != B2 or write_model_json(config.common_factors.acceptance) != write_model_json(unfinished_attempt.execution.acceptance.context.bundle):
                raise PersistenceError("COMMON_DECISION_CONFIG", "original B2 effective acceptance differs")
            check_execution_resources(config, unfinished_attempt.execution)
            if unfinished_attempt.active_history is None or unfinished_attempt.active_history.target != unfinished_attempt.execution.acceptance.context.basis.state:
                raise PersistenceError("COMMON_DECISION_HISTORY", "The original records for the active run are required.")
            if unfinished_attempt.recovery.unconfirmed_source_read_id is not None or unfinished_attempt.recovery.unconfirmed_state_change_id is not None:
                raise PersistenceError("COMMON_DECISION_UNCERTAIN", "source/State observation is unresolved")
            # _read verified every progression to latest. Keep actual installed
            # receipt and both selected/current bundle bytes across DB callbacks.
            files = {root / path: (root / path).read_bytes() for path in _export_files(root) if path != ".coordinator.lock"}
            for bundle, content in ((directory, selected.content), (latest.directory, latest.verified.content)):
                files.update({bundle / path: raw for path, raw in content.items()})
            self._check()
            yield selector, unfinished_attempt, config, files

    async def _request(self, connection: AsyncConnection, unfinished_attempt: UnfinishedBenchmarkAttempt) -> DecisionCommandRequest:
        execution, recovery = unfinished_attempt.execution, unfinished_attempt.recovery
        assert execution is not None and recovery is not None and execution.acceptance is not None and execution.candidate is not None
        ctx = execution.acceptance.context
        assert ctx.basis.kind == "state"
        expected = (*ctx.sop_evaluations, *ctx.dt_contexts)
        ids = []
        for receipt_id in recovery.observation_receipt_ids:
            receipt = await read_observation(connection, receipt_id)
            if receipt is None:
                raise PersistenceError("COMMON_DECISION_SOURCE", "the original source read is missing")
            if receipt.basis == ctx.basis.state and receipt.reference in expected:
                ids.append(receipt_id)
        command_id = role_record_id("common-decision", json.dumps([self._service_id, execution.run_id], separators=(",", ":")), 0)
        config = next(config for config in self._plan.configs if config.config_id == unfinished_attempt.reservation.config_id)
        return DecisionCommandRequest.model_validate({"schema_id": DECISION_REQUEST,
            "command_id": command_id, "delta_id": command_id, "event_id": command_id, "service_id": self._service_id,
            "reason": "The original benchmark output check.", "intent": {"kind": OutputKind.WITH_CONTEXT,
                "execution": {"service_id": self._service_id, "execution_id": execution.run_id,
                    "config_hash": {"value": config.config_hash.value, "hash_algorithm": SHA256_ALGORITHM, "json_format": JSON_FORMAT_RFC8785}},
                "candidate": execution.candidate, "context": ctx, "source_receipt_ids": ids}})

    async def _preparation(self, connection: AsyncConnection, commands: DecisionCommandStore,
                           request: DecisionCommandRequest, unfinished_attempt: UnfinishedBenchmarkAttempt,
                           created: str, material: bytes) -> DecisionCommandPreparation:
        execution = unfinished_attempt.execution
        assert execution is not None and execution.acceptance is not None and execution.candidate is not None
        observed = execution.acceptance.result
        intent = request.intent
        assert isinstance(intent, SharedReviewIntent) and intent.kind == OutputKind.WITH_CONTEXT
        basis = intent.context.basis
        assert basis.kind == "state"
        state = state_from_row(await read_state_row(connection, basis.state))
        prepared = prepare_decision_from_review_result(execution.candidate, state, execution.acceptance.context,
            observed.restored(), assessment_id=request.command_id, decision_id=request.command_id, reason=request.reason)
        assert prepared.assessment is not None
        accepted = CommandAcceptance(outcome=observed.outcome, observation=prepared.assessment.observation,
            violations=prepared.assessment.violations, operator_decision_requested=observed.operator_decision_requested)
        return commands._observed_preparation(request, created, prepared.assessment, accepted, prepared.decision, material)

    @staticmethod
    def _original_claims(unfinished_attempt: UnfinishedBenchmarkAttempt, material: bytes) -> None:
        execution = unfinished_attempt.execution
        assert execution is not None
        request = execution.requests[-1]
        original = NeutralVerifierInput.model_validate(strict_json_loads(request.messages[1].content))
        value = strict_json_loads(material)
        if not isinstance(value, dict) or value.get("claims") != original.claim_material_json:
            raise PersistenceError("COMMON_DECISION_SOURCE_DRIFT", "current sources differ from original one-verifier claim material")

    async def submit(self, value: CheckpointFinishRequest) -> RunFinishResult:
        async with self._selected(value) as (_, unfinished_attempt, _config, files):
            async with write_transaction(self._sources.engine) as connection:
                request = await self._request(connection, unfinished_attempt)
                locked_check = _LockedCompletion(request, files, self._sources, self._check)
                commands = DecisionCommandStore(self._sources, service_id=self._service_id, clock=self._clock, completion_check=locked_check)
                prior = (await connection.execute(select(decision_commands).where(
                    decision_commands.c.command_id == request.command_id))).mappings().one_or_none()
                if prior is not None:
                    saved_request = await commands._load_reserved_request(connection, request)
                    stored = (await connection.execute(select(decision_preparations).where(
                        decision_preparations.c.command_id == request.command_id))).mappings().one_or_none()
                    if stored is None:
                        raise PersistenceError("COMMON_DECISION_PREPARATION", "original preparation unavailable; never reassess")
                    actual = _document(stored, DecisionCommandPreparation)
                    self._original_claims(unfinished_attempt, actual.source_material.encode())
                    expected = await self._preparation(connection, commands, request, unfinished_attempt, cast(str, saved_request["created_at"]), actual.source_material.encode())
                    if _wire(actual) != _wire(expected):
                        raise PersistenceError("COMMON_DECISION_PREPARATION", "saved preparation differs from original completion")
                    await connection.run_sync(locked_check.verify_on, request)
                    existing = await commands._outcome(connection, request.command_id)
                else:
                    _, created = await commands._reserve_on(connection, request)
                    loaded = await load_decision_sources(self._sources, connection, request)
                    material = loaded.material(request)
                    self._original_claims(unfinished_attempt, material)
                    preparation = await self._preparation(connection, commands, request, unfinished_attempt, created, material)
                    await commands._save_preparation_on(connection, request, preparation)
                    loaded = await load_decision_sources(self._sources, connection, request)
                    if loaded.material(request) != material:
                        raise PersistenceError("COMMON_DECISION_SOURCE_DRIFT", "current sources changed before preparation publication")
                    await connection.run_sync(locked_check.verify_on, request)
                    existing = None
            outcome = existing if existing is not None else await commands._finish(request)
            return RunFinishResult(request, outcome)

    async def outcome(self, value: CheckpointFinishRequest) -> RunFinishResult | None:
        """Read the saved decision for the state used when it was made."""
        async with self._selected(value) as (_, unfinished_attempt, _config, files):
            async with read_transaction(self._sources.engine) as connection:
                request = await self._request(connection, unfinished_attempt)
                locked_check = _LockedCompletion(request, files, self._sources, self._check)
                commands = DecisionCommandStore(self._sources, service_id=self._service_id, clock=self._clock, completion_check=locked_check)
                await connection.run_sync(locked_check.verify_on, request)
                result = await commands._outcome(connection, request.command_id)
            return None if result is None else RunFinishResult(request, result)
