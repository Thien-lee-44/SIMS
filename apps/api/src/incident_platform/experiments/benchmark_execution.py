"""One actual owned B1/B2/B3 matrix; imported archives are inspection-only."""

from collections.abc import Awaitable, Callable
from pathlib import Path

from incident_platform.experiments.attempt_matrix import (
    AttemptCell,
    AttemptObservation,
    run_reserved_matrix,
)
from incident_platform.experiments.benchmark_archive import write_benchmark
from incident_platform.experiments.benchmark_checkpoint import (
    BenchmarkCheckpoint,
    BenchmarkCheckpointStore,
)
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6
from incident_platform.experiments.benchmark_plan import (
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
)
from incident_platform.experiments.benchmark_roles import BenchmarkRoleProducer
from incident_platform.experiments.benchmark_runner import (
    BenchmarkAttemptLog,
    BenchmarkEnvironment,
    benchmark_source,
    run_benchmark_attempt,
)
from incident_platform.experiments.benchmark_single import NeutralSingleAttempt
from incident_platform.experiments.common_terminal import CommonTerminalStore
from incident_platform.experiments.paired_execution import UncertainExecutionError
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.runner import _utc_text
from incident_platform.experiments.state_tool_application import StateToolApplication
from incident_platform.experiments.terminal_action import (
    CommonTerminalRequest,
    TerminalActionRecord,
    TerminalServiceResult,
    observe_terminal_stage,
)
from incident_platform.inference.model import Measurement
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.five_role_producer import common_source_request
from incident_platform.persistence.five_role_terminal import (
    NeutralRoleTerminalRequest,
    NeutralRoleTerminalStore,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.state.binding import StateHashRef
from incident_platform.tracing.model import ConfigRefV6


class OwnedBenchmarkProducer:
    """Callable producer, not a public register-observed-result/import API.

    Actual reserve→invoke→observe callbacks are private to this installed run.
    The development filesystem chain owns those observations; B2/B3 State and
    terminal commits continue to require their genuine PostgreSQL owners.
    """

    def __init__(self, plan: FrozenBenchmarkPlan, environment: BenchmarkEnvironment, *,
                 authority_directory: Path, bundle_directory: Path, owner_id: str) -> None:
        self._plan = FrozenBenchmarkPlan.model_validate(plan)
        self._environment, self._bundles, self._owner_id = environment, bundle_directory, owner_id
        self._source: Callable[[ExperimentConfigV6], ScenarioDefinition] = lambda config: benchmark_source(config, self._environment.common)
        self._checkpoints = BenchmarkCheckpointStore(authority_directory, source=self._source)
        self._head: BenchmarkCheckpoint | None = None
        self._log = BenchmarkAttemptLog()
        self._running = False

    async def inspect(self) -> BenchmarkCheckpoint | None:
        """Original structural history only; zero provider/semantic assessment calls."""
        return await self._checkpoints.latest(self._plan)

    async def _publish(self, pending: PendingBenchmarkAttempt | None) -> None:
        head = self._head
        sequence = head.sequence + 1 if head else 0
        target = self._bundles / f"checkpoint-{sequence:08d}"
        await write_benchmark(target, plan=self._plan, attempts=self._log.attempts,
            source=self._source, export_id=f"checkpoint-{sequence:08d}",
            created_at=_utc_text(self._environment.common.clock()), checkpoint_sequence=sequence,
            parent_manifest_sha256=head.manifest_sha256 if head else None, in_flight=pending)
        self._head = await self._checkpoints.commit(target, plan=self._plan, parent=head)

    async def _terminal(self, adapter: NeutralSingleAttempt | BenchmarkRoleProducer, snapshot: PendingBenchmarkAttempt,
                        retain: Callable[[tuple[TerminalActionRecord, ...]], Awaitable[None]]) -> tuple[TerminalActionRecord, ...]:
        head = self._head
        assert head is not None and snapshot.execution is not None and snapshot.execution.acceptance is not None
        execution = snapshot.execution
        assert execution.acceptance is not None
        basis = execution.acceptance.context.basis
        if not isinstance(basis, StateOutputBasis):
            raise TypeError("raw B1 cannot enter terminal State service")
        config = next(config for config in self._plan.configs if config.config_id == snapshot.reservation.config_id)
        assert isinstance(config.config_hash, ConfigHashV6)
        selector: CommonTerminalRequest | NeutralRoleTerminalRequest
        request = None
        if isinstance(adapter, NeutralSingleAttempt):
            sources = self._environment.terminal_sources
            if sources is None or not isinstance(adapter.application, StateToolApplication) or adapter.application.observation_store is not sources:
                raise ValueError("B2 terminal bridge requires the actual source production owner")
            store = CommonTerminalStore(self._checkpoints, self._plan, sources, owner_id=self._owner_id,
                clock=lambda: _utc_text(self._environment.common.clock()))
            selector = CommonTerminalRequest(schema_id="common_terminal_request", schema_version="1.0.0",
                owner_id=self._owner_id, run_id=execution.run_id, checkpoint_sequence=head.sequence,
                checkpoint_hash=StateHashRef(value=head.manifest_sha256, hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1"))

            async def invoke() -> TerminalServiceResult:
                assert isinstance(selector, CommonTerminalRequest)
                return await store.submit(selector)
        else:
            history = await adapter.inspect_structure(execution.run_id)
            selector = NeutralRoleTerminalRequest(schema_id="role_terminal_request", schema_version="3.0.0",
                capability="owned-neutral-five-role-terminal-commit-r1", owner_id=history.execution.owner_id,
                execution_id=history.execution.execution_id, completion_sequence=len(history.events) - 1,
                completion_hash=history.last_hash)
            request = common_source_request(history)
            role_store = NeutralRoleTerminalStore(adapter, clock=lambda: _utc_text(self._environment.common.clock()))

            async def invoke() -> TerminalServiceResult:
                assert isinstance(selector, NeutralRoleTerminalRequest) and request is not None
                return TerminalServiceResult(request, await role_store.submit(selector))
        records = snapshot.terminal_actions
        initial = TerminalActionRecord(schema_id="terminal_action_record", schema_version="1.0.0",
            action_id=self._environment.common.new_id(), run_id=execution.run_id, trace_id=execution.trace_id,
            incident_id=execution.incident_id, config=ConfigRefV6(schema_id="experiment_config", schema_version="6.0.0",
                config_id=config.config_id, config_hash=config.config_hash), operation="submit", selector=selector,
            acceptance_basis=basis.state, status="running", started_at=_utc_text(self._environment.common.clock()),
            finished_at=None, duration_ms=Measurement.unavailable("terminal-in-progress"), timing_unavailable_reason="terminal-in-progress",
            request=request, outcome=None, error_code=None)

        async def retained(action: TerminalActionRecord) -> None:
            nonlocal records
            records = (*snapshot.terminal_actions, action)
            await retain(records)

        await observe_terminal_stage(initial, invoke=invoke, retain=retained,
            clock=self._environment.common.clock, monotonic=self._environment.common.monotonic)
        return records

    async def execute(self) -> BenchmarkCheckpoint:
        if self._running:
            raise UncertainExecutionError("installed producer already has an active execution")
        self._running = True
        try:
            for config in self._plan.configs:
                self._source(config)
            self._head = await self.inspect()
            self._log = BenchmarkAttemptLog()
            if self._head is not None:
                if self._head.verified.manifest.in_flight is not None:
                    raise UncertainExecutionError("original reserved work requires owned inspection/reconciliation; never redispatch")
                for attempt in self._head.verified.attempts:
                    self._log.reserve(attempt.record.run_id, attempt.record.trace_id)
                    self._log.add(attempt)
            else:
                await self._publish(None)
            configs = {config.config_id: config for config in self._plan.configs}

            async def commit(reservation: ReservedAttempt | None) -> None:
                pending = None if reservation is None else PendingBenchmarkAttempt(reservation=reservation,
                    execution=None, action_trace=None, ingestion_trace=None, recovery=None, inputs={}, terminal_actions=())
                await self._publish(pending)

            async def execute(reservation: ReservedAttempt) -> None:
                await run_benchmark_attempt(configs[reservation.config_id], self._environment, self._log,
                    reservation=reservation, publish=self._publish, terminal=self._terminal)

            await run_reserved_matrix(tuple(AttemptCell(config.config_id, config.common_factors.inference.retry)
                for config in self._plan.configs), observations=lambda: tuple(AttemptObservation(
                    attempt.record.config_id, attempt.record.run_id, attempt.record.failure_class) for attempt in self._log.attempts),
                new_id=self._environment.common.new_id, commit=commit, execute=execute,
                can_finalize=self._log.can_finalize)
            assert self._head is not None
            return self._head
        finally:
            self._running = False
