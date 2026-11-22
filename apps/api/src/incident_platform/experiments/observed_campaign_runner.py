"""Serial original-owner scheduling and publication recovery for all four arms."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic import TypeAdapter

from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.observed_attempt_runner import run_observed_attempt
from incident_platform.experiments.observed_campaign_checkpoint import (
    ObservedCheckpoint,
    ObservedCheckpointStore,
    attempt_payload,
    index_private_checkpoint_structure,
    _use_verified_parent,
    inspect_private_observed_checkpoint,
    observed_checkpoint_directory,
)
from incident_platform.experiments.observed_native_archive import (
    ObservedNativeAttempt,
    ObservedPendingAttempt,
    observed_usage,
    _write_observed_archive,
)
from incident_platform.experiments.observed_native_records import ObservedNativeConfig, memoize_observed_projection_digests
from incident_platform.experiments.observed_runtime_types import ObservedCampaignInstallation
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import ArtifactPath, FailureClass, path_safe_id
from incident_platform.experiments.runner import _utc_text
from incident_platform.output.observed_acceptance import (
    AcceptanceFailureKind,
    AcceptanceFailurePhase,
    observe_acceptance_failures,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.sop.development_profile import memoize_development_source_inspection


class ObservedCampaignPendingError(RuntimeError):
    """Original uncertain work remains retained; this does not authorize redispatch."""


_DURABLE_PHASES = frozenset({
    "attempt-execution", "finalize-pending",
    "archive-write", "checkpoint-commit", "current-head-check",
})
_DURABLE_STAGES = frozenset({
    "reserved", "ingestion", "reasoning", "verification", "terminal", "publication", "unresolved",
})


def durable_rejection_detail(error: BaseException) -> dict[str, str] | None:
    """Return only our finite durable labels, never the original error message."""
    if type(error) is not ValueError:
        return None
    value = getattr(error, "_dev30_durable_phase", None)
    if not isinstance(value, tuple) or len(value) != 2:
        return None
    phase, stage = value
    if not isinstance(phase, str) or phase not in _DURABLE_PHASES:
        return None
    detail = {"phase": phase}
    if isinstance(stage, str) and stage in _DURABLE_STAGES:
        detail["attempt_stage"] = stage
    return detail


@contextmanager
def _durable_phase(phase: str, stage: str | None = None) -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        if type(error) is ValueError and durable_rejection_detail(error) is None:
            setattr(error, "_dev30_durable_phase", (phase, stage))
        raise


ProgressPhase = Literal["B1-B3", "B4"]
ProgressKind = Literal["start", "attempt-start", "attempt-complete", "acceptance-failure"]
_ACCEPTANCE_PHASES = frozenset(get_args(AcceptanceFailurePhase))
_ACCEPTANCE_REASONS = frozenset(
    reason for literal in get_args(AcceptanceFailureKind) for reason in get_args(literal)
)


def durable_acceptance_detail(
    failure: tuple[AcceptanceFailurePhase, AcceptanceFailureKind] | None,
) -> str | None:
    if failure is None:
        return None
    phase, reason = failure
    if phase not in _ACCEPTANCE_PHASES or reason not in _ACCEPTANCE_REASONS:
        return None
    return f"{phase}/{reason}"
_SAFE_PROVIDER_CODES = frozenset({
    "openai-rate-limit", "openai-http-error", "openai-server-error", "openai-transport-error",
    "gemini-http-error", "gemini-transport-error",
})


@dataclass(frozen=True)
class ObservedCampaignProgress:
    """Operator-only snapshot; never serialized into checkpoints or evidence."""

    kind: ProgressKind
    phase: ProgressPhase
    condition: Literal["on", "off"]
    retained_cells: int
    planned_cells: int
    baseline: Literal["B1", "B2", "B3", "B4"] | None = None
    case_id: str | None = None
    status: str | None = None
    failure_class: FailureClass | None = None
    model_calls: int | None = None
    provider_code: str | None = None
    acceptance_failure: tuple[AcceptanceFailurePhase, AcceptanceFailureKind] | None = None


def _provider_code(attempt: ObservedNativeAttempt) -> str | None:
    # Provider payloads/exception strings never cross the progress boundary.
    selected = None
    for call in attempt.calls:
        error = call.result.error if call.result is not None else None
        code = error.provider_code if error is not None else None
        if code == "openai-rate-limit":
            return code
        if code in _SAFE_PROVIDER_CODES and selected is None:
            selected = code
    return selected


class OwnedObservedCampaignProducer:
    def __init__(self, installation: ObservedCampaignInstallation, *,
                 authority_directory: Path, bundle_directory: Path,
                 progress: Callable[[ObservedCampaignProgress], None] | None = None) -> None:
        self.installation, self.plan = installation, installation.plan
        self.authority_root = authority_directory
        self.bundles = bundle_directory
        self.cases = {case.case_id: case for case in load_dev30_catalog(installation.environment.repository_root)}
        self.authority = observed_checkpoint_directory(authority_directory, self.plan)
        self.head: ObservedCheckpoint | None = None
        self._verified_hot_head: ObservedCheckpoint | None = None
        self.progress = progress

    def _progress(
        self,
        kind: ProgressKind,
        phase: ProgressPhase,
        *,
        config: ObservedNativeConfig | None = None,
        attempt: ObservedNativeAttempt | None = None,
        acceptance_failure: tuple[AcceptanceFailurePhase, AcceptanceFailureKind] | None = None,
    ) -> None:
        if self.progress is None:
            return
        attempts = self.head.verified.attempts if self.head else ()
        planned = {
            item.config_id for item in self.plan.configs
            if (item.configuration == "B4") == (phase == "B4")
        }
        retained = {item.record.config_id for item in attempts} & planned
        record = attempt.record if attempt is not None else None
        try:
            self.progress(ObservedCampaignProgress(
                kind=kind,
                phase=phase,
                condition=self.plan.configs[0].dt_condition,
                retained_cells=len(retained),
                planned_cells=len(planned),
                baseline=config.configuration if config else record.configuration if record else None,
                case_id=(
                    config.scenario.scenario_instance_id if config else
                    record.scenario_instance_id if record else None
                ),
                status=record.execution_status if record else None,
                failure_class=record.failure_class if record else None,
                model_calls=record.usage.llm_calls.value if record else None,
                provider_code=_provider_code(attempt) if attempt else None,
                acceptance_failure=acceptance_failure,
            ))
        except OSError:
            # A closed progress output must not interrupt owned execution.
            pass

    def _retained_progress(self, attempt: ObservedNativeAttempt) -> None:
        phase: ProgressPhase = "B4" if attempt.record.configuration == "B4" else "B1-B3"
        self._progress("attempt-complete", phase, attempt=attempt)

    def source(self, config: ObservedNativeConfig) -> ScenarioDefinition:
        source = self.cases[config.scenario.scenario_instance_id].scenario
        if config.scenario.event_sequence_identity != hash_event_sequence(source) or any(
            getattr(config.scenario, name) != getattr(source, name)
            for name in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant")
        ):
            raise ValueError("original scenario differs from frozen campaign selection")
        return source

    async def inspect(self) -> ObservedCheckpoint | None:
        if not self.authority.exists():
            self.head = None
            self._verified_hot_head = None
            return None
        self.head = await inspect_private_observed_checkpoint(self.authority_root, self.plan,
            source=self.source, verify_owned_artifacts=self.installation.verify_owned_artifacts)
        self._verified_hot_head = self.head
        return self.head

    async def inspect_review_pause(self) -> ObservedCheckpoint | None:
        """Confirm the same execution's verified B4 pause for display only."""
        head = self.head
        if head is not None and head is self._verified_hot_head:
            manifest = head.verified.manifest
            prerequisites = {item.config_id for item in self.plan.configs if item.configuration != "B4"}
            if (manifest.in_flight is None
                and not prerequisites.intersection(item.config_id for item in manifest.missing_or_unexecuted)):
                next_config = self._next()
                if next_config is not None and next_config.configuration == "B4":
                    # A changed trusted head is an integrity failure, not a reason
                    # to adopt newer bytes or replay the checkpoint.
                    return self._store().require_current_head(self.plan, head)
        return await self.inspect()

    def _store(self) -> ObservedCheckpointStore:
        return ObservedCheckpointStore(self.authority, source=self.source,
            verify_owned_artifacts=self.installation.verify_owned_artifacts)

    async def _publish(self, pending: ObservedPendingAttempt | None,
                       attempts: tuple[ObservedNativeAttempt, ...] | None = None) -> None:
        with memoize_observed_projection_digests():
            await self._publish_verified(pending, attempts)

    async def _publish_verified(self, pending: ObservedPendingAttempt | None,
                                attempts: tuple[ObservedNativeAttempt, ...] | None) -> None:
        environment = self.installation.environment
        parent = self.head
        store = self._store()
        actual = attempts if attempts is not None else (parent.verified.attempts if parent else ())
        sequence = parent.sequence + 1 if parent else 0
        # Every destination is immutable. A publication without a private commit
        # is never silently adopted as execution authority.
        batch_segment = TypeAdapter(ArtifactPath).validate_python(path_safe_id(self.plan.configs[0].batch_id))
        export_segment = TypeAdapter(ArtifactPath).validate_python(path_safe_id(environment.new_id()))
        directory = self.bundles / batch_segment / export_segment
        hot_parent = parent if parent is not None and parent is self._verified_hot_head else None
        stage = pending.stage if pending is not None else "publication" if parent is not None else None
        if hot_parent is not None:
            with _durable_phase("current-head-check", stage):
                store.require_current_head(self.plan, hot_parent)
        scope = (_use_verified_parent(self.authority, self.plan, hot_parent)
                 if hot_parent is not None else nullcontext())
        with _durable_phase("archive-write", stage), index_private_checkpoint_structure(), scope:
            await _write_observed_archive(directory, plan=self.plan, attempts=actual, source=self.source,
                verify_owned_artifacts=self.installation.verify_owned_artifacts,
                export_id=environment.new_id(), created_at=_utc_text(environment.clock()),
                checkpoint_sequence=sequence, parent_manifest_sha256=parent.manifest_sha256 if parent else None,
                pending=pending, authenticated_parent=hot_parent.verified if hot_parent is not None else None)
        with _durable_phase("checkpoint-commit", stage):
            if hot_parent is not None:
                self.head = await store._commit_current(directory, plan=self.plan, parent=hot_parent)
            else:
                self.head = await store.commit(directory, plan=self.plan, parent=parent)
        self._verified_hot_head = self.head

    async def _complete(self, attempt: ObservedNativeAttempt) -> None:
        assert self.head is not None and self.head.verified.manifest.in_flight is not None
        pending = self.head.verified.manifest.in_flight
        # A final failed tool/trace can follow the last successful retain callback.
        # Commit that original prefix before the completed payload is inspected:
        # the owner verifier must never authenticate completion from its own bundle.
        payload = attempt_payload(attempt)
        retained = ObservedPendingAttempt.model_validate(pending.model_copy(update={
            "execution": payload.execution,
            "action_trace": payload.action_trace, "ingestion_trace": payload.ingestion_trace,
            "inputs": payload.inputs, "journals": payload.journals,
            "terminal_artifacts": payload.terminal_artifacts,
            "reservation": pending.reservation.model_copy(update={"usage": attempt.record.usage}),
        }))
        if retained != pending:
            await self._publish(retained)
        # Now a restart can publish the exact completed payload without replay.
        finalized = ObservedPendingAttempt.model_validate(retained.model_copy(update={
            "stage": "publication", "completed_attempt": payload,
        }))
        await self._publish(finalized)
        if attempt.record.execution_status == "unresolved" or attempt.record.state_commit_status == "unresolved":
            raise ObservedCampaignPendingError("original external outcome remains unresolved")
        await self._publish(None, (*self.head.verified.attempts, attempt))
        self._retained_progress(attempt)

    async def _resume_pending(self) -> None:
        assert self.head is not None
        pending = self.head.verified.manifest.in_flight
        if pending is None:
            return
        if pending.completed_attempt is not None:
            actual = pending.completed_attempt.restored()
            if actual.record.execution_status == "unresolved" or actual.record.state_commit_status == "unresolved":
                raise ObservedCampaignPendingError("original completion has unresolved external effects")
            await self._publish(None, (*self.head.verified.attempts, actual))
            self._retained_progress(actual)
            return
        recover = self.installation.recover_attempt
        if recover is None:
            raise ObservedCampaignPendingError("original interrupted attempt requires its installed owner reconciler")
        config = next(value for value in self.plan.configs if value.config_id == pending.reservation.config_id)
        recovered = await recover(config, pending)
        if recovered is None:
            raise ObservedCampaignPendingError("original owners have no settled recoverable outcome")
        await self._complete(recovered)

    def _next(self) -> ObservedNativeConfig | None:
        assert self.head is not None
        # Complete prerequisite arms before asking for explicit B4 admission.
        for config in sorted(self.plan.configs, key=lambda value: value.configuration == "B4"):
            previous = tuple(attempt for attempt in self.head.verified.attempts if attempt.record.config_id == config.config_id)
            if not previous:
                return config
            last = previous[-1].record
            if last.execution_status == "unresolved" or last.state_commit_status == "unresolved":
                raise ObservedCampaignPendingError("unresolved original attempt cannot be retried")
            retry = config.common_factors.inference.retry
            if len(previous) < retry.max_attempts and last.failure_class in retry.retry_on:
                return config
        return None

    async def run(
        self, *, resume: bool | None, max_new_attempts: int | None = None
    ) -> ObservedCheckpoint:
        if max_new_attempts is not None and max_new_attempts < 1:
            raise ValueError("the invocation attempt limit must be positive")
        await self.inspect()
        if resume is None:
            resume = self.head is not None
        if resume and self.head is None:
            raise CheckpointConflictError("resume requires the installed original checkpoint")
        if not resume and self.head is not None:
            raise CheckpointConflictError("execute cannot replace an existing original campaign")
        self._progress("start", "B1-B3")
        if self.head is None:
            await self._publish(None)
        else:
            await self._resume_pending()
        dispatched = 0
        while (max_new_attempts is None or dispatched < max_new_attempts) and (
            (config := self._next()) is not None
        ):
            assert self.head is not None
            attempts = self.head.verified.attempts
            reference = None
            if config.configuration == "B4":
                await self.installation.admit_b4(config, self.head.verified)
                assert config.reference_b3 is not None
                original = tuple(value for value in attempts if value.record.config_id == config.reference_b3.config_id)
                if not original or original[-1].record.execution_status == "unresolved" or original[-1].record.state_commit_status == "unresolved":
                    raise ObservedCampaignPendingError("B4 requires its original settled same-condition B3 reference")
                reference = original[-1].record.run_id
            phase: ProgressPhase = "B4" if config.configuration == "B4" else "B1-B3"
            self._progress("attempt-start", phase, config=config)
            previous = tuple(value for value in attempts if value.record.config_id == config.config_id)
            env = self.installation.environment
            pending = ObservedPendingAttempt(reservation=ReservedAttempt(config_id=config.config_id,
                run_id=env.new_id(), trace_id=env.new_id(), retry_of_run_id=previous[-1].record.run_id if previous else None,
                usage=observed_usage((), ())), incident_id=env.new_id(), ingestion_trace_id=env.new_id(),
                execution_id=env.new_id(), reference_b3_run_id=reference, started_at=_utc_text(env.clock()),
                scenario=self.source(config), stage="reserved", initial_snapshot_id=None, current_basis=None,
                execution=None, action_trace=None, ingestion_trace=None, inputs={}, journals={}, terminal_artifacts={},
                completed_attempt=None)
            # Reuse static source semantics only within this attempt. Each source
            # or owner check still reads the original bytes and current owner state.
            with memoize_development_source_inspection():
                await self._publish(pending)
                dispatched += 1
                def acceptance_failed(
                    failed_phase: AcceptanceFailurePhase, reason: AcceptanceFailureKind,
                ) -> None:
                    self._progress("acceptance-failure", phase, config=config,
                                   acceptance_failure=(failed_phase, reason))

                observer = (observe_acceptance_failures(acceptance_failed)
                            if self.progress is not None else nullcontext())
                with _durable_phase("attempt-execution"), observer:
                    actual = await run_observed_attempt(config, pending, env, publish=self._publish)
                with _durable_phase("finalize-pending", "publication"):
                    await self._complete(actual)
        assert self.head is not None
        return self.head
