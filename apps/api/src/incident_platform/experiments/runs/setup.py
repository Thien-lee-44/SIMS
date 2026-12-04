"""Install run dependencies and select the runner for a checked configuration."""

import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.settings import ObservedNativeConfig, ObservedNativePlan
from incident_platform.experiments.runs.case_workflow import CaseWorkflow, choose_case_workflow
from incident_platform.experiments.runs.evidence_attempt import (
    Clock,
    IdSource,
    Monotonic,
    _utc_text,
)
from incident_platform.experiments.runs.run_dependencies import (
    ObservedAttemptEnvironment,
    ObservedAttemptIds,
    ObservedCampaignInstallation,
    RunEvidenceInput,
)
from incident_platform.experiments.sources.setup_case_sources import CaseSourceSetup
from incident_platform.experiments.storage.archive import (
    CheckSavedAttempt,
    UnfinishedCaseAttempt,
    observed_usage,
)
from incident_platform.guidance.service import GuidanceService
from incident_platform.inference.model import RunContext
from incident_platform.inference.port import InferenceAdapter
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.model import ScenarioDefinition

if TYPE_CHECKING:
    from incident_platform.persistence.roles.source_role_history_store import RoutingFactsReader

def _new_run_id() -> str:
    return "observed-" + uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class RunnerFactory:
    """Give each run new IDs and the installed source readers and stores."""

    new_id: IdSource = _new_run_id
    clock: Clock = _now
    monotonic: Monotonic = time.monotonic
    workflow_for: Callable[[ObservedNativeConfig], CaseWorkflow] = choose_case_workflow

    def create(
        self, plan: ObservedNativePlan, *,
        repository_root: Path, catalog: ValidatedCatalog, store: PostgresStore,
        service_id: str, adapter_factory: Callable[[ObservedNativeConfig], InferenceAdapter],
        sources_for: Callable[[ObservedNativeConfig, ObservedAttemptIds], CaseSourceSetup],
        raw_for: Callable[[RunContext], RunEvidenceInput | Awaitable[RunEvidenceInput]],
        routing_facts_reader: "RoutingFactsReader", verify_artifacts: CheckSavedAttempt,
        check_recorded_attempt: CheckSavedAttempt | None, parallel_case_limit: int = 1,
        guidance: GuidanceService | None = None, close: Callable[[], Awaitable[None]] | None = None,
    ) -> ObservedCampaignInstallation:
        workflows = {config.config_id: self.workflow_for(config) for config in plan.configs}
        environment = ObservedAttemptEnvironment(
            repository_root=repository_root, catalog=catalog, store=store,
            adapter_factory=adapter_factory, sources_for=sources_for, raw_for=raw_for,
            routing_facts_reader=routing_facts_reader, service_id=service_id,
            new_id=self.new_id, clock=self.clock, monotonic=self.monotonic,
            workflow_for=lambda config: workflows[config.config_id],
        )
        return ObservedCampaignInstallation(
            plan, environment, verify_artifacts, close or store.close,
            check_recorded_attempt=check_recorded_attempt,
            parallel_case_limit=parallel_case_limit, guidance=guidance,
        )


def reserve_attempt(
    config: ObservedNativeConfig, scenario: ScenarioDefinition,
    environment: ObservedAttemptEnvironment, *,
    previous_run_id: str | None,
) -> UnfinishedCaseAttempt:
    return UnfinishedCaseAttempt(
        reservation=ReservedAttempt(
            config_id=config.config_id, run_id=environment.new_id(), trace_id=environment.new_id(),
            retry_of_run_id=previous_run_id, usage=observed_usage((), ()),
        ),
        incident_id=environment.new_id(), ingestion_trace_id=environment.new_id(),
        execution_id=environment.new_id(),
        started_at=_utc_text(environment.clock()), scenario=scenario, stage="reserved",
        initial_saved_state_id=None, current_basis=None, execution=None, action_trace=None,
        ingestion_trace=None, inputs={}, role_history_files={}, decision_files={}, completed_attempt=None,
    )
