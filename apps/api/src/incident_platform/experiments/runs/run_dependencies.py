"""Keep the installed model, storage and source readers for a run."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import RawEvidenceReader, RawSelectionKey
from incident_platform.experiments.inputs.settings import ObservedNativeConfig, ObservedNativePlan
from incident_platform.experiments.runs.case_workflow import CaseWorkflow, choose_case_workflow
from incident_platform.experiments.runs.evidence_attempt import Clock, IdSource, Monotonic
from incident_platform.experiments.sources.setup_case_sources import CaseSourceSetup
from incident_platform.experiments.storage.archive import (
    CheckSavedAttempt,
)
from incident_platform.guidance.service import GuidanceService
from incident_platform.inference.model import RunContext
from incident_platform.inference.port import InferenceAdapter
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.scheduler import EvidenceSender

if TYPE_CHECKING:
    from incident_platform.persistence.roles.source_role_history_store import RoutingFactsReader


@dataclass(frozen=True)
class ObservedAttemptIds:
    config_id: str
    run_id: str
    trace_id: str
    incident_id: str
    ingestion_trace_id: str
    execution_id: str
    retry_of_run_id: str | None

    def __post_init__(self) -> None:
        for value in (self.config_id, self.run_id, self.trace_id, self.incident_id,
                      self.ingestion_trace_id, self.execution_id,
                      self.retry_of_run_id):
            if value is not None:
                TypeAdapter(StableId).validate_python(value)
        if self.trace_id == self.ingestion_trace_id or self.run_id == self.retry_of_run_id:
            raise ValueError("original observed attempt requires distinct trace/retry identities")


@dataclass(frozen=True)
class RunEvidenceInput:
    """Send evidence and read the saved evidence selected for this run."""

    sender: EvidenceSender
    evidence: RawEvidenceReader
    selection_key: RawSelectionKey


@dataclass(frozen=True)
class ObservedAttemptEnvironment:
    repository_root: Path
    catalog: ValidatedCatalog
    store: PostgresStore | None
    adapter_factory: Callable[[ObservedNativeConfig], InferenceAdapter]
    sources_for: Callable[[ObservedNativeConfig, ObservedAttemptIds], CaseSourceSetup]
    raw_for: Callable[[RunContext], RunEvidenceInput | Awaitable[RunEvidenceInput]]
    routing_facts_reader: "RoutingFactsReader"
    service_id: str
    new_id: IdSource
    clock: Clock
    monotonic: Monotonic
    workflow_for: Callable[[ObservedNativeConfig], CaseWorkflow] = choose_case_workflow


@dataclass(frozen=True)
class ObservedCampaignInstallation:
    plan: ObservedNativePlan
    environment: ObservedAttemptEnvironment
    check_run_artifacts: CheckSavedAttempt
    close: Callable[[], Awaitable[None]]
    check_recorded_attempt: CheckSavedAttempt | None = None
    parallel_case_limit: int = 1
    guidance: GuidanceService | None = None
