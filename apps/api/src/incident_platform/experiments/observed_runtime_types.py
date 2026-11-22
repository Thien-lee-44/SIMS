"""Explicit application dependencies for the observation-only native campaign.

These objects are installed capabilities, not JSON readiness flags. Provider,
canonical storage, original source checkpoints and B4 admission are supplied by
the application's concrete installation; no default model or seed is selected.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from incident_platform.agents.router import RoutingDeriver
from incident_platform.contracts.raw_evidence import RawEvidenceOwner, RawSelectionKey
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.dev30_source_installation import Dev30SourceInstallation
from incident_platform.experiments.observed_native_archive import (
    InspectedObservedArchive,
    ObservedNativeAttempt,
    ObservedPendingAttempt,
    OwnedArtifactVerifier,
)
from incident_platform.experiments.observed_native_records import ObservedNativeConfig, ObservedNativePlan
from incident_platform.experiments.runner import Clock, IdSource, Monotonic
from incident_platform.inference.model import RunContext
from incident_platform.inference.port import InferenceAdapter
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.scheduler import EvidenceSink

@dataclass(frozen=True)
class ObservedAttemptIds:
    config_id: str
    run_id: str
    trace_id: str
    incident_id: str
    ingestion_trace_id: str
    execution_id: str
    retry_of_run_id: str | None
    reference_b3_run_id: str | None

    def __post_init__(self) -> None:
        for value in (self.config_id, self.run_id, self.trace_id, self.incident_id,
                      self.ingestion_trace_id, self.execution_id,
                      self.retry_of_run_id, self.reference_b3_run_id):
            if value is not None:
                TypeAdapter(StableId).validate_python(value)
        if self.trace_id == self.ingestion_trace_id or self.run_id == self.retry_of_run_id:
            raise ValueError("original observed attempt requires distinct trace/retry identities")


@dataclass(frozen=True)
class RawIngestionOwner:
    """Original canonical sink and independently readable raw evidence selection."""

    sink: EvidenceSink
    evidence: RawEvidenceOwner
    selection_key: RawSelectionKey


@dataclass(frozen=True)
class ObservedAttemptEnvironment:
    repository_root: Path
    catalog: ValidatedCatalog
    store: PostgresStore | None
    adapter_factory: Callable[[ObservedNativeConfig], InferenceAdapter]
    sources_for: Callable[[ObservedNativeConfig, ObservedAttemptIds], Dev30SourceInstallation]
    raw_for: Callable[[RunContext], RawIngestionOwner | Awaitable[RawIngestionOwner]]
    routing_deriver: RoutingDeriver
    owner_id: str
    new_id: IdSource
    clock: Clock
    monotonic: Monotonic


@dataclass(frozen=True)
class ObservedCampaignInstallation:
    plan: ObservedNativePlan
    environment: ObservedAttemptEnvironment
    verify_owned_artifacts: OwnedArtifactVerifier
    admit_b4: Callable[[ObservedNativeConfig, InspectedObservedArchive], Awaitable[None]]
    close: Callable[[], Awaitable[None]]
    recover_attempt: Callable[[ObservedNativeConfig, ObservedPendingAttempt],
                              Awaitable[ObservedNativeAttempt | None]] | None = None
    verify_live_artifacts: OwnedArtifactVerifier | None = None
