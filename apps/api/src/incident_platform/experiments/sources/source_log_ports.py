"""Define how a run records and reads source activity."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from incident_platform.experiments.sources.case_sources import CaseSources
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.output.reference_output import CommonBasis
from incident_platform.scenario.scheduler import SubmissionResult

if TYPE_CHECKING:
    from incident_platform.experiments.sources.source_reads import CaseSourceRead


class IngestionLog(Protocol):
    def bind_ingestion(self, binding: CaseSources, context: RunContext, expected: tuple[bytes, ...]) -> None: ...
    def reserve_submission(self, index: int, original: bytes) -> None: ...
    def acknowledge_submission(self, index: int, result: SubmissionResult, original: AcceptedEvidence | None) -> None: ...


class SourceReadLog(Protocol):
    def verify_current(self) -> None: ...
    def reserve_read(self, receipt_id: str, context: RunContext, basis: CommonBasis,
                     resource_id: str, operation: str) -> None: ...
    def record_read(self, receipt: CaseSourceRead) -> None: ...
    def deliver_read(self, receipt_id: str, action_id: str) -> None: ...
