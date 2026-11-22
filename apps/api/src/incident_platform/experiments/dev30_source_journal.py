"""Application-owned publication boundaries; exported JSON implements none of them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from incident_platform.experiments.dev30_source_binding import Dev30SourceBinding
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.output.common_model import CommonBasis
from incident_platform.scenario.scheduler import SubmissionResult

if TYPE_CHECKING:
    from incident_platform.experiments.dev30_source_observations import Dev30SourceReadReceipt


class IngestionJournal(Protocol):
    def bind_ingestion(self, binding: Dev30SourceBinding, context: RunContext, expected: tuple[bytes, ...]) -> None: ...
    def reserve_submission(self, index: int, original: bytes) -> None: ...
    def acknowledge_submission(self, index: int, result: SubmissionResult, original: AcceptedEvidence | None) -> None: ...


class SourceReadJournal(Protocol):
    def verify_current(self) -> None: ...
    def reserve_read(self, receipt_id: str, context: RunContext, basis: CommonBasis,
                     resource_id: str, operation: str) -> None: ...
    def record_read(self, receipt: Dev30SourceReadReceipt) -> None: ...
    def deliver_read(self, receipt_id: str, action_id: str) -> None: ...
