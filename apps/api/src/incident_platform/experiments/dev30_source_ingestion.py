"""Observe actual DEV30 deliveries before granting case-bound source access."""

from datetime import datetime

import rfc8785

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import Dev30SourceBinding
from incident_platform.experiments.dev30_source_journal import IngestionJournal
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    record_from_submission,
    validated_evidence_identity,
)
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.scheduler import (
    EvidenceSink,
    EvidenceSubmission,
    ReplayConfig,
    SubmissionResult,
    build_submissions,
)


def _submission_bytes(value: EvidenceSubmission) -> bytes:
    return rfc8785.dumps({
        "run_id": value.run_id, "scenario_id": value.scenario_id,
        "scenario_version": value.scenario_version, "event_id": value.event_id,
        "sequence": value.sequence, "observed_at": value.observed_at,
        "received_at": value.received_at,
        "evidence_input": value.evidence_input.model_dump(mode="json", exclude_unset=True),
    })


def accepted_evidence_bytes(value: AcceptedEvidence) -> bytes:
    """Exact original canonical content and first delivery, not identity-only equality."""
    return rfc8785.dumps({"record": dump_evidence(value.record),
                         "delivery": value.delivery.model_dump(mode="json")})


class Dev30CaseIngestion:
    """An installed wrapper observes real acknowledgments; JSON cannot install one.

    This object never ingests twice or resumes an uncertain submission. It does
    not manufacture State receipts; the wrapped native sink remains their owner.
    """

    def __init__(self, binding: Dev30SourceBinding, context: RunContext, sink: EvidenceSink,
                 *, journal: IngestionJournal | None = None) -> None:
        binding._recheck()
        self.binding = binding
        self.context = RunContext.model_validate(context)
        case = next(case for case in load_dev30_catalog(binding.root) if case.case_id == binding.case_id)
        scenario = case.scenario
        loaded = LoadedScenario(ScenarioRunContext(
            scenario.scenario_id, scenario.scenario_version, scenario.scenario_instance_id,
            scenario.evidence_variant, "owned-dev30-catalog",
        ), scenario.events)
        self._expected = build_submissions(
            loaded, ReplayConfig(datetime.fromisoformat(binding.replay_origin), "unpaced"), context.run_id,
        )
        self._expected_bytes = tuple(_submission_bytes(item) for item in self._expected)
        self._journal = journal
        if journal is not None:
            journal.bind_ingestion(binding, self.context, self._expected_bytes)
        self._sink = sink
        self._offset = 0
        self._pending = False
        self._failed = False
        self._canonical: dict[str, tuple[str, AcceptedEvidence]] = {}

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        if self._pending or self._offset >= len(self._expected):
            raise RawSourceError("DEV30_INGESTION_UNSETTLED", "original delivery cannot be repeated or resumed")
        original_bytes = self._expected_bytes[self._offset]
        if _submission_bytes(submission) != original_bytes:
            raise RawSourceError("DEV30_DELIVERY_MISMATCH", "delivery differs from pinned case, chronology or run")
        # Snapshot before invoking the sink; it must not mutate the checked input.
        selected = self._expected[self._offset]
        record, identity = validated_evidence_identity(record_from_submission(selected))
        original = AcceptedEvidence(record, EvidenceDelivery.from_submission(selected))
        known = self._canonical.get(record.evidence_id)
        expected_status = "accepted" if known is None else ("duplicate" if known[0] == identity else "rejected")
        self._pending = True
        if self._journal is not None:
            self._journal.reserve_submission(self._offset, original_bytes)
        result = await self._sink.submit(submission)
        if not isinstance(result, SubmissionResult) or result.status not in ("accepted", "duplicate", "rejected"):
            self._failed = True
            self._pending = False
            raise RawSourceError("DEV30_INGESTION_FAILED", "original sink returned an invalid acknowledgment")
        if result.status != expected_status or result.status == "rejected":
            # Preserve the real native outcome and remaining delivery sequence.
            # A rejected/mismatched observation cannot later grant source access.
            self._failed = True
        if _submission_bytes(submission) != original_bytes:
            self._failed = True
            raise RawSourceError("DEV30_DELIVERY_MISMATCH", "original delivery changed during ingestion")
        if self._journal is not None:
            self._journal.acknowledge_submission(self._offset, result,
                original if known is None and result.status == "accepted" else None)
        if known is None and result.status == "accepted":
            self._canonical[record.evidence_id] = identity, original
        self._offset += 1
        self._pending = False
        return result

    def require_complete(self) -> None:
        if self._pending or self._failed or self._offset != len(self._expected):
            raise RawSourceError("DEV30_INGESTION_INCOMPLETE", "case-bound sources require complete acknowledged native ingestion")

    def _restore_acknowledged(self, outcomes: tuple[tuple[SubmissionResult, bytes | None], ...]) -> None:
        """Private checkpoint path; never submit or infer an absent acknowledgment."""
        if self._offset or self._pending or self._canonical or len(outcomes) != len(self._expected):
            raise RawSourceError("DEV30_INGESTION_INCOMPLETE", "original complete ingestion is required")
        for selected, (result, retained) in zip(self._expected, outcomes, strict=True):
            record, identity = validated_evidence_identity(record_from_submission(selected))
            original = AcceptedEvidence(record, EvidenceDelivery.from_submission(selected))
            known = self._canonical.get(record.evidence_id)
            expected = "accepted" if known is None else ("duplicate" if known[0] == identity else "rejected")
            expected_bytes = accepted_evidence_bytes(original) if known is None and result.status == "accepted" else None
            if result.status != expected or result.status == "rejected" or retained != expected_bytes:
                raise RawSourceError("DEV30_INGESTION_INCOMPLETE", "retained acknowledgment does not prove original complete ingestion")
            if known is None:
                self._canonical[record.evidence_id] = identity, original
            self._offset += 1
        self.require_complete()

    @property
    def expected_evidence(self) -> tuple[AcceptedEvidence, ...]:
        self.require_complete()
        return tuple(value[1] for value in self._canonical.values())
