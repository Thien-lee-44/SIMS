"""Check and record each planned report before allowing source reads."""

from datetime import datetime

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.raw_evidence import EVIDENCE_DELIVERY_UNCONFIRMED, RawSourceError
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.case_sources import CaseSources
from incident_platform.experiments.sources.source_log_ports import IngestionLog
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    record_from_submission,
    validated_evidence_identity,
)
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSender,
    EvidenceSubmission,
    ReplayConfig,
    SubmissionResult,
    build_submissions,
)
from incident_platform.scenario.variants import instance_id


def _submission_bytes(value: EvidenceSubmission) -> bytes:
    return write_stable_json({
        "run_id": value.run_id, "scenario_id": value.scenario_id,
        "scenario_input_id": value.scenario_input_id, "event_id": value.event_id,
        "sequence": value.sequence, "observed_at": value.observed_at,
        "received_at": value.received_at,
        "evidence_input": value.evidence_input.model_dump(mode="json", exclude_unset=True),
    })


def accepted_evidence_bytes(value: AcceptedEvidence) -> bytes:
    """Compare the contents and details of the first delivery."""
    return write_stable_json({"record": dump_evidence(value.record),
                         "delivery": value.delivery.model_dump(mode="json")})


class CaseEvidenceIngestion:
    """An installed wrapper observes real acknowledgments; JSON cannot install one.

    This object never ingests twice or resumes an uncertain submission. It does
    not manufacture State receipts; the wrapped store issues them.
    """

    def __init__(self, binding: CaseSources, context: RunContext, sender: EvidenceSender,
                 *, ingestion_log: IngestionLog | None = None) -> None:
        binding._recheck()
        self.binding = binding
        self.context = RunContext.model_validate(context)
        case = next(case for case in load_comparison_cases(binding.root) if case.case_id == binding.case_id)
        scenario = case.scenario
        directory = "fire" if case.family == "fire_smoke" else "equipment"
        source_path = f"{directory}/{scenario.scenario_id}/{scenario.scenario_input_id}.json"
        loaded = LoadedScenario(ScenarioRunContext(
            scenario.scenario_id, scenario.scenario_input_id,
            instance_id(scenario.scenario_id, scenario.evidence_variant),
            scenario.evidence_variant, source_path,
        ), scenario.events)
        self._expected = build_submissions(
            loaded, ReplayConfig(datetime.fromisoformat(binding.replay_origin), "unpaced"), context.run_id,
        )
        self._expected_bytes = tuple(_submission_bytes(item) for item in self._expected)
        self._ingestion_log = ingestion_log
        if ingestion_log is not None:
            ingestion_log.bind_ingestion(binding, self.context, self._expected_bytes)
        self._sender = sender
        self._offset = 0
        self._waiting_for_ingestion_confirmation = False
        self._failed = False
        self._accepted_records: dict[str, tuple[str, AcceptedEvidence]] = {}

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        if self._waiting_for_ingestion_confirmation or self._offset >= len(self._expected):
            raise RawSourceError(EVIDENCE_DELIVERY_UNCONFIRMED, "original delivery cannot be repeated or resumed")
        original_bytes = self._expected_bytes[self._offset]
        if _submission_bytes(submission) != original_bytes:
            raise RawSourceError("EVIDENCE_DELIVERY_MISMATCH", "delivery differs from pinned case, chronology or run")
        # Copy the data before calling the sender; it must not mutate the checked input.
        selected = self._expected[self._offset]
        record, identity = validated_evidence_identity(record_from_submission(selected))
        original = AcceptedEvidence(record, EvidenceDelivery.from_submission(selected))
        known = self._accepted_records.get(record.evidence_id)
        expected_status = SUBMISSION_ACCEPTED if known is None else (SUBMISSION_DUPLICATE if known[0] == identity else SUBMISSION_REJECTED)
        self._waiting_for_ingestion_confirmation = True
        if self._ingestion_log is not None:
            self._ingestion_log.reserve_submission(self._offset, original_bytes)
        result = await self._sender.submit(submission)
        if not isinstance(result, SubmissionResult) or result.status not in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE, SUBMISSION_REJECTED):
            self._failed = True
            self._waiting_for_ingestion_confirmation = False
            raise RawSourceError("INVALID_EVIDENCE_ACKNOWLEDGMENT", "The evidence sender returned an invalid reply.")
        if result.status != expected_status or result.status == SUBMISSION_REJECTED:
            # Keep the real native outcome and remaining delivery sequence.
            # A rejected/mismatched observation cannot later grant source access.
            self._failed = True
        if _submission_bytes(submission) != original_bytes:
            self._failed = True
            raise RawSourceError("EVIDENCE_DELIVERY_MISMATCH", "original delivery changed during ingestion")
        if self._ingestion_log is not None:
            self._ingestion_log.acknowledge_submission(self._offset, result,
                original if known is None and result.status == SUBMISSION_ACCEPTED else None)
        if known is None and result.status == SUBMISSION_ACCEPTED:
            self._accepted_records[record.evidence_id] = identity, original
        self._offset += 1
        self._waiting_for_ingestion_confirmation = False
        return result

    def require_complete(self) -> None:
        if self._waiting_for_ingestion_confirmation or self._failed or self._offset != len(self._expected):
            raise RawSourceError("EVIDENCE_DELIVERY_INCOMPLETE", "Read case sources after ingestion has confirmed all evidence.")

    def _restore_acknowledged(self, outcomes: tuple[tuple[SubmissionResult, bytes | None], ...]) -> None:
        """Private checkpoint path; never submit or infer an absent acknowledgment."""
        if self._offset or self._waiting_for_ingestion_confirmation or self._accepted_records or len(outcomes) != len(self._expected):
            raise RawSourceError("EVIDENCE_DELIVERY_INCOMPLETE", "original complete ingestion is required")
        for selected, (result, saved) in zip(self._expected, outcomes, strict=True):
            record, identity = validated_evidence_identity(record_from_submission(selected))
            original = AcceptedEvidence(record, EvidenceDelivery.from_submission(selected))
            known = self._accepted_records.get(record.evidence_id)
            expected = SUBMISSION_ACCEPTED if known is None else (SUBMISSION_DUPLICATE if known[0] == identity else SUBMISSION_REJECTED)
            expected_bytes = accepted_evidence_bytes(original) if known is None and result.status == SUBMISSION_ACCEPTED else None
            if result.status != expected or result.status == SUBMISSION_REJECTED or saved != expected_bytes:
                raise RawSourceError("EVIDENCE_DELIVERY_INCOMPLETE", "saved acknowledgment does not prove original complete ingestion")
            if known is None:
                self._accepted_records[record.evidence_id] = identity, original
            self._offset += 1
        self.require_complete()

    @property
    def expected_evidence(self) -> tuple[AcceptedEvidence, ...]:
        self.require_complete()
        return tuple(value[1] for value in self._accepted_records.values())
