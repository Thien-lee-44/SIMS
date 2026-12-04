"""Check incoming evidence and save each evidence ID once per run.

The in-memory store is for one process. A database store checks and saves
the same ID in one transaction so the rule also holds after a restart."""

import asyncio
import json
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Protocol, Self, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt, ValidationError

from incident_platform.contracts.errors import EVIDENCE_ID_CONFLICT, violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.evidence.loader import (
    EvidenceValidationError,
    dump_evidence,
    parse_evidence,
)
from incident_platform.evidence.model import AnyEvidenceRecord, EvidenceKind, EvidenceWithSource
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    SubmissionResult,
)

REGISTRATION_ACCEPTED: Final = "accepted"
REGISTRATION_DUPLICATE: Final = "duplicate"
REGISTRATION_CONFLICT: Final = "conflict"


RegistrationStatus = Literal["accepted", "duplicate", "conflict"]
SAVED_RUN_ID = "saved_run_id"
SAVED_EVENT_ID = "saved_event_id"


class EvidenceStoreProtocolError(RuntimeError):
    """The evidence store returned an unknown result."""


class EvidenceDelivery(BaseModel):
    """Information about when and where the run received the evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    run_id: StableId
    scenario_id: StableId
    scenario_input_id: StableId
    event_id: StableId
    sequence: Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]

    @classmethod
    def from_submission(cls, submission: EvidenceSubmission) -> Self:
        return cls(
            run_id=submission.run_id,
            scenario_id=submission.scenario_id,
            scenario_input_id=submission.scenario_input_id,
            event_id=submission.event_id,
            sequence=submission.sequence,
        )


@dataclass(frozen=True)
class AcceptedEvidence:
    """Checked evidence and the delivery that registered first."""

    record: AnyEvidenceRecord
    delivery: EvidenceDelivery


@dataclass(frozen=True)
class EvidenceRegistration:
    """Result of atomically registering one evidence-ID candidate."""

    status: RegistrationStatus
    saved: AcceptedEvidence


class EvidenceStore(Protocol):
    """Save evidence and check its identity in the same transaction."""

    async def register(
        self, accepted: AcceptedEvidence, identity: str
    ) -> EvidenceRegistration: ...


class InMemoryEvidenceStore:
    """Store evidence in memory for tests and setup checks."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], tuple[str, AcceptedEvidence]] = {}
        self._lock = asyncio.Lock()

    @property
    def accepted(self) -> tuple[AcceptedEvidence, ...]:
        """Return saved records in the order they were first registered."""
        return tuple(entry[1] for entry in self._entries.values())

    async def register(
        self, accepted: AcceptedEvidence, identity: str
    ) -> EvidenceRegistration:
        async with self._lock:
            key = (accepted.delivery.run_id, accepted.record.evidence_id)
            known = self._entries.get(key)
            if known is None:
                self._entries[key] = (identity, accepted)
                return EvidenceRegistration(REGISTRATION_ACCEPTED, accepted)
            known_identity, saved = known
            status: RegistrationStatus = (
                "duplicate" if known_identity == identity else "conflict"
            )
            return EvidenceRegistration(status, saved)


class EvidenceIngestionService:
    """Validate then atomically register evidence or return a structured result."""

    def __init__(self, store: EvidenceStore) -> None:
        self._store = store

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        """Build the evidence record from what the scenario delivered."""
        try:
            delivery = EvidenceDelivery.from_submission(submission)
        except ValidationError as exc:
            return delivery_validation_rejection(exc)
        try:
            record = await asyncio.to_thread(record_from_submission, submission)
        except EvidenceValidationError as exc:
            return SubmissionResult(SUBMISSION_REJECTED, exc.to_dict())
        return await self.ingest(record, delivery)

    async def ingest(
        self, record: AnyEvidenceRecord, delivery: EvidenceDelivery
    ) -> SubmissionResult:
        """Check and register the supplied kind of evidence."""
        try:
            validated_delivery = EvidenceDelivery.model_validate(delivery)
        except ValidationError as exc:
            return delivery_validation_rejection(exc)
        try:
            validated, identity = await asyncio.to_thread(validated_evidence_identity, record)
        except EvidenceValidationError as exc:
            return SubmissionResult(SUBMISSION_REJECTED, exc.to_dict())

        registration = await self._store.register(
            AcceptedEvidence(validated, validated_delivery), identity
        )
        if registration.status == REGISTRATION_ACCEPTED:
            return SubmissionResult(SUBMISSION_ACCEPTED, {})
        detail: dict[str, object] = {
            SAVED_RUN_ID: registration.saved.delivery.run_id,
            SAVED_EVENT_ID: registration.saved.delivery.event_id
        }
        if registration.status == REGISTRATION_DUPLICATE:
            return SubmissionResult(SUBMISSION_DUPLICATE, detail)
        if registration.status == REGISTRATION_CONFLICT:
            detail["code"] = EVIDENCE_ID_CONFLICT
            return SubmissionResult(SUBMISSION_REJECTED, detail)
        raise EvidenceStoreProtocolError("The evidence store returned an unknown status.")


def delivery_validation_rejection(exc: ValidationError) -> SubmissionResult:
    """Map malformed delivery metadata without exposing Pydantic internals."""
    return SubmissionResult(
        SUBMISSION_REJECTED,
        {
            "code": "INVALID_EVIDENCE_DELIVERY",
            "violations": [violation.to_dict() for violation in violations_from_pydantic(exc)],
        },
    )


def validated_evidence_identity(
    record: AnyEvidenceRecord,
) -> tuple[AnyEvidenceRecord, str]:
    """Validate and build the comparison identity outside the event loop."""
    document = dump_evidence(record)
    validated = parse_evidence(document)
    return validated, _evidence_identity_fields(document)


def _evidence_identity_fields(document: dict[str, JsonValue]) -> str:
    """Compare the record fields that identify the report.

    Only entity references can be reordered without changing identity.
    """
    document.pop("received_at")
    entity_refs = document.get("entity_refs")
    if isinstance(entity_refs, list):
        references = [reference for reference in entity_refs if isinstance(reference, str)]
        if len(references) == len(entity_refs):
            document["entity_refs"] = cast(JsonValue, sorted(references))
    return json.dumps(
        _comparable_numbers(document),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _comparable_numbers(value: object) -> object:
    """Compare whole numbers equally in integer and decimal form."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _comparable_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_comparable_numbers(item) for item in value]
    return value


def record_from_submission(submission: EvidenceSubmission) -> EvidenceWithSource:
    """Keep the source and any quality details from the scenario report."""
    evidence = submission.evidence_input
    serialized = evidence.model_dump(mode="json", exclude_unset=True)
    document: dict[str, object] = {
        "schema_id": EvidenceKind.WITH_SOURCE,
        "evidence_id": evidence.evidence_id,
        "source_id": evidence.source_id,
        "modality": evidence.modality,
        "payload": serialized["payload"],
        "entity_refs": list(evidence.entity_refs),
        "observed_at": submission.observed_at,
        "received_at": submission.received_at,
        "raw_ref": evidence.raw_ref,
        "processing_steps": serialized["processing_steps"],
        # Scenario inputs do not name parent records.
        "parent_evidence_ids": [],
    }
    if "quality" in serialized:
        document["quality"] = serialized["quality"]

    record = parse_evidence(document)
    if not isinstance(record, EvidenceWithSource):
        raise TypeError("Scenario delivery must produce evidence with its source details")
    return record
