"""Canonical evidence ingestion with process-local idempotency (DATA-02A, #34).

The service accepts registered EvidenceRecords directly; ``submit`` is only the
lossless Scenario adapter. The in-memory store is deliberately a port and does not
claim durability across process restarts. A database-backed implementation must
enforce the same run-scoped evidence-ID uniqueness transactionally.
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol, Self, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt, ValidationError

from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.evidence.loader import (
    EvidenceValidationError,
    dump_evidence,
    parse_evidence,
)
from incident_platform.evidence.model import AnyEvidenceRecord, EvidenceRecordV2
from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult

RegistrationStatus = Literal["accepted", "duplicate", "conflict"]


class EvidenceStoreProtocolError(RuntimeError):
    """A canonical-store implementation returned an unsupported result."""


class EvidenceDelivery(BaseModel):
    """Delivery metadata kept outside the canonical EvidenceRecord."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    run_id: StableId
    scenario_id: StableId
    scenario_version: StableId
    event_id: StableId
    sequence: Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]

    @classmethod
    def from_submission(cls, submission: EvidenceSubmission) -> Self:
        return cls(
            run_id=submission.run_id,
            scenario_id=submission.scenario_id,
            scenario_version=submission.scenario_version,
            event_id=submission.event_id,
            sequence=submission.sequence,
        )


@dataclass(frozen=True)
class AcceptedEvidence:
    """Validated canonical evidence and the delivery that registered first."""

    record: AnyEvidenceRecord
    delivery: EvidenceDelivery


@dataclass(frozen=True)
class EvidenceRegistration:
    """Result of atomically registering one evidence-ID candidate."""

    status: RegistrationStatus
    canonical: AcceptedEvidence


class EvidenceCanonicalStore(Protocol):
    """Persistence boundary that atomically applies the #34 identity rule."""

    async def register(
        self, accepted: AcceptedEvidence, identity: str
    ) -> EvidenceRegistration: ...


class InMemoryEvidenceCanonicalStore:
    """Process-local reference store; suitable for tests and smoke execution only."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], tuple[str, AcceptedEvidence]] = {}
        self._lock = asyncio.Lock()

    @property
    def accepted(self) -> tuple[AcceptedEvidence, ...]:
        """Canonical records in first-registration order for deterministic callers."""
        return tuple(entry[1] for entry in self._entries.values())

    async def register(
        self, accepted: AcceptedEvidence, identity: str
    ) -> EvidenceRegistration:
        async with self._lock:
            key = (accepted.delivery.run_id, accepted.record.evidence_id)
            known = self._entries.get(key)
            if known is None:
                self._entries[key] = (identity, accepted)
                return EvidenceRegistration("accepted", accepted)
            known_identity, canonical = known
            status: RegistrationStatus = (
                "duplicate" if known_identity == identity else "conflict"
            )
            return EvidenceRegistration(status, canonical)


class EvidenceIngestionService:
    """Validate then atomically register evidence or return a structured result."""

    def __init__(self, store: EvidenceCanonicalStore) -> None:
        self._store = store

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        """Losslessly project a Scenario delivery before canonical ingestion."""
        try:
            delivery = EvidenceDelivery.from_submission(submission)
        except ValidationError as exc:
            return delivery_validation_rejection(exc)
        try:
            record = await asyncio.to_thread(record_from_submission, submission)
        except EvidenceValidationError as exc:
            return SubmissionResult("rejected", exc.to_dict())
        return await self.ingest(record, delivery)

    async def ingest(
        self, record: AnyEvidenceRecord, delivery: EvidenceDelivery
    ) -> SubmissionResult:
        """Validate, then register either supported version without an implicit schema upgrade."""
        try:
            validated_delivery = EvidenceDelivery.model_validate(delivery)
        except ValidationError as exc:
            return delivery_validation_rejection(exc)
        try:
            validated, identity = await asyncio.to_thread(validated_evidence_identity, record)
        except EvidenceValidationError as exc:
            return SubmissionResult("rejected", exc.to_dict())

        registration = await self._store.register(
            AcceptedEvidence(validated, validated_delivery), identity
        )
        if registration.status == "accepted":
            return SubmissionResult("accepted", {})
        detail: dict[str, object] = {
            "canonical_run_id": registration.canonical.delivery.run_id,
            "canonical_event_id": registration.canonical.delivery.event_id
        }
        if registration.status == "duplicate":
            return SubmissionResult("duplicate", detail)
        if registration.status == "conflict":
            detail["code"] = "EVIDENCE_ID_CONFLICT"
            return SubmissionResult("rejected", detail)
        raise EvidenceStoreProtocolError("canonical store returned an unsupported status")


def delivery_validation_rejection(exc: ValidationError) -> SubmissionResult:
    """Map malformed delivery metadata without exposing Pydantic internals."""
    return SubmissionResult(
        "rejected",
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
    return validated, _identity_projection(document)


def _identity_projection(document: dict[str, JsonValue]) -> str:
    """Compare canonical content except reception and delivery metadata.

    This is a comparison projection, not a stored hash or PLAN-04 JCS
    canonicalizer. ``entity_refs`` are a declared set; provenance and every other
    array remain ordered.
    """
    document.pop("received_at")
    entity_refs = document.get("entity_refs")
    if isinstance(entity_refs, list):
        references = [reference for reference in entity_refs if isinstance(reference, str)]
        if len(references) == len(entity_refs):
            document["entity_refs"] = cast(JsonValue, sorted(references))
    return json.dumps(
        _canonical_numbers(document),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _canonical_numbers(value: object) -> object:
    """Match PLAN-04 number equality without conflating booleans and numbers."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _canonical_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_numbers(item) for item in value]
    return value


def record_from_submission(submission: EvidenceSubmission) -> EvidenceRecordV2:
    """Project the complete Scenario input to the registered V2 evidence contract."""
    evidence = submission.evidence_input
    serialized = evidence.model_dump(mode="json", exclude_unset=True)
    document: dict[str, object] = {
        "schema_id": "evidence_record",
        "schema_version": "2.0.0",
        "evidence_id": evidence.evidence_id,
        "source_id": evidence.source_id,
        "modality": evidence.modality,
        "payload": serialized["payload"],
        "entity_refs": list(evidence.entity_refs),
        "observed_at": submission.observed_at,
        "received_at": submission.received_at,
        "raw_ref": evidence.raw_ref,
        "provenance": serialized["provenance"],
        # Scenario has no canonical-parent input.  Empty lineage is an explicit
        # declaration, not a claim about semantic support or parent existence.
        "derived_from_evidence_ids": [],
    }
    if "quality" in serialized:
        document["quality"] = serialized["quality"]

    record = parse_evidence(document)
    if not isinstance(record, EvidenceRecordV2):
        raise TypeError("Scenario delivery must produce evidence_record@2.0.0")
    return record
