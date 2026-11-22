"""Immutable ingestion-owned evidence selection, not State or a permission capability."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated, Literal, Protocol, Self

import rfc8785
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    StrictStr,
    StringConstraints,
    model_validator,
)

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord

MAX_RAW_EVIDENCE_RECORDS = 10000

Digest = Annotated[StrictStr, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class RawSourceError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class RawRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="wrap")
    @classmethod
    def _snapshot(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        return handler(source_snapshot(value))


class RawSelectionKey(RawRecord):
    run_id: StableId
    incident_id: StableId
    selection_id: StableId
    selection_policy_id: StableId
    selection_policy_version: StableId


class RawEvidenceEntry(RawRecord):
    schema_id: Literal["evidence_record"]
    schema_version: Literal["1.0.0", "2.0.0"]
    evidence_id: StableId
    retained_record_sha256: Digest


class RawEvidenceScope(RawRecord):
    schema_id: Literal["raw_evidence_scope"]
    schema_version: Literal["1.0.0"]
    selection: RawSelectionKey
    # Order is ingestion-owned selection order, never a sortable semantic set.
    evidence: Annotated[tuple[RawEvidenceEntry, ...], Field(max_length=MAX_RAW_EVIDENCE_RECORDS)]
    record_hash_algorithm: Literal["sha-256"]
    record_hash_input: Literal["exact_ingestion_owned_normalized_record_bytes"]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({entry.evidence_id for entry in self.evidence}) != len(self.evidence):
            raise ValueError("raw selection contains duplicate evidence identities")
        return self


@dataclass(frozen=True)
class OwnedEvidenceSelection:
    """Return value of the independently installed owner; construction is not trust."""

    selection: RawSelectionKey
    records: tuple[bytes, ...]


class RawEvidenceOwner(Protocol):
    def resolve_selection(self, key: RawSelectionKey) -> OwnedEvidenceSelection | None:
        """Authorize and return the complete ordered canonical ingestion selection.

        The owner independently verifies run/incident association, selection policy
        and completeness. Bytes are actual retained normalized Evidence records,
        NOT original sensor/HTTP payloads or caller-reconstructed serialization.
        None means unavailable/denied. Dependency exceptions must propagate.
        """
        ...


def load_raw_record[T: RawRecord](raw: str | bytes, model: type[T], family: str) -> T:
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise RawSourceError("RAW_NOT_OBJECT", "raw source artifact must be an object")
    check_envelope(document, family, frozenset({"1.0.0"}))
    return model.model_validate(document)


def canonical_raw_document(record: BaseModel) -> bytes:
    """Typed complete comparison: JCS preserves bool/number distinction and array order.

    Existing model validation retains declared set normalization; JCS deliberately
    equates JSON numbers 1 and 1.0 without equating either with true.
    """
    checked = type(record).model_validate(source_snapshot(record))
    return rfc8785.dumps(checked.model_dump(mode="json"))


def raw_documents_equal(left: BaseModel, right: BaseModel) -> bool:
    return type(left) is type(right) and canonical_raw_document(left) == canonical_raw_document(
        right
    )


def raw_record_digest(record: RawRecord) -> str:
    return sha256(canonical_raw_document(record)).hexdigest()


def _resolve(
    key: RawSelectionKey,
    owner: RawEvidenceOwner,
) -> tuple[RawEvidenceScope, tuple[AnyEvidenceRecord, ...]]:
    selected = RawSelectionKey.model_validate(key)
    owned = owner.resolve_selection(RawSelectionKey.model_validate(selected))
    if owned is None:
        raise RawSourceError(
            "RAW_SELECTION_UNAVAILABLE", "independent evidence selection unavailable"
        )
    returned_key = RawSelectionKey.model_validate(owned.selection)
    records = tuple(owned.records)
    if not raw_documents_equal(returned_key, selected) or any(
        type(raw) is not bytes for raw in records
    ):
        raise RawSourceError(
            "RAW_SELECTION_MISMATCH", "owner returned another scope or non-retained bytes"
        )
    if len(records) > MAX_RAW_EVIDENCE_RECORDS:
        raise RawSourceError(
            "RAW_SELECTION_LIMIT", "raw source selection exceeds its admission bound"
        )
    parsed = tuple(load_evidence_json(raw) for raw in records)
    scope = RawEvidenceScope(
        schema_id="raw_evidence_scope",
        schema_version="1.0.0",
        selection=selected,
        evidence=tuple(
            RawEvidenceEntry(
                schema_id="evidence_record",
                schema_version=record.schema_version,
                evidence_id=record.evidence_id,
                retained_record_sha256=sha256(raw).hexdigest(),
            )
            for raw, record in zip(records, parsed, strict=True)
        ),
        record_hash_algorithm="sha-256",
        record_hash_input="exact_ingestion_owned_normalized_record_bytes",
    )
    return scope, parsed


def bind_raw_evidence(key: RawSelectionKey, owner: RawEvidenceOwner) -> RawEvidenceScope:
    return _resolve(key, owner)[0]


def verify_raw_evidence(
    scope: RawEvidenceScope,
    owner: RawEvidenceOwner,
) -> tuple[AnyEvidenceRecord, ...]:
    expected = RawEvidenceScope.model_validate(scope)
    actual, records = _resolve(expected.selection, owner)
    if not raw_documents_equal(actual, expected):
        raise RawSourceError("RAW_SELECTION_MISMATCH", "complete ordered retained evidence changed")
    return records
