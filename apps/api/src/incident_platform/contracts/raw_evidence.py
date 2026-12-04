"""Check that the evidence selection matches the original intake records."""

from dataclasses import dataclass
from typing import Annotated, Final, Literal, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    StrictStr,
    StringConstraints,
    model_validator,
)

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.map_check_codes import RAW_SELECTION_MISMATCH
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord, EvidenceKind

CASE_SOURCE_PROFILE_CHANGED: Final = "CASE_SOURCE_PROFILE_CHANGED"
EVIDENCE_DELIVERY_UNCONFIRMED: Final = "EVIDENCE_DELIVERY_UNCONFIRMED"
EVIDENCE_IDENTITY_MISMATCH: Final = "EVIDENCE_IDENTITY_MISMATCH"
PROFILE_SOURCE_MISMATCH: Final = "PROFILE_SOURCE_MISMATCH"
SOURCE_BASIS_MISMATCH: Final = "SOURCE_BASIS_MISMATCH"
SOURCE_CASE_MISMATCH: Final = "SOURCE_CASE_MISMATCH"
SOURCE_EVIDENCE_MISMATCH: Final = "SOURCE_EVIDENCE_MISMATCH"
SOURCE_INPUT_KIND_MISMATCH: Final = "SOURCE_INPUT_KIND_MISMATCH"
SOURCE_READ_NOT_SAVED: Final = "SOURCE_READ_NOT_SAVED"
SOURCE_RECOVERY_MISMATCH: Final = "SOURCE_RECOVERY_MISMATCH"
SOURCE_STATE_CHANGED: Final = "SOURCE_STATE_CHANGED"
SOURCE_STATE_MISMATCH: Final = "SOURCE_STATE_MISMATCH"


DIGITAL_TWIN_READS_DISABLED: Final = "DIGITAL_TWIN_READS_DISABLED"


RAW_EVIDENCE_PROMPT_FIELD: Final = "raw_evidence"


MAX_RAW_EVIDENCE_RECORDS = 10000
ALL_SAVED_EVIDENCE = "all_saved_evidence"

Digest = Annotated[StrictStr, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class RawSourceError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class RawRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="wrap")
    @classmethod
    def _copy_source_values(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        return handler(copy_source_values(value))


class RawSelectionKey(RawRecord):
    run_id: StableId
    incident_id: StableId
    selection_id: StableId
    selection_policy_id: StableId


class RawEvidenceEntry(RawRecord):
    schema_id: EvidenceKind
    evidence_id: StableId
    record_sha256: Digest


class RawEvidenceScope(RawRecord):
    schema_id: Literal["raw_evidence_scope"]
    selection: RawSelectionKey
    # Keep the order selected at intake.
    evidence: Annotated[tuple[RawEvidenceEntry, ...], Field(max_length=MAX_RAW_EVIDENCE_RECORDS)]
    record_hash_algorithm: Literal["sha-256"]
    record_hash_input: Literal["saved_intake_record_bytes"]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({entry.evidence_id for entry in self.evidence}) != len(self.evidence):
            raise ValueError("raw selection contains duplicate evidence identities")
        return self


@dataclass(frozen=True)
class SelectedEvidence:
    """Bytes and scope returned by the configured evidence reader."""

    selection: RawSelectionKey
    records: tuple[bytes, ...]


class RawEvidenceReader(Protocol):
    def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence | None:
        """Check access and return all selected evidence in intake order.

        The reader checks the run, incident and selection rules
        and completeness. Bytes are the saved evidence records after normalization,
        with field values checked at intake. Return None if access is denied or
        the selection is missing. Let read errors reach the caller.
        """
        ...


def load_raw_record[T: RawRecord](raw: str | bytes, model: type[T]) -> T:
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise RawSourceError("RAW_NOT_OBJECT", "raw source artifact must be an object")
    return model.model_validate(document)


def raw_record_json_bytes(record: BaseModel) -> bytes:
    """Typed complete comparison: JCS keeps bool/number distinction and array order.

    Existing model validation keeps declared set normalization; JCS deliberately
    equates JSON numbers 1 and 1.0 without equating either with true.
    """
    checked = type(record).model_validate(copy_source_values(record))
    return write_stable_json(checked.model_dump(mode="json"))


def raw_documents_equal(left: BaseModel, right: BaseModel) -> bool:
    return type(left) is type(right) and raw_record_json_bytes(left) == raw_record_json_bytes(
        right
    )


def raw_record_digest(record: RawRecord) -> str:
    return hash_bytes(raw_record_json_bytes(record))


def _resolve(
    key: RawSelectionKey,
    source: RawEvidenceReader,
) -> tuple[RawEvidenceScope, tuple[AnyEvidenceRecord, ...]]:
    selected = RawSelectionKey.model_validate(key)
    selected_records = source.resolve_selection(RawSelectionKey.model_validate(selected))
    if selected_records is None:
        raise RawSourceError(
            "RAW_SELECTION_UNAVAILABLE", "The evidence selection is missing or access is denied."
        )
    returned_key = RawSelectionKey.model_validate(selected_records.selection)
    records = tuple(selected_records.records)
    if not raw_documents_equal(returned_key, selected) or any(
        type(raw) is not bytes for raw in records
    ):
        raise RawSourceError(
            RAW_SELECTION_MISMATCH, "the reader returned a different scope or invalid record bytes"
        )
    if len(records) > MAX_RAW_EVIDENCE_RECORDS:
        raise RawSourceError(
            "RAW_SELECTION_LIMIT", "too many evidence records selected"
        )
    parsed = tuple(load_evidence_json(raw) for raw in records)
    scope = RawEvidenceScope(
        schema_id="raw_evidence_scope",
        selection=selected,
        evidence=tuple(
            RawEvidenceEntry(
                schema_id=record.schema_id,
                evidence_id=record.evidence_id,
                record_sha256=hash_bytes(raw),
            )
            for raw, record in zip(records, parsed, strict=True)
        ),
        record_hash_algorithm="sha-256",
        record_hash_input="saved_intake_record_bytes",
    )
    return scope, parsed


def bind_raw_evidence(key: RawSelectionKey, source: RawEvidenceReader) -> RawEvidenceScope:
    return _resolve(key, source)[0]


def verify_raw_evidence(
    scope: RawEvidenceScope,
    source: RawEvidenceReader,
) -> tuple[AnyEvidenceRecord, ...]:
    expected = RawEvidenceScope.model_validate(scope)
    actual, records = _resolve(expected.selection, source)
    if not raw_documents_equal(actual, expected):
        raise RawSourceError(RAW_SELECTION_MISMATCH, "the saved evidence or its order changed")
    return records
