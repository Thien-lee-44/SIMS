"""Strict typed facts from the complete revalidated saved Evidence scope."""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.procedure_check_codes import (
    FACT_TYPE_MISMATCH,
    INVALID_SOURCE_SPEC,
    KNOWN_VALUE,
    SOURCE_CONFLICT,
    SOURCE_EXPLICIT_UNKNOWN,
    SOURCE_MISSING,
)
from incident_platform.contracts.text import NonBlankText
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.sop.definition_model import (
    BooleanValueType,
    EvidenceFieldSourceSpec,
    SopRequirement,
)
from incident_platform.sop.evaluation_sources import (
    SOURCE_FACT_UNKNOWN,
    ConflictedFactBinding,
    EvidenceFieldRef,
    FactBinding,
    KnownFactBinding,
    MissingFactBinding,
    UnknownFactBinding,
)
from incident_platform.sop.source_interfaces import reject
from incident_platform.state.model import CONFLICT_OPEN, IncidentState

_ABSENT = object()
_TEXT = TypeAdapter(NonBlankText)


@dataclass(frozen=True)
class _Known:
    ref: EvidenceFieldRef
    value: bool | str


@dataclass(frozen=True)
class _Unknown:
    ref: EvidenceFieldRef


def resolve_evidence_fact(
    requirement: SopRequirement,
    state: IncidentState,
    by_source: Mapping[str, tuple[AnyEvidenceRecord, ...]],
) -> FactBinding:
    observations: dict[EvidenceFieldRef, _Known | _Unknown] = {}
    for spec in requirement.source_specs:
        if not isinstance(spec, EvidenceFieldSourceSpec):
            reject(
                INVALID_SOURCE_SPEC,
                (),
                "evidence requirement needs evidence source specifications",
            )
            continue
        for record in by_source.get(spec.source_id, ()):
            ref = EvidenceFieldRef(
                kind="evidence_field",
                run_id=state.run_id,
                evidence_id=record.evidence_id,
                payload_path=spec.payload_path,
                value_encoding=spec.value_encoding,
            )
            value = _select(record.payload, spec.payload_path, record.evidence_id)
            if value is not _ABSENT:
                observations[ref] = _decode(value, ref, requirement)
    refs = tuple(observations)
    known = [o for o in observations.values() if isinstance(o, _Known)]
    if len({o.value for o in known}) > 1:
        links = []
        witnesses: dict[tuple[str, str], set[bool | str]] = {
            (o.ref.run_id, o.ref.evidence_id): set() for o in known
        }
        for observation in known:
            witnesses[(observation.ref.run_id, observation.ref.evidence_id)].add(observation.value)
        for conflict in state.conflicts:
            if conflict.status != CONFLICT_OPEN:
                continue
            members = [
                witnesses[(r.run_id, r.evidence_id)]
                for r in conflict.evidence_refs
                if (r.run_id, r.evidence_id) in witnesses
            ]
            if len(members) >= 2 and len(set().union(*members)) >= 2:
                links.append(conflict.conflict_id)
        return ConflictedFactBinding(
            status="conflicted",
            reason_code=SOURCE_CONFLICT,
            source_refs=refs,
            conflict_refs=tuple(links),
            reason="Matching typed source values contradict each other.",
        )
    if any(isinstance(o, _Unknown) for o in observations.values()):
        return UnknownFactBinding(
            status=SOURCE_FACT_UNKNOWN,
            reason_code=SOURCE_EXPLICIT_UNKNOWN,
            source_refs=refs,
            conflict_refs=(),
            reason="A matching source explicitly reports an unknown fact.",
        )
    if known:
        return KnownFactBinding(
            status="known",
            reason_code=KNOWN_VALUE,
            source_refs=refs,
            conflict_refs=(),
            value=known[0].value,
            reason="All obtained matching typed source values agree.",
        )
    return MissingFactBinding(
        status="missing",
        reason_code=SOURCE_MISSING,
        source_refs=(),
        conflict_refs=(),
        reason="No declared source/path supplies a fact in the complete saved evidence scope.",
    )


def _select(payload: Mapping[str, object], path: tuple[str | int, ...], evidence_id: str) -> object:
    value: object = payload
    for index, part in enumerate(path):
        if isinstance(part, str):
            if not isinstance(value, Mapping):
                reject(
                    FACT_TYPE_MISMATCH,
                    ("evidence", evidence_id, "payload", *path[:index]),
                    "path traverses a non-object value",
                )
            if part not in value:
                return _ABSENT
            value = value[part]
        else:
            if not isinstance(value, tuple):
                reject(
                    FACT_TYPE_MISMATCH,
                    ("evidence", evidence_id, "payload", *path[:index]),
                    "path traverses a non-array value",
                )
            if part >= len(value):
                return _ABSENT
            value = value[part]
    return value


def _decode(value: object, ref: EvidenceFieldRef, requirement: SopRequirement) -> _Known | _Unknown:
    loc = ("evidence", ref.evidence_id, "payload", *ref.payload_path)
    if ref.value_encoding == "tagged_fact":
        if not isinstance(value, Mapping):
            reject(FACT_TYPE_MISMATCH, loc, "tagged fact must be an exact tagged object")
        if value.get("status") == SOURCE_FACT_UNKNOWN and set(value) == {"status", "reason"}:
            try:
                _TEXT.validate_python(value["reason"])
            except ValidationError:
                reject(FACT_TYPE_MISMATCH, loc, "unknown fact requires a nonblank reason")
            return _Unknown(ref)
        if value.get("status") != "known" or set(value) != {"status", "value"}:
            reject(FACT_TYPE_MISMATCH, loc, "tagged fact has invalid fields or status")
        value = value["value"]
    if isinstance(requirement.value_type, BooleanValueType):
        if type(value) is not bool:
            reject(
                FACT_TYPE_MISMATCH, loc, "selected fact does not have its declared boolean type"
            )
        return _Known(ref, value)
    if type(value) is not str or value not in requirement.value_type.allowed_values:
        reject(FACT_TYPE_MISMATCH, loc, "selected fact is not a declared enum value")
    return _Known(ref, value)
