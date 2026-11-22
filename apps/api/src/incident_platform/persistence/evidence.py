"""Database implementation of the existing run-scoped canonical Evidence port."""

import json
from typing import cast

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.evidence.loader import dump_evidence, load_evidence_json
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceRegistration,
    RegistrationStatus,
    validated_evidence_identity,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import (
    checked_bytes,
    document_bytes,
    source_document,
    storage_digest,
)
from incident_platform.persistence.schema import canonical_evidence


def evidence_from_row(row: RowMapping) -> AcceptedEvidence:
    record = load_evidence_json(
        checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    )
    delivery = EvidenceDelivery.model_validate_json(
        checked_bytes(cast(bytes, row["delivery"]), cast(str, row["delivery_sha256"]))
    )
    if (delivery.run_id, record.evidence_id) != (row["run_id"], row["evidence_id"]):
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH", "canonical Evidence index differs from its record"
        )
    _, identity = validated_evidence_identity(record)
    if identity != row["identity"]:
        raise PersistenceError(
            "STORAGE_INTEGRITY_MISMATCH", "canonical Evidence comparison differs from its record"
        )
    return AcceptedEvidence(record, delivery)


async def register_evidence(
    connection: AsyncConnection, accepted: AcceptedEvidence, identity: str
) -> EvidenceRegistration:
    source_document(accepted.record)
    record, actual_identity = validated_evidence_identity(accepted.record)
    delivery = EvidenceDelivery.model_validate(source_document(accepted.delivery))
    if identity != actual_identity:
        raise PersistenceError(
            "EVIDENCE_IDENTITY_MISMATCH",
            "registration identity differs from the validated Evidence",
        )
    raw = json.dumps(
        dump_evidence(record), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    result = await connection.execute(
        insert(canonical_evidence)
        .values(
            run_id=delivery.run_id,
            evidence_id=record.evidence_id,
            identity=identity,
            delivery=document_bytes(delivery),
            delivery_sha256=storage_digest(document_bytes(delivery)),
            document=raw,
            storage_sha256=storage_digest(raw),
        )
        .on_conflict_do_nothing()
        .returning(canonical_evidence.c.evidence_id)
    )
    inserted = result.scalar_one_or_none() is not None
    row = (
        (
            await connection.execute(
                select(canonical_evidence).where(
                    canonical_evidence.c.run_id == delivery.run_id,
                    canonical_evidence.c.evidence_id == record.evidence_id,
                )
            )
        )
        .mappings()
        .one()
    )
    canonical = evidence_from_row(row)
    status: RegistrationStatus = (
        "accepted" if inserted else "duplicate" if row["identity"] == identity else "conflict"
    )
    return EvidenceRegistration(status, canonical)
