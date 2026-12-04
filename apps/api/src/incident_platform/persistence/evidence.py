"""Save and read evidence by run and report ID."""

import json
from typing import cast

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.raw_evidence import EVIDENCE_IDENTITY_MISMATCH
from incident_platform.evidence.loader import dump_evidence, load_evidence_json
from incident_platform.ingestion.service import (
    REGISTRATION_ACCEPTED,
    REGISTRATION_CONFLICT,
    REGISTRATION_DUPLICATE,
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceRegistration,
    RegistrationStatus,
    validated_evidence_identity,
)
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.persistence.records import checked_bytes, document_bytes, source_document
from incident_platform.persistence.schema import stored_evidence


def evidence_from_row(row: RowMapping) -> AcceptedEvidence:
    record = load_evidence_json(
        checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    )
    delivery = EvidenceDelivery.model_validate_json(
        checked_bytes(cast(bytes, row["delivery"]), cast(str, row["delivery_sha256"]))
    )
    if (delivery.run_id, record.evidence_id) != (row["run_id"], row["evidence_id"]):
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "The saved evidence does not match its run or report ID."
        )
    _, identity = validated_evidence_identity(record)
    if identity != row["identity"]:
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "The saved evidence does not match the stored comparison value."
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
            EVIDENCE_IDENTITY_MISMATCH,
            "The supplied comparison value differs from the checked evidence.",
        )
    raw = json.dumps(
        dump_evidence(record), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    result = await connection.execute(
        insert(stored_evidence)
        .values(
            run_id=delivery.run_id,
            evidence_id=record.evidence_id,
            identity=identity,
            delivery=document_bytes(delivery),
            delivery_sha256=hash_bytes(document_bytes(delivery)),
            document=raw,
            storage_sha256=hash_bytes(raw),
        )
        .on_conflict_do_nothing()
        .returning(stored_evidence.c.evidence_id)
    )
    inserted = result.scalar_one_or_none() is not None
    row = (
        (
            await connection.execute(
                select(stored_evidence).where(
                    stored_evidence.c.run_id == delivery.run_id,
                    stored_evidence.c.evidence_id == record.evidence_id,
                )
            )
        )
        .mappings()
        .one()
    )
    saved = evidence_from_row(row)
    status: RegistrationStatus = (
        REGISTRATION_ACCEPTED if inserted else REGISTRATION_DUPLICATE if row["identity"] == identity else REGISTRATION_CONFLICT
    )
    return EvidenceRegistration(status, saved)
