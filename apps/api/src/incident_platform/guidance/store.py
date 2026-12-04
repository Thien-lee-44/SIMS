from dataclasses import dataclass
from typing import Literal

from sqlalchemy import text
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncEngine

from incident_platform.common.content_hash import hash_bytes
from incident_platform.persistence.transaction import read_transaction, write_transaction

type NoteFormat = Literal["check_with_staff", "add_to_review"]


@dataclass(frozen=True)
class GuideScope:
    site_id: str
    scope_id: str
    policy_id: str


@dataclass(frozen=True)
class GuideRequest:
    receipt_id: str
    run_id: str
    incident_id: str
    trace_id: str
    service_id: str
    sop_id: str
    step_set: str
    state_version: int


@dataclass(frozen=True)
class Passage:
    passage_id: str
    document_id: str
    section_id: str
    document_revision: str
    approved_by: str
    body_hash: str
    body: str


@dataclass(frozen=True)
class GuidanceNote:
    passage: Passage
    note_format: NoteFormat

    @property
    def heading(self) -> str:
        if self.note_format == "add_to_review":
            return "Add this approved guidance to the review"
        return "Check this approved guidance with staff"


_CURRENT_HANDOFF = "read_guidance_handoff(:receipt_id, :site_id, :scope_id)"
_HANDOFF_MATCHES_STATE = f"EXISTS (SELECT 1 FROM {_CURRENT_HANDOFF} WHERE state_hash = :state_hash)"
_PASSAGE_CAN_BE_USED = """
    p.site_id = :site_id AND p.scope_id = :scope_id
    AND p.approved_at <= statement_timestamp() AND p.expires_at > statement_timestamp()
    AND p.withdrawn_at IS NULL
"""
_NOTE_KEY = """
    n.receipt_id = :receipt_id AND n.site_id = :site_id AND n.scope_id = :scope_id
    AND n.policy_id = :policy_id
"""
_PASSAGE_FIELDS = """
    p.passage_id, p.document_id, p.section_id, p.document_revision, p.approved_by,
    p.body_hash, p.body
"""
_CAN_READ = "can_use_guidance(:site_id, :scope_id, ARRAY['read'])"
_CAN_WRITE = "can_use_guidance(:site_id, :scope_id, ARRAY['write'])"

_HANDOFF = text(f"SELECT * FROM {_CURRENT_HANDOFF}")
_FIND = text(f"""
    WITH words AS (SELECT plainto_tsquery('simple', fold_guide_words(:words)) AS query)
    SELECT {_PASSAGE_FIELDS}
    FROM guidance_passages AS p CROSS JOIN words
    WHERE {_PASSAGE_CAN_BE_USED} AND {_CAN_WRITE} AND {_HANDOFF_MATCHES_STATE}
        AND p.sop_id = :sop_id AND p.step_set = :step_set
        AND p.need = ANY(CAST(:needs AS text[]))
        AND p.search_words @@ words.query
    ORDER BY ts_rank(p.search_words, words.query) DESC,
        p.approved_at DESC, p.passage_id, p.document_revision
    LIMIT 3
""")
_RESERVE = text(f"""
    INSERT INTO guidance_notes (receipt_id, site_id, scope_id, state_hash, policy_id, status)
    SELECT CAST(:receipt_id AS text), CAST(:site_id AS text), CAST(:scope_id AS text),
        CAST(:state_hash AS text), CAST(:policy_id AS text), 'reserved'
    WHERE {_CAN_WRITE}
        AND {_HANDOFF_MATCHES_STATE}
    ON CONFLICT DO NOTHING
    RETURNING receipt_id
""")
_CHECK_PASSAGES = text(f"""
    SELECT {_PASSAGE_FIELDS}
    FROM guidance_passages AS p
    JOIN unnest(CAST(:passage_ids AS text[]), CAST(:revisions AS text[]), CAST(:hashes AS text[]))
        AS chosen(passage_id, document_revision, body_hash)
        ON (p.passage_id, p.document_revision, p.body_hash) =
            (chosen.passage_id, chosen.document_revision, chosen.body_hash)
    WHERE {_PASSAGE_CAN_BE_USED} AND {_CAN_WRITE}
        AND p.sop_id = :sop_id AND p.step_set = :step_set
        AND p.need = ANY(CAST(:needs AS text[]))
        AND {_HANDOFF_MATCHES_STATE}
""")
_FINISH = text(f"""
    UPDATE guidance_notes AS n SET
        status = 'ready', passage_id = p.passage_id, document_revision = p.document_revision,
        body_hash = p.body_hash, document_id = p.document_id, section_id = p.section_id,
        approved_by = p.approved_by, note_format = :note_format
    FROM guidance_passages AS p
    WHERE {_NOTE_KEY} AND {_PASSAGE_CAN_BE_USED} AND {_CAN_WRITE}
        AND n.state_hash = :state_hash AND n.status = 'reserved'
        AND p.passage_id = :passage_id AND p.document_revision = :document_revision
        AND p.body_hash = :body_hash AND p.document_id = :document_id
        AND p.section_id = :section_id AND p.approved_by = :approved_by
        AND p.sop_id = :sop_id AND p.step_set = :step_set
        AND p.need = ANY(CAST(:needs AS text[]))
        AND {_HANDOFF_MATCHES_STATE}
    RETURNING n.receipt_id
""")
_UNAVAILABLE = text(f"""
    UPDATE guidance_notes AS n SET status = 'unavailable'
    WHERE {_NOTE_KEY} AND {_CAN_WRITE} AND n.state_hash = :state_hash AND n.status = 'reserved'
""")
_READ = text(f"""
    SELECT {_PASSAGE_FIELDS}, n.note_format
    FROM guidance_notes AS n
    JOIN guidance_passages AS p USING (site_id, scope_id, passage_id, document_revision)
    WHERE {_NOTE_KEY} AND {_PASSAGE_CAN_BE_USED} AND {_CAN_READ}
        AND n.state_hash = :state_hash AND n.status = 'ready'
        AND (p.body_hash, p.document_id, p.section_id, p.approved_by) =
            (n.body_hash, n.document_id, n.section_id, n.approved_by)
        AND {_HANDOFF_MATCHES_STATE}
""")


class GuidanceStore:
    def __init__(self, engine: AsyncEngine, scope: GuideScope) -> None:
        self.engine = engine
        self.scope = scope

    def _scope(self, receipt_id: str) -> dict[str, object]:
        return {
            "receipt_id": receipt_id, "site_id": self.scope.site_id,
            "scope_id": self.scope.scope_id, "policy_id": self.scope.policy_id,
        }

    async def _handoff(self, receipt_id: str) -> RowMapping | None:
        async with read_transaction(self.engine) as connection:
            result = await connection.execute(_HANDOFF, self._scope(receipt_id))
            return result.mappings().one_or_none()

    async def get_basis(self, request: GuideRequest) -> tuple[str, list[str]] | None:
        handoff = await self._handoff(request.receipt_id)
        if handoff is None or (
            handoff["service_id"], handoff["run_id"], handoff["incident_id"],
            handoff["state_version"],
        ) != (request.service_id, request.run_id, request.incident_id, request.state_version):
            return None
        needs = []
        if handoff["missing_information"]:
            needs.append("missing-information")
        if handoff["unverified_claim"]:
            needs.append("unverified-claim")
        return str(handoff["state_hash"]), needs

    def _query(
        self, request: GuideRequest, state_hash: str, needs: list[str],
    ) -> dict[str, object]:
        return self._scope(request.receipt_id) | {
            "state_hash": state_hash, "needs": needs, "sop_id": request.sop_id,
            "step_set": request.step_set,
        }

    async def reserve(self, request: GuideRequest, state_hash: str) -> bool:
        async with write_transaction(self.engine) as connection:
            result = await connection.execute(_RESERVE, self._scope(request.receipt_id) | {
                "state_hash": state_hash,
            })
            return result.scalar_one_or_none() is not None

    async def find(
        self, request: GuideRequest, state_hash: str, needs: list[str], words: str,
    ) -> tuple[Passage, ...]:
        async with read_transaction(self.engine) as connection:
            rows = (await connection.execute(_FIND, self._query(request, state_hash, needs) | {
                "words": words,
            })).mappings().all()
        size = 0
        selected = []
        for row in rows:
            passage = _passage(row)
            byte_count = len(passage.body.encode())
            if byte_count + size <= 4096:
                selected.append(passage)
                size += byte_count
        return tuple(selected)

    async def refresh(
        self, request: GuideRequest, state_hash: str, needs: list[str], passages: tuple[Passage, ...],
    ) -> tuple[Passage, ...]:
        async with read_transaction(self.engine) as connection:
            rows = (await connection.execute(
                _CHECK_PASSAGES, self._query(request, state_hash, needs) | {
                    "passage_ids": [p.passage_id for p in passages],
                    "revisions": [p.document_revision for p in passages],
                    "hashes": [p.body_hash for p in passages],
                },
            )).mappings().all()
        current = {_passage(row) for row in rows}
        return tuple(p for p in passages if p in current)

    async def save(
        self, request: GuideRequest, state_hash: str, needs: list[str], note: GuidanceNote,
    ) -> bool:
        passage = note.passage
        async with write_transaction(self.engine) as connection:
            result = await connection.execute(_FINISH, self._query(request, state_hash, needs) | {
                "note_format": note.note_format, "passage_id": passage.passage_id,
                "document_revision": passage.document_revision, "body_hash": passage.body_hash,
                "document_id": passage.document_id, "section_id": passage.section_id,
                "approved_by": passage.approved_by,
            })
            return result.scalar_one_or_none() is not None

    async def mark_unavailable(self, request: GuideRequest, state_hash: str) -> None:
        async with write_transaction(self.engine) as connection:
            await connection.execute(_UNAVAILABLE, self._scope(request.receipt_id) | {
                "state_hash": state_hash,
            })

    async def read(self, receipt_id: str) -> GuidanceNote | None:
        handoff = await self._handoff(receipt_id)
        if handoff is None:
            return None
        async with read_transaction(self.engine) as connection:
            row = (await connection.execute(_READ, self._scope(receipt_id) | {
                "state_hash": handoff["state_hash"],
            })).mappings().one_or_none()
        if row is None or row["note_format"] not in ("check_with_staff", "add_to_review"):
            return None
        return GuidanceNote(_passage(row), row["note_format"])


def _passage(row: RowMapping) -> Passage:
    body = row["body"]
    body_hash = row["body_hash"]
    if hash_bytes(body.encode()) != body_hash:
        raise ValueError("approved passage hash does not match")
    return Passage(
        row["passage_id"], row["document_id"], row["section_id"], row["document_revision"],
        row["approved_by"], body_hash, body,
    )
