"""Lossless sharing of original verifier sources; never independent authority."""

from typing import Annotated

import rfc8785
from pydantic import BeforeValidator, Field, JsonValue

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.full_model import FullRecord

Index = Annotated[int, Field(strict=True, ge=0)]
def _json_arrays(value: object) -> object:
    # FullRecord snapshots arrays to tuples. Restore only array representation
    # for Pydantic's JSON value type; canonical equivalence is checked below.
    if isinstance(value, (list, tuple)):
        return [_json_arrays(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_arrays(item) for key, item in value.items()}
    return value


Document = Annotated[dict[str, JsonValue], BeforeValidator(_json_arrays)]


class _OriginalClaim(FullRecord):
    claim_id: StableId
    statement: str
    original: Document
    evidence: tuple[Document, ...]
    sops: tuple[Document, ...]
    contexts: tuple[Document, ...]


class CompactClaim(FullRecord):
    claim_id: StableId
    statement: str
    original: Document
    evidence_indices: tuple[Index, ...]
    sop_indices: tuple[Index, ...]
    context_indices: tuple[Index, ...]


class CompactClaimMaterial(FullRecord):
    claims: Annotated[tuple[CompactClaim, ...], Field(min_length=1)]
    evidence: tuple[Document, ...]
    sops: tuple[Document, ...]
    contexts: tuple[Document, ...]

    def expanded(self) -> bytes:
        """Restore exact old canonical shape/order/multiplicity, or reject it."""
        def read(table: tuple[Document, ...], membership: tuple[int, ...]) -> tuple[Document, ...]:
            if any(index >= len(table) for index in membership):
                raise ValueError("compact verifier references a missing source row")
            return tuple(table[index] for index in membership)

        return rfc8785.dumps([
            _OriginalClaim(
                claim_id=claim.claim_id, statement=claim.statement, original=claim.original,
                evidence=read(self.evidence, claim.evidence_indices),
                sops=read(self.sops, claim.sop_indices),
                contexts=read(self.contexts, claim.context_indices),
            ).model_dump(mode="json")
            for claim in self.claims
        ])


def compact_claim_material(legacy: bytes) -> CompactClaimMaterial:
    """Coalesce byte-identical documents within each family, not IDs or views."""
    value = strict_json_loads(legacy)
    if not isinstance(value, list) or not value:
        raise ValueError("compact verifier requires original ordered claim material")

    def intern(rows: tuple[Document, ...], table: list[Document],
               indices: dict[bytes, int]) -> tuple[int, ...]:
        membership = []
        for row in rows:
            canonical = rfc8785.dumps(row)
            if canonical not in indices:
                indices[canonical] = len(table)
                table.append(row)
            membership.append(indices[canonical])
        return tuple(membership)

    evidence: list[Document] = []
    sops: list[Document] = []
    contexts: list[Document] = []
    evidence_indices: dict[bytes, int] = {}
    sop_indices: dict[bytes, int] = {}
    context_indices: dict[bytes, int] = {}
    claims = []
    for item in value:
        claim = _OriginalClaim.model_validate(item)
        claims.append(CompactClaim(
            claim_id=claim.claim_id, statement=claim.statement, original=claim.original,
            evidence_indices=intern(claim.evidence, evidence, evidence_indices),
            sop_indices=intern(claim.sops, sops, sop_indices),
            context_indices=intern(claim.contexts, contexts, context_indices),
        ))
    result = CompactClaimMaterial(claims=tuple(claims), evidence=tuple(evidence),
                                  sops=tuple(sops), contexts=tuple(contexts))
    if result.expanded() != legacy:
        raise ValueError("compact verifier projection did not preserve exact source material")
    return result
