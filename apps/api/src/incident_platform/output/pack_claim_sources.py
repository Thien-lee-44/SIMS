"""Store repeated claim sources once in the verifier request."""

from typing import Annotated

from pydantic import BeforeValidator, Field, JsonValue

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.full_model import FullRecord

Index = Annotated[int, Field(strict=True, ge=0)]


def _json_arrays(value: object) -> object:
    # FullRecord copies arrays as tuples. Pydantic needs lists for JSON values.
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

    def to_original_bytes(self) -> bytes:
        """Restore the original source order and repeated entries."""
        def read_sources(
            table: tuple[Document, ...], row_numbers: tuple[int, ...]
        ) -> tuple[Document, ...]:
            if any(index >= len(table) for index in row_numbers):
                raise ValueError("compact verifier references a missing source row")
            return tuple(table[index] for index in row_numbers)

        return write_stable_json([
            _OriginalClaim(
                claim_id=claim.claim_id, statement=claim.statement, original=claim.original,
                evidence=read_sources(self.evidence, claim.evidence_indices),
                sops=read_sources(self.sops, claim.sop_indices),
                contexts=read_sources(self.contexts, claim.context_indices),
            ).model_dump(mode="json")
            for claim in self.claims
        ])


def pack_claim_sources(original_claim_bytes: bytes) -> CompactClaimMaterial:
    """Share source documents of the same kind when their bytes match."""
    value = strict_json_loads(original_claim_bytes)
    if not isinstance(value, list) or not value:
        raise ValueError("compact verifier requires original ordered claim material")

    def find_or_add_sources(
        rows: tuple[Document, ...], table: list[Document], indices: dict[bytes, int]
    ) -> tuple[int, ...]:
        row_numbers = []
        for row in rows:
            source_bytes = write_stable_json(row)
            if source_bytes not in indices:
                indices[source_bytes] = len(table)
                table.append(row)
            row_numbers.append(indices[source_bytes])
        return tuple(row_numbers)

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
            evidence_indices=find_or_add_sources(claim.evidence, evidence, evidence_indices),
            sop_indices=find_or_add_sources(claim.sops, sops, sop_indices),
            context_indices=find_or_add_sources(claim.contexts, contexts, context_indices),
        ))
    result = CompactClaimMaterial(claims=tuple(claims), evidence=tuple(evidence),
                                  sops=tuple(sops), contexts=tuple(contexts))
    if result.to_original_bytes() != original_claim_bytes:
        raise ValueError("The shorter verifier input changed the source data.")
    return result
