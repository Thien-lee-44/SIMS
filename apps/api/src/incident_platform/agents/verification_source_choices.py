"""Let the verifier select sources without rewriting checked references."""

from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, JsonValue, TypeAdapter, model_validator

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.agents.roles import RoleProfile, RoleReplyKind
from incident_platform.agents.source_role_response import CommonRoleResponse
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.claim_verdicts import ClaimVerdict
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.full_model import FullRecord
from incident_platform.state.binding import StateBinding

CHECKED_CLAIM_SOURCES = "checked_claim_sources"
_SOURCE_FIELDS = ("evidence_refs", "sop_refs", "digital_twin_refs")
_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


class ClaimSourceCheck(FullRecord):
    claim_id: StableId
    status: ClaimVerdict
    reason: NonBlankText
    source_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class VerificationSourceReply(FullRecord):
    schema_id: Literal[RoleReplyKind.WITH_SOURCE_IDS]
    role_id: Literal["verification"]
    role_profile: Literal[RoleProfile.FIXED_WITH_SOURCE_TOOLS]
    basis: StateBinding
    reason: NonBlankText
    proposals: tuple[()]
    payload: None
    claim_checks: tuple[ClaimSourceCheck, ...]

    @model_validator(mode="after")
    def _check_claims(self) -> Self:
        reject_duplicates(tuple(check.claim_id for check in self.claim_checks))
        return self


@dataclass(frozen=True, slots=True)
class _Choice:
    field: str
    reference: dict[str, JsonValue]

    def describe(self, source_id: str) -> dict[str, JsonValue]:
        reference = self.reference
        if self.field == "evidence_refs":
            return {"source_id": source_id, "evidence_id": reference["evidence_id"]}
        if self.field == "sop_refs":
            evaluation = _JSON_OBJECT.validate_python(reference["evaluation"])
            step = _JSON_OBJECT.validate_python(reference["step_ref"])
            return {"source_id": source_id, "evaluation_id": evaluation["evaluation_id"],
                    "step_id": step["step_id"]}
        context = _JSON_OBJECT.validate_python(reference["context"])
        return {"source_id": source_id, "context_id": context["context_id"],
                "entity_ids": reference["entity_ids"], "relation_ids": reference["relation_ids"]}


def _source_choices(material: str) -> dict[str, dict[str, _Choice]]:
    saved = _JSON_OBJECT.validate_python(strict_json_loads(material))
    raw_claims = saved["claims"]
    if not isinstance(raw_claims, str):
        raise ValueError("The saved review does not contain its claims.")
    claims = strict_json_loads(raw_claims)
    if not isinstance(claims, list):
        raise ValueError("The saved review does not contain a claim list.")
    choices: dict[str, dict[str, _Choice]] = {}
    source_number = 0
    for claim_value in claims:
        claim = _JSON_OBJECT.validate_python(claim_value)
        claim_id = claim["claim_id"]
        if not isinstance(claim_id, str) or claim_id in choices:
            raise ValueError("The saved review must have distinct claim IDs.")
        sources: dict[str, _Choice] = {}
        original = _JSON_OBJECT.validate_python(claim["original"])
        for field in _SOURCE_FIELDS:
            entries = original[field]
            if not isinstance(entries, list):
                raise ValueError("The saved claim references must be lists.")
            seen: set[bytes] = set()
            for entry in entries:
                reference = _JSON_OBJECT.validate_python(entry)
                key = write_stable_json(reference)
                if key in seen:
                    raise ValueError("The saved claim has a repeated reference.")
                seen.add(key)
                source_number += 1
                sources[f"source_{source_number}"] = _Choice(field, reference)
        choices[claim_id] = sources
    return choices


def checked_claim_sources(material: str) -> dict[str, list[dict[str, JsonValue]]]:
    """Describe each choice using the identity already present in the supplied claim."""
    return {
        claim_id: [choice.describe(source_id) for source_id, choice in sources.items()]
        for claim_id, sources in _source_choices(material).items()
    }


def load_verification_source_reply(raw: str, material: str) -> CommonRoleResponse:
    """Resolve the selected IDs from their own original claim without changing its references."""
    reply = VerificationSourceReply.model_validate(strict_json_loads(raw))
    eligible = _source_choices(material)
    if {check.claim_id for check in reply.claim_checks} != eligible.keys():
        raise ValueError("Return exactly one check per saved claim.")
    checks: list[dict[str, object]] = []
    for check in reply.claim_checks:
        sources = eligible[check.claim_id]
        references: dict[str, list[dict[str, JsonValue]]] = {field: [] for field in _SOURCE_FIELDS}
        for source in check.source_ids:
            if source not in sources:
                raise ValueError("The selected source was not supplied for this claim.")
            choice = sources[source]
            references[choice.field].append(choice.reference)
        checks.append({**check.model_dump(exclude={"source_ids"}, mode="json"), **references})
    return CommonRoleResponse.model_validate({
        **reply.model_dump(exclude={"claim_checks"}, mode="json"),
        "claim_checks": checks,
    })


def requested_claim_sources(request: InferenceRequest, material: str) -> bool:
    """Check the saved request listed the same claim-local source choices as the review."""
    if request.context.role != ROLE_VERIFICATION or not request.messages:
        return False
    last = request.messages[-1]
    if last.role != "user":
        return False
    try:
        document = strict_json_loads(last.content)
    except ValueError:
        return False
    if not isinstance(document, dict) or CHECKED_CLAIM_SOURCES not in document:
        return False
    if document[CHECKED_CLAIM_SOURCES] != checked_claim_sources(material):
        raise ValueError("The saved request lists different sources from the original review.")
    return True
