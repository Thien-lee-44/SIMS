"""Application-owned retained sources; wire claims never select or authorize this port."""

from collections.abc import Callable
from typing import NoReturn, Protocol

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.evidence.loader import EvidenceValidationError
from incident_platform.sop.evaluation import SopEvaluationValidationError
from incident_platform.sop.evaluation_sources import EvaluationRef, EvidenceSourceRef, SopSourceRef
from incident_platform.sop.loader import SopValidationError
from incident_platform.sop.model import RequirementRef
from incident_platform.state.binding import StateBinding

Loc = tuple[str | int, ...]


class EvaluationOwner(Protocol):
    """Application-selected current candidates, distinct from accepted history.

    Returned bytes remain untrusted: consumers verify the exact reference and
    current State binding and recompute from independent sources. This lookup
    never promotes a candidate into canonical evaluation history.
    """

    def load(self, reference: EvaluationRef) -> bytes | None: ...


class RetainedEvaluationHistory(Protocol):
    """Complete namespace-scoped index, independently owned by the application.

    Index all input item_bindings in retained, source-recomputed canonical
    evaluations. Queries return every matching artifact, never an arbitrary
    favorable subset. Empty is explicit. An imported inspection artifact or
    request-supplied flag cannot establish canonical-history provenance.
    """

    def for_requirement(self, reference: RequirementRef) -> tuple[bytes, ...]: ...

    def for_missing_id(self, missing_information_id: str) -> tuple[bytes, ...]: ...

    def evaluation_json(self, reference: EvaluationRef) -> bytes | None: ...


class SopSourceReader(Protocol):
    """Server-assembled immutable source access, never a request-selected adapter.

    Evidence lookups attest canonical ownership of the run/evidence key (run_id
    is external to EvidenceRecord). SOP bytes come from the controlled source
    registry. Source provenance/completeness is an application obligation, not
    something a constructible Python wrapper, matching hash or resolver ID proves.
    Provider exceptions propagate; they never become unknown/missing facts.
    """

    @property
    def resolver_id(self) -> str: ...

    @property
    def resolver_rules_version(self) -> str: ...

    def sop_json(self, reference: SopSourceRef) -> bytes | None: ...

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None: ...

    def history_for(self, state: StateBinding) -> RetainedEvaluationHistory: ...


def reject(code: str, loc: Loc, message: str) -> NoReturn:
    raise SopEvaluationValidationError((ContractViolation(code, loc, message),))


def read_source[T](raw: bytes | None, reader: Callable[[str | bytes], T], loc: Loc) -> T:
    """Use the existing exact JSON reader; do not serialize model-based sources."""
    if not isinstance(raw, bytes):
        reject("INPUT_IDENTITY_MISMATCH", loc, "retained canonical JSON bytes are unavailable")
    try:
        return reader(raw)
    except InvalidJsonError as exc:
        reject(exc.code, loc, exc.message)
    except EnvelopeError as exc:
        reject(exc.code.value, loc, "retained source has an unsupported or invalid envelope")
    except (EvidenceValidationError, SopValidationError, SopEvaluationValidationError) as exc:
        raise SopEvaluationValidationError(
            tuple(ContractViolation(v.code, loc + v.loc, v.message) for v in exc.violations)
        ) from exc
