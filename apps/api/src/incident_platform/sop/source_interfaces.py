"""Read the SOP and evidence sources chosen by the application."""

from collections.abc import Callable
from typing import NoReturn, Protocol

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import INPUT_IDENTITY_MISMATCH, ContractViolation
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.evidence.loader import EvidenceValidationError
from incident_platform.sop.definition_io import SopValidationError
from incident_platform.sop.definition_model import RequirementRef
from incident_platform.sop.evaluation import SopEvaluationValidationError
from incident_platform.sop.evaluation_sources import EvaluationRef, EvidenceSourceRef, SopSourceRef
from incident_platform.state.binding import StateBinding

Loc = tuple[str | int, ...]


class SopEvaluationReader(Protocol):
    """Load possible procedure results for the current run.

    Check each result against its reference, state and independently supplied
    sources. Keep the accepted history separate.
    """

    def load(self, reference: EvaluationRef) -> bytes | None: ...


class SavedEvaluationHistory(Protocol):
    """Index saved, checked SOP results for the selected run.

    Include every input link in the checked results. Return every match for the
    selected run or an empty result. Verify the history against records saved
    by the application.
    """

    def for_requirement(self, reference: RequirementRef) -> tuple[bytes, ...]: ...

    def for_missing_id(self, missing_information_id: str) -> tuple[bytes, ...]: ...

    def evaluation_json(self, reference: EvaluationRef) -> bytes | None: ...


class SopSourceReader(Protocol):
    """Read sources through readers chosen by the app.

    Check which run an evidence record belongs to. Read procedure bytes from the
    installed source list. Let a read failure reach the caller so it stays separate
    from a missing fact.
    """

    @property
    def resolver_id(self) -> str: ...

    @property
    def source_rules(self) -> str: ...

    def sop_json(self, reference: SopSourceRef) -> bytes | None: ...

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None: ...

    def history_for(self, state: StateBinding) -> SavedEvaluationHistory: ...


def reject(code: str, loc: Loc, message: str) -> NoReturn:
    raise SopEvaluationValidationError((ContractViolation(code, loc, message),))


def read_source[T](raw: bytes | None, reader: Callable[[str | bytes], T], loc: Loc) -> T:
    """Check the original JSON bytes supplied by the reader."""
    if not isinstance(raw, bytes):
        reject(INPUT_IDENTITY_MISMATCH, loc, "The source reader did not return the saved JSON bytes.")
    try:
        return reader(raw)
    except InvalidJsonError as exc:
        reject(exc.code, loc, exc.message)
    except EnvelopeError as exc:
        reject(exc.code.value, loc, "The saved source has an invalid or unsupported format.")
    except (EvidenceValidationError, SopValidationError, SopEvaluationValidationError) as exc:
        raise SopEvaluationValidationError(
            tuple(ContractViolation(v.code, loc + v.loc, v.message) for v in exc.violations)
        ) from exc
