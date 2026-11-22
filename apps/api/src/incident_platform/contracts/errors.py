from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from typing import cast

from pydantic import ValidationError
from pydantic_core import PydanticCustomError

# Pydantic error type that carries a list of cross-field violations; expanded back
# into individual violations by violations_from_pydantic.
CONTRACT_VIOLATIONS = "CONTRACT_VIOLATIONS"


@dataclass(frozen=True)
class ContractViolation:
    """One machine-readable reason an artifact was rejected."""

    code: str
    loc: tuple[str | int, ...]
    message: str

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "loc": list(self.loc), "message": self.message}


class ArtifactRejectedError(Exception, ABC):
    """Base class for every structured rejection of a controlled artifact."""

    @abstractmethod
    def to_dict(self) -> dict[str, object]: ...


def raise_violations(violations: Iterable[ContractViolation]) -> None:
    """Raise all cross-field violations at once from inside a Pydantic validator."""
    collected = [v.to_dict() for v in violations]
    if collected:
        raise PydanticCustomError(
            CONTRACT_VIOLATIONS,
            "{count} contract violation(s)",
            {"count": len(collected), "violations": collected},
        )


def violations_from_pydantic(
    error: ValidationError,
    prefix: tuple[str | int, ...] = (),
    *,
    max_violations: int | None = None,
) -> list[ContractViolation]:
    """Keep full diagnostics by default; bounded callers avoid constructing discarded
    violations. The limit counts flattened violations, including cross-field ones.

    Pydantic still materializes its native error dictionaries, so this bounds the
    additional ContractViolation objects, not the underlying validation work.
    """
    if max_violations is not None and max_violations < 1:
        raise ValueError("max_violations must be positive")
    return list(islice(_iter_violations(error, prefix), max_violations))


def _iter_violations(
    error: ValidationError, prefix: tuple[str | int, ...]
) -> Iterator[ContractViolation]:
    for detail in error.errors(include_url=False):
        loc = prefix + tuple(detail["loc"])
        if detail["type"] == CONTRACT_VIOLATIONS:
            nested = cast(list[dict[str, object]], detail["ctx"]["violations"])
            for item in nested:
                yield ContractViolation(
                    str(item["code"]),
                    loc + tuple(cast(list[str | int], item["loc"])),
                    str(item["message"]),
                )
        else:
            yield ContractViolation(detail["type"], loc, detail["msg"])
