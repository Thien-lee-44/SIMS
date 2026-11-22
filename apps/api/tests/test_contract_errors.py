"""Bound HTTP diagnostics without changing the full domain error conversion."""

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError, field_validator

from incident_platform.contracts import errors
from incident_platform.contracts.errors import (
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)


class _MixedErrors(BaseModel):
    before: int
    nested: int
    after: int

    @field_validator("nested")
    @classmethod
    def _cross_field_violations(cls, value: int) -> int:
        raise_violations(ContractViolation(f"RULE_{index}", (index,), f"rule {index}")
                         for index in range(5))
        return value


@pytest.mark.parametrize("limit", [1, 3, 6, 8])
def test_diagnostic_limits_apply_after_flattening_and_keep_prefix_order(limit: int) -> None:
    with pytest.raises(ValidationError) as caught:
        _MixedErrors.model_validate({"before": "bad", "nested": 1, "after": "bad"})
    full = violations_from_pydantic(caught.value, ("events", 2))

    bounded = violations_from_pydantic(caught.value, ("events", 2), max_violations=limit)

    assert [violation.loc for violation in full] == [
        ("events", 2, "before"),
        *(("events", 2, "nested", index) for index in range(5)),
        ("events", 2, "after"),
    ]
    assert bounded == full[:limit]


def test_bounded_conversion_does_not_construct_discarded_violations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError) as caught:
        TypeAdapter(list[int]).validate_python(["bad"] * 10_000)
    constructed = 0

    def count_violation(
        code: str, loc: tuple[str | int, ...], message: str,
    ) -> ContractViolation:
        nonlocal constructed
        constructed += 1
        return ContractViolation(code, loc, message)

    monkeypatch.setattr(errors, "ContractViolation", count_violation)

    bounded = violations_from_pydantic(caught.value, max_violations=257)

    assert len(bounded) == constructed == 257
    assert bounded[0].loc == (0,) and bounded[-1].loc == (256,)


@pytest.mark.parametrize("limit", [0, -1])
def test_diagnostic_limits_must_be_positive(limit: int) -> None:
    with pytest.raises(ValidationError) as caught:
        TypeAdapter(int).validate_python("bad")
    with pytest.raises(ValueError, match="max_violations must be positive"):
        violations_from_pydantic(caught.value, max_violations=limit)
