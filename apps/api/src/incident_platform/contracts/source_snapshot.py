"""Source-preserving snapshots before schema-directed model serialization."""

from collections.abc import Mapping

from pydantic import BaseModel

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH


class SourceSnapshotError(ValueError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__("source snapshot rejected")
        self.violations = violations


def source_snapshot(value: object) -> object:
    """Copy source attributes without silently dropping extras or following cycles."""
    return _snapshot_value(value, (), set(), 1)


def _snapshot_value(
    value: object,
    loc: tuple[str | int, ...],
    ancestors: set[int],
    depth: int,
) -> object:
    if not isinstance(value, (BaseModel, Mapping, list, tuple)):
        return value
    if depth > MAX_JSON_DEPTH:
        raise SourceSnapshotError(
            (ContractViolation("INVALID_JSON_VALUE", loc, "source nesting exceeds JSON depth"),)
        )
    identity = id(value)
    if identity in ancestors:
        raise SourceSnapshotError(
            (ContractViolation("INVALID_JSON_VALUE", loc, "source contains a container cycle"),)
        )
    ancestors.add(identity)
    try:
        if isinstance(value, BaseModel):
            attributes = _checked_model_attributes(value, loc)
            return {
                key: _snapshot_value(child, loc + (key,), ancestors, depth + 1)
                for key, child in attributes.items()
            }
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) for key in value):
                raise SourceSnapshotError(
                    (ContractViolation("INVALID_JSON_VALUE", loc, "object keys must be strings"),)
                )
            return {
                key: _snapshot_value(child, loc + (key,), ancestors, depth + 1)
                for key, child in value.items()
            }
        return tuple(
            _snapshot_value(child, loc + (index,), ancestors, depth + 1)
            for index, child in enumerate(value)
        )
    finally:
        # Shared noncyclic objects may occur at different source paths.
        ancestors.remove(identity)


def _checked_model_attributes(model: BaseModel, loc: tuple[str | int, ...]) -> dict[str, object]:
    attributes = dict(model.__dict__)
    if any(not isinstance(key, str) for key in attributes):
        raise SourceSnapshotError(
            (ContractViolation("INVALID_JSON_VALUE", loc, "model keys must be strings"),)
        )
    unknown_names = set(attributes).difference(type(model).model_fields)
    for extras in (model.__pydantic_extra__, model.__pydantic_private__):
        if extras is None:
            continue
        if not isinstance(extras, Mapping) or any(not isinstance(key, str) for key in extras):
            raise SourceSnapshotError(
                (ContractViolation("INVALID_JSON_VALUE", loc, "invalid model extra attributes"),)
            )
        # A permissive model cannot smuggle a second value even for a declared key.
        unknown_names.update(extras)
    if unknown_names:
        raise SourceSnapshotError(
            tuple(
                ContractViolation(
                    "extra_forbidden",
                    loc + (name,),
                    "unregistered model attribute is not permitted",
                )
                for name in sorted(unknown_names)
            )
        )
    # Preserve subclass-declared fields too; the exact registered reader rejects
    # fields outside its own schema instead of silently serializing them away.
    return attributes
