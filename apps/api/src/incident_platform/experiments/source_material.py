"""Exact independently read SOP/DT bytes retained as evidence, never installed as owners."""

from typing import Literal

import rfc8785
from pydantic import BaseModel, StrictStr

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.output.full_model import FullRecord


class SourceMaterial(FullRecord):
    family: Literal["sop_definition", "dt_snapshot"]
    selector_json: StrictStr
    document: StrictStr


class SourceMaterialCapture:
    def __init__(self) -> None:
        self._values: list[SourceMaterial] = []

    @property
    def records(self) -> tuple[SourceMaterial, ...]:
        return tuple(SourceMaterial.model_validate(source_snapshot(value)) for value in self._values)

    def record(self, family: Literal["sop_definition", "dt_snapshot"], selector: BaseModel,
               raw: object) -> None:
        if raw is None:
            return
        if type(raw) is not bytes:
            raise TypeError("source owner must return actual retained bytes")
        value = SourceMaterial(family=family, selector_json=rfc8785.dumps(selector.model_dump(mode="json")).decode(),
                               document=raw.decode("utf-8"))
        if value not in self._values:
            self._values.append(value)
