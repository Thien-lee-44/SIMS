"""Keep the exact SOP and Digital Twin bytes read by a run."""

from typing import Literal

from pydantic import BaseModel, StrictStr

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.output.full_model import FullRecord


class SourceMaterial(FullRecord):
    family: Literal["sop_definition", "building_map"]
    selector_json: StrictStr
    document: StrictStr


class SourceMaterialCopies:
    def __init__(self) -> None:
        self._values: list[SourceMaterial] = []

    @property
    def records(self) -> tuple[SourceMaterial, ...]:
        return tuple(SourceMaterial.model_validate(copy_source_values(value)) for value in self._values)

    def record(self, family: Literal["sop_definition", "building_map"], selector: BaseModel,
               raw: object) -> None:
        if raw is None:
            return
        if type(raw) is not bytes:
            raise TypeError("The source reader must return the saved bytes.")
        value = SourceMaterial(family=family, selector_json=write_stable_json(selector.model_dump(mode="json")).decode(),
                               document=raw.decode("utf-8"))
        if value not in self._values:
            self._values.append(value)
