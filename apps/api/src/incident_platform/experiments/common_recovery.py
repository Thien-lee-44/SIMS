"""Original owned lookup selectors and canonical evidence, never portable resume authority."""

from typing import Literal, Self

from pydantic import JsonValue, field_validator, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.experiments.source_material import SourceMaterial
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import _json_arrays


class CommonRecoveryRecord(FullRecord):
    schema_id: Literal["common_recovery"]
    schema_version: Literal["1.0.0"]
    run_id: StableId
    incident_id: StableId
    canonical_evidence: tuple[dict[str, JsonValue], ...]
    initial_snapshot_id: StableId | None
    state_receipt_ids: tuple[StableId, ...]
    observation_receipt_ids: tuple[StableId, ...]
    pending_observation_receipt: StableId | None
    pending_state_receipt: StableId | None
    input_keys: tuple[str, ...]
    source_material: tuple[SourceMaterial, ...]

    @field_validator("canonical_evidence", mode="before")
    @classmethod
    def _evidence(cls, value: object) -> tuple[dict[str, JsonValue], ...]:
        if not isinstance(value, tuple | list):
            raise TypeError("canonical evidence requires ordered records")
        return tuple(dump_evidence(parse_evidence(_json_arrays(record))) for record in value)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        for values in (self.state_receipt_ids, self.observation_receipt_ids, self.input_keys):
            if len(set(values)) != len(values):
                raise ValueError("retained recovery selector cannot repeat")
        if self.initial_snapshot_id is None and (
            self.state_receipt_ids or self.observation_receipt_ids or self.pending_observation_receipt
            or self.pending_state_receipt
        ):
            raise ValueError("raw recovery cannot carry State ownership selectors")
        return self
