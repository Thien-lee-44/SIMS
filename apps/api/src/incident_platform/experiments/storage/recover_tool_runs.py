"""Find the source and database receipts needed to recover a tool run."""

from typing import Final, Literal, Self, get_args

from pydantic import JsonValue, field_validator, model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import _json_arrays
from incident_platform.tools.source_documents import SourceMaterial

SavedRunProgressKind = Literal["saved_run_progress"]
SAVED_RUN_PROGRESS: Final = get_args(SavedRunProgressKind)[0]


class CommonRecoveryRecord(FullRecord):
    schema_id: SavedRunProgressKind
    run_id: StableId
    incident_id: StableId
    stored_evidence: tuple[dict[str, JsonValue], ...]
    initial_saved_state_id: StableId | None
    state_receipt_ids: tuple[StableId, ...]
    observation_receipt_ids: tuple[StableId, ...]
    unconfirmed_source_read_id: StableId | None
    unconfirmed_state_change_id: StableId | None
    input_keys: tuple[str, ...]
    source_material: tuple[SourceMaterial, ...]

    @field_validator("stored_evidence", mode="before")
    @classmethod
    def _evidence(cls, value: object) -> tuple[dict[str, JsonValue], ...]:
        if not isinstance(value, tuple | list):
            raise TypeError("accepted evidence requires ordered records")
        return tuple(dump_evidence(parse_evidence(_json_arrays(record))) for record in value)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        for values in (self.state_receipt_ids, self.observation_receipt_ids, self.input_keys):
            if len(set(values)) != len(values):
                raise ValueError("saved recovery selector cannot repeat")
        if self.initial_saved_state_id is None and (
            self.state_receipt_ids or self.observation_receipt_ids or self.unconfirmed_source_read_id
            or self.unconfirmed_state_change_id
        ):
            raise ValueError("Raw evidence recovery cannot use state record IDs.")
        return self
