"""Read a checked operating reference for the report's recorded measurements."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from incident_platform.buildings.analysis.saved_operating_reference import (
    SavedReferenceFiles,
    SavedReferenceObservations,
    saved_operating_reference_records,
)
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.reports.incident_context import ReportBuildingContext, TimedReading
from incident_platform.buildings.simulation.observations import BuildingRun
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.model import EvidenceWithSource


class ReadingReferenceFiles(DesignRecord):
    current_run_id: StableId
    reference_run: BuildingRun
    files: SavedReferenceFiles


@dataclass(frozen=True)
class ReadingReference:
    definition: ReadingReferenceFiles
    root: Path

    def records(self, context: ReportBuildingContext, *, exercise_id: str) -> tuple[EvidenceWithSource, ...]:
        definition = self.definition
        if definition.current_run_id != context.run.run_id:
            raise ValueError("The operating reference belongs to another building run.")
        # This shared reader checks both run bindings, files, operating inputs,
        # model/map identities and the report's availability cutoff.
        return saved_operating_reference_records(
            definition.files, self.root, definition.reference_run, context, exercise_id=exercise_id,
        )

    def read(self, context: ReportBuildingContext) -> tuple[TimedReading, ...]:
        definition = self.definition
        records = self.records(context, exercise_id="building_source_readings")
        admitted: set[tuple[str, int]] = set()
        for record in records:
            point, samples = record.payload.get("point"), record.payload.get("readings")
            if not isinstance(point, str) or not isinstance(samples, tuple):
                raise TypeError("The checked reference needs a physical point and saved samples.")
            for sample in samples:
                if not isinstance(sample, Mapping) or type(sample.get("simulation_second")) is not int:
                    raise ValueError("The checked reference sample needs its simulation second.")
                second = sample["simulation_second"]
                if not isinstance(second, int):
                    raise TypeError("The reference simulation second is invalid.")
                admitted.add((point, second))
        saved = SavedReferenceObservations.model_validate(strict_json_loads(
            definition.files.reference_observations.read(self.root)
        ))
        return tuple(
            TimedReading(
                simulation_second=batch.simulation_second,
                simulated_observed_at=definition.reference_run.observed_at(batch.simulation_second).isoformat(),
                received_at=batch.received_at, reading=reading,
            )
            for batch in saved.observations
            for reading in batch.readings
            if (reading.point, batch.simulation_second) in admitted
        )
