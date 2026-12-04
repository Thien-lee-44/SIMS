import { useEffect, useState } from "react";
import { readBuildingResult } from "../../pages/operator_api";
import { displayReading } from "../../pages/display_reading";
import { vietnamTime } from "../../pages/display_time";
import { showName, readScene, type BuildingScene } from "../map/scene_file";
import type { AnalysisAttempt, SourceAssessment, SourceTimedReading, SimulationRun } from "../runs/simulation";

import { reportLocationLabels } from "../map/report_locations";

type SourceLocations = { scene: BuildingScene; run: SimulationRun };
export function sourceLocation(id: string, scene?: BuildingScene): string {
  return scene ? reportLocationLabels(scene)[id] ?? "Location unavailable" : "Loading location…";
}
export function selectedSamples(choice: string, samples: readonly SourceTimedReading[]): SourceTimedReading[] {
  const direct = samples.filter((item) => `${item.reading.point}_at_${item.simulation_second}` === choice);
  if (direct.length === 1) return direct;
  const pairs = samples.flatMap((a) => samples.filter((b) => a !== b
    && a.simulation_second === b.simulation_second
    && `${a.reading.entity_id}_minus_${b.reading.entity_id}_at_${a.simulation_second}` === choice).map((b) => [a, b]));
  return pairs.length === 1 ? pairs[0] : [];
}
export function sourceSampleTime(sample: SourceTimedReading): string {
  // selected_readings are copied from this assessment's checked observation batches.
  // Their received_at belongs to that sensor sample, not to an imported reference.
  const collected = vietnamTime(sample.received_at);
  return collected !== "Time unavailable" ? "Collected " + collected : "Collection time unavailable";
}

export function matchedSourceReference(sample: SourceTimedReading, assessment: SourceAssessment): SourceTimedReading | undefined {
  if (!assessment.reference_run_id) return undefined;
  const matches = (assessment.reference_readings ?? []).filter((other) =>
    other.simulation_second === sample.simulation_second
    && other.reading.point === sample.reading.point && other.reading.entity_id === sample.reading.entity_id
    && other.reading.kind === sample.reading.kind && other.reading.unit === sample.reading.unit);
  return matches.length === 1 ? matches[0] : undefined;
}

export function SystemSourceEstimate({ assessment, locations }: { assessment: SourceAssessment; locations?: SourceLocations }) {
  const savedReadings = new Set(assessment.recovered_reads);
  const samples = assessment.selected_readings ?? [];
  return <section aria-label="Source assessment">
    <h4>Source assessment</h4>
    <p><strong>{assessment.source ? "Estimated source: " + showName(assessment.source) : "Search completed · Source not identified"}</strong></p>
    <p>{assessment.source ? "The source search selected this estimate from its readings; it is not a confirmed equipment fault."
      : assessment.outside_model ? "The selected readings did not match the known source patterns."
        : "The selected readings did not distinguish one source from the remaining possibilities."}</p>
    {assessment.rooms_to_watch.length > 0 && <dl className="record-fields"><div><dt>Rooms to watch</dt><dd>
      {assessment.rooms_to_watch.map((id) => sourceLocation(id, locations?.scene)).join(", ")}
    </dd></div></dl>}
    {assessment.reading_order.length > 0 && <details><summary>Sensor samples selected by the source search · {assessment.reads}</summary>
      <ol className="source-reading-order">{assessment.reading_order.map((choice, index) => {
        const selected = selectedSamples(choice, samples);
        return <li key={choice}><strong>Selection {index + 1}</strong>
          {selected.length ? <ul className="compact-rows">{selected.map((sample) => {
            const reference = matchedSourceReference(sample, assessment);
            return <li key={sample.reading.point}>
            <div><strong>{sourceLocation(sample.reading.entity_id, locations?.scene)}</strong>
              <p>{displayReading(sample.reading.value, sample.reading.unit)} · {savedReadings.has(choice) ? "Used saved sample" : "Recorded sample"}</p>
              {reference && <p>Matched operating reference: {displayReading(reference.reading.value, reference.reading.unit)}
                {" · Difference: "}{displayReading(sample.reading.value - reference.reading.value, sample.reading.unit, true)}</p>}
              <p>{sourceSampleTime(sample)}</p></div>
          </li>; })}</ul> : <p>Selected; the exact sample details are not stored in this result.</p>}
        </li>;
      })}</ol>
    </details>}
  </section>;
}

const unavailableReasons: Record<string, string> = {
  model_map_not_supported: "The source-search references do not match this building model and signal map.",
  independent_measurements_not_prepared: "Independent measurements needed by the source search have not been prepared.",
  source_plan_not_installed: "The source-search setup is missing.",
  source_assessment_store_unavailable: "The storage needed to save the source-search result is unavailable.",
  compatible_reading_plan_unavailable: "A reading plan matching this building and its measurements is unavailable.",
  saved_readings_unavailable: "The required saved measurements are unavailable.",
  calibration_run_cannot_be_evaluated: "These readings belong to the source-search reference set and cannot be used as an independent incident check.",
  saved_reading_time_unavailable: "The saved measurements have no usable observation time.",
  calibration_operating_references_not_prepared: "The operating references required by the source search have not been prepared.",
  matched_operating_reference_unavailable: "No operating reference matches this building and run conditions.",
  matched_reference_readings_incomplete: "The operating reference is missing matching measurements for this report.",
  observed_physical_point_not_calibrated: "The source-search reference data does not cover a measured sensor.",
  compatible_physical_readings_unavailable: "No compatible physical measurements are available for this source search.",
};
const failedReasons: Record<string, string> = {
  source_plan_invalid: "The source search could not validate or read its configured inputs.",
  duplicate_saved_physical_readings: "Conflicting duplicate samples prevented the source search from running.",
  physical_reading_contract_mismatch: "The measured sensor, quantity or unit does not match the source-search reference.",
};
export function SourceAvailability({ attempt }: { attempt: AnalysisAttempt }) {
  const [locations, setLocations] = useState<SourceLocations>();
  useEffect(() => {
    setLocations(undefined);
    if (!attempt.source_assessment) return;
    const cancel = new AbortController();
    void readBuildingResult<SourceLocations>(`reports/${encodeURIComponent(attempt.incident_id)}`, cancel.signal)
      .then((value) => {
        if (cancel.signal.aborted || !value || value.run.incident_id !== attempt.incident_id) return;
        const scene = readScene(JSON.stringify(value.scene));
        if (attempt.building_id && scene.building_id !== attempt.building_id) return;
        setLocations({ ...value, scene });
      }).catch(() => { /* Preserve the assessment and explicitly unavailable location labels. */ });
    return () => cancel.abort();
  }, [attempt.incident_id, attempt.execution_id, attempt.building_id, Boolean(attempt.source_assessment)]);
  if (attempt.source_assessment_reason === "safety_indicator_independent_of_hvac_source_search") return <section aria-label="Source assessment">
    <h4>Source assessment</h4><p><strong>Safety indicator reported</strong></p>
    <p>The smoke indication requires the safety response independently of HVAC source identification. It does not identify an ignition source.</p>
  </section>;
  if (attempt.source_assessment) return <SystemSourceEstimate assessment={attempt.source_assessment} locations={locations} />;
  const reason = attempt.source_assessment_reason;
  return <section aria-label="Source assessment">
    <h4>Source assessment</h4>
    <p><strong>{reason && failedReasons[reason] ? "Source search failed" : reason ? "Source search unavailable" : "No source result saved"}</strong></p>
    <p>{reason ? unavailableReasons[reason] ?? failedReasons[reason] ?? "The saved result does not provide a recognized reason why the source search was unavailable."
      : "This record does not establish whether the source search ran."}</p>
  </section>;
}
