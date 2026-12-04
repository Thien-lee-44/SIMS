import { displayReading } from "./display_reading";
import { vietnamTime } from "./display_time";
import { showName } from "../buildings/map/scene_file";
import { matchedSourceReference } from "../buildings/reports/source_assessment";
import type { SourceAssessment, SourceTimedReading, MeasurementGroup } from "../buildings/runs/simulation";

const collected = (time?: string) => vietnamTime(time) === "Time unavailable" ? "Collection time unavailable" : "Collected " + vietnamTime(time);
function reference(sample: MeasurementGroup["samples"][number]) {
  const values = new Set(sample.operating_references.map((item) => item.reference_value));
  return values.size === 1 ? sample.operating_references[0] : undefined;
}
/** A supplemental comparison stays separate from the model's cited evidence. */
export function recordedSourceReference(group: MeasurementGroup, sample: MeasurementGroup["samples"][number], assessment?: SourceAssessment): SourceTimedReading | undefined {
  if (!assessment?.reference_run_id || !sample.collected_at) return undefined;
  const collected = Date.parse(sample.collected_at);
  if (!Number.isFinite(collected)) return undefined;
  const matches = (assessment.assessment_readings ?? []).filter((item) =>
    item.simulation_second === sample.simulation_second && Date.parse(item.received_at) === collected
    && item.reading.point === group.point && item.reading.entity_id === group.entity_id
    && item.reading.kind === group.quantity && item.reading.unit === group.unit
    && item.reading.value === sample.reported_value);
  if (matches.length !== 1) return undefined;
  return matchedSourceReference(matches[0], { ...assessment, reference_readings: assessment.assessment_reference_readings });
}

export function MeasurementFindings({ groups, labels = {} }: { groups: readonly MeasurementGroup[]; labels?: Readonly<Record<string, string>> }) {
  const changed = groups.filter((group) => group.samples.some((sample) => {
    const other = reference(sample); return other && sample.reported_value !== other.reference_value;
  }));
  const compared = groups.filter((group) => group.samples.some(reference));
  return <div className="measurement-findings">
    {changed.map((group) => {
      const samples = group.samples.filter((sample) => reference(sample));
      const different = samples.filter((sample) => sample.reported_value !== reference(sample)!.reference_value);
      const largest = different.reduce((a, b) => Math.abs(b.reported_value - reference(b)!.reference_value) > Math.abs(a.reported_value - reference(a)!.reference_value) ? b : a);
      const other = reference(largest)!;
      const last = samples.reduce((a, b) => Date.parse(b.collected_at ?? "") > Date.parse(a.collected_at ?? "") ? b : a);
      return <p key={group.point}><strong>{(labels[group.room_id] ?? showName(group.room_id))} · {(labels[group.entity_id] ?? showName(group.entity_id))}</strong><br />
        {different.length} of {samples.length} cited samples differ from the operating reference.
        {" Largest difference: "}{displayReading(largest.reported_value - other.reference_value, group.unit, true)}
        {" ("}{displayReading(largest.reported_value, group.unit)}{" compared with "}{displayReading(other.reference_value, group.unit)}{"). "}
        {collected(largest.collected_at)}.
        {last !== largest && <> Latest cited difference: {displayReading(last.reported_value - reference(last)!.reference_value, group.unit, true)}; {collected(last.collected_at)}.</>}
      </p>;
    })}
    {compared.length > changed.length && <p>{compared.length - changed.length}{changed.length ? " other" : ""} measured {compared.length - changed.length === 1 ? "channel matches" : "channels match"} the supplied operating references at the cited samples.</p>}
    {groups.filter((group) => !group.samples.some(reference)).map((group) => {
      const latest = group.samples.reduce((a, b) => Date.parse(b.collected_at ?? "") > Date.parse(a.collected_at ?? "") ? b : a);
      return <p key={group.point}><strong>{labels[group.room_id] ?? showName(group.room_id)} · {labels[group.entity_id] ?? showName(group.entity_id)}</strong><br />
        {displayReading(latest.reported_value, group.unit)} · {collected(latest.collected_at)}.
        {" The model did not cite an operating-reference comparison."}</p>;
    })}
  </div>;
}
function modelExpectation(sample: MeasurementGroup["samples"][number]): number | undefined {
  const values = new Set((sample.model_expectations ?? []).map((item) => item.expected_value));
  return values.size === 1 ? [...values][0] : undefined;
}

export function measurementChangeSummary(groups: readonly MeasurementGroup[], leadingReferences: readonly unknown[]): string | null {
  const ids = new Set(leadingReferences.flatMap((ref) => typeof ref === "string" ? [ref]
    : ref && typeof ref === "object" && "evidence_id" in ref && typeof ref.evidence_id === "string" ? [ref.evidence_id] : []));
  const lead = [...ids].map((id) => groups.find((group) => group.samples.some((sample) => sample.evidence_id === id))).find(Boolean);
  if (!lead) return null;
  const selected = groups.filter((group) => group.quantity === lead.quantity && group.unit === lead.unit);
  const endpoints = selected.flatMap((group) => {
    const samples = [...group.samples].sort((a, b) => Date.parse(a.collected_at ?? "") - Date.parse(b.collected_at ?? ""));
    if (samples.length < 2 || samples.some((sample) => vietnamTime(sample.collected_at) === "Time unavailable")) return [];
    const first = samples[0], last = samples[samples.length - 1];
    if (Date.parse(first.collected_at!) >= Date.parse(last.collected_at!)) return [];
    return [{ first: first.collected_at!, last: last.collected_at!, difference: last.reported_value - first.reported_value }];
  });
  if (!endpoints.length || new Set(endpoints.map((row) => Date.parse(row.first))).size !== 1
    || new Set(endpoints.map((row) => Date.parse(row.last))).size !== 1) return null;
  const low = Math.min(...endpoints.map((row) => row.difference)), high = Math.max(...endpoints.map((row) => row.difference));
  const range = low === high ? displayReading(low, lead.unit, true) : displayReading(low, lead.unit, true) + " to " + displayReading(high, lead.unit, true);
  return (lead.basis === "simulated_zone_mass_balance" ? "Estimated " : "Measured ") + showName(lead.quantity).toLowerCase() + " change: " + range
    + " across " + endpoints.length + " cited " + (endpoints.length === 1 ? "channel" : "channels")
    + ", from " + vietnamTime(endpoints[0].first) + " to " + vietnamTime(endpoints[0].last) + ".";
}

export function airflowIntervalChange(group: MeasurementGroup): string | null {
  if (group.quantity !== "airflow" || group.samples.length < 2) return null;
  const samples = [...group.samples].sort((a, b) => Date.parse(a.collected_at ?? "") - Date.parse(b.collected_at ?? ""));
  if (samples.some((sample) => !Number.isFinite(sample.reported_value) || !Number.isFinite(Date.parse(sample.collected_at ?? "")))) return null;
  const first = samples[0], last = samples[samples.length - 1];
  if (Date.parse(first.collected_at!) >= Date.parse(last.collected_at!)) return null;
  const difference = last.reported_value - first.reported_value;
  const percent = first.reported_value !== 0 ? difference / Math.abs(first.reported_value) * 100 : undefined;
  const percentage = percent === undefined ? "" : "; " + (percent > 0 ? "+" : "")
    + new Intl.NumberFormat("en", { maximumFractionDigits: 1 }).format(percent) + "%";
  return "Change over the displayed interval: " + displayReading(first.reported_value, group.unit) + " to "
    + displayReading(last.reported_value, group.unit) + " (" + displayReading(difference, group.unit, true) + percentage + ").";
}

export function matchingAirflowSummary(groups: readonly MeasurementGroup[]): string | null {
  const flows = groups.filter((group) => group.quantity === "airflow");
  if (!flows.length || !flows.some((group) => airflowIntervalChange(group) && new Set(group.samples.map((sample) => sample.reported_value)).size > 1)) return null;
  if (!flows.every((group) => group.samples.every((sample) => modelExpectation(sample) === sample.reported_value))) return null;
  return "Airflow changed over the displayed interval, while each cited airflow reading matched its model expectation at the same collection time.";
}

function MeasurementTables({ groups, labels = {}, sourceAssessment }: { groups: readonly MeasurementGroup[]; labels?: Readonly<Record<string, string>>; sourceAssessment?: SourceAssessment }) {
  return <>{groups.map((group) => {
    const forecasts = group.samples.some((sample) => modelExpectation(sample) !== undefined);
    const independent = group.samples.some((sample) => reference(sample) || recordedSourceReference(group, sample, sourceAssessment));
    return <section key={group.point}>
      <h5>{(labels[group.room_id] ?? showName(group.room_id))} · {(labels[group.entity_id] ?? showName(group.entity_id))}</h5>
      {airflowIntervalChange(group) && <p>{airflowIntervalChange(group)}</p>}
      <div className="table-frame"><table className="site-table"><thead><tr><th>Collected</th><th>{group.basis === "simulated_zone_mass_balance" ? "Estimated CO" : "Measured"}</th>
        {independent && <><th>Measured operating reference</th><th>Measured − reference</th></>}
        {forecasts && <><th>Model expectation</th><th>Measured − model (same time)</th></>}
      </tr></thead><tbody>{group.samples.map((sample) => {
        const other = reference(sample); const recorded = other ? undefined : recordedSourceReference(group, sample, sourceAssessment);
        const referenceValue = other?.reference_value ?? recorded?.reading.value; const expected = modelExpectation(sample);
        return <tr key={sample.evidence_id + ":" + sample.collected_at}>
          <td>{vietnamTime(sample.collected_at) === "Time unavailable" ? "Collection time unavailable" : vietnamTime(sample.collected_at)}</td>
          <td>{displayReading(sample.reported_value, group.unit)}</td>
          {independent && <><td>{referenceValue !== undefined ? displayReading(referenceValue, group.unit) : "Not available"}
            {recorded && <small className="measurement-reference-origin">Recorded source comparison · not cited by model</small>}</td>
            <td>{referenceValue !== undefined ? displayReading(sample.reported_value - referenceValue, group.unit, true) : "Not available"}</td></>}
          {forecasts && <><td>{expected !== undefined ? displayReading(expected, group.unit) : "Not available"}</td>
            <td>{expected !== undefined ? displayReading(sample.reported_value - expected, group.unit, true) : "Not available"}</td></>}
        </tr>;
      })}</tbody></table></div>
    </section>;
  })}</>;
}


export function MeasurementEvidence({ groups, labels = {}, sourceAssessment, leadingReferences = [] }: { groups: readonly MeasurementGroup[]; labels?: Readonly<Record<string, string>>; sourceAssessment?: SourceAssessment; leadingReferences?: readonly unknown[] }) {
  // Follow the model's leading cited finding, never an invented cross-unit severity threshold.
  const leadingIds = new Set(leadingReferences.flatMap((ref) =>
    typeof ref === "string" ? [ref] : ref && typeof ref === "object" && "evidence_id" in ref && typeof ref.evidence_id === "string" ? [ref.evidence_id] : []));
  const leadingGroup = [...leadingIds].map((id) => groups.find((group) =>
    group.samples.some((sample) => sample.evidence_id === id))).find(Boolean);
  const leadingQuantities = new Set(leadingGroup ? [leadingGroup.quantity] : []);
  const differs = (group: MeasurementGroup) => group.samples.some((sample) => {
    const other = reference(sample);
    return other && sample.reported_value !== other.reference_value;
  });
  const changed = groups.filter((group) => leadingQuantities.size
    ? leadingQuantities.has(group.quantity) : differs(group) || !group.samples.some(reference));
  const other = groups.filter((group) => !changed.includes(group));
  const hasForecast = groups.some((group) => group.samples.some((sample) => modelExpectation(sample) !== undefined));
  return <div className="measurement-evidence">
    {hasForecast && <p>Model expectations are forecasts, not independently measured healthy references.</p>}
    <MeasurementTables groups={changed} labels={labels} sourceAssessment={sourceAssessment} />
    {other.length > 0 && <details><summary>Other readings checked · {other.length} channels</summary>
      <MeasurementTables groups={other} labels={labels} sourceAssessment={sourceAssessment} />
    </details>}
  </div>;
}
