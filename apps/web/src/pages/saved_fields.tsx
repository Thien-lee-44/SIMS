import type { MeasurementGroup } from "../buildings/runs/simulation";
import { measurementText } from "./measurement_text";
import { displayReading } from "./display_reading";
import { vietnamTime } from "./display_time";
const labels: Record<string, string> = {
  accepted_recommendation: "Accepted recommendation", information_required: "Information required",
  human_handoff: "Human review required", policy_handoff: "Policy review required",
  recommend_action: "Recommend action", request_information: "Request information",
  completed: "Completed", failed: "Failed", started: "Started", accepted: "Accepted",
  uncertain: "Uncertain", rejected: "Rejected", evidence_refs: "Evidence sources",
  sop_refs: "Procedure sources", digital_twin_refs: "Building references",
};
export function savedLabel(value: string): string {
  return labels[value] ?? value.replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase());
}
export function hasSavedFields(value: unknown): boolean {
  return value != null && value !== "" && (Array.isArray(value) ? value.some(hasSavedFields)
    : typeof value === "object" ? Object.values(value).some(hasSavedFields) : true);
}
export function SavedFields({ value, labels = {}, measurements = [] }: { value: unknown; labels?: Readonly<Record<string, string>>; measurements?: readonly MeasurementGroup[] }) {
  if (!hasSavedFields(value)) return null;
  if (Array.isArray(value)) return <ul className="saved-field-list">{value.filter(hasSavedFields).map((item, index) =>
    <li key={index}><SavedFields labels={labels} measurements={measurements} value={item} /></li>)}</ul>;
  if (typeof value === "object" && value !== null) return <dl className="record-fields saved-fields">
    {Object.entries(value).filter(([key, item]) => !["simulation_second", "time_seconds", "simulated_observed_at"].includes(key) && !(key === "unit" && typeof (value as Record<string, unknown>).value === "number") && hasSavedFields(item)).map(([key, item]) =>
      <div key={key}><dt>{savedLabel(key)}</dt><dd><SavedFields labels={labels} measurements={measurements} value={key === "value" && typeof item === "number" && "unit" in value && typeof value.unit === "string" ? displayReading(item, value.unit) : typeof item === "string" && ["observed_at", "received_at", "collected_at"].includes(key) ? vietnamTime(item) : item} /></dd></div>)}</dl>;
  return <span className="saved-value">{typeof value === "boolean" ? value ? "Yes" : "No" : measurementText(String(value), [], measurements, labels)}</span>;
}
