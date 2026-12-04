import { displayReading } from "../../pages/display_reading";
import { vietnamTime } from "../../pages/display_time";
import { RecordDetails } from "../../pages/record_details";
import { showName, ShapeKind, type SceneObject } from "../map/scene_file";
import { objectInSpace } from "../map/view_options";
import type { RunReport } from "../runs/simulation";
export function sameRoomComparisons(report: RunReport, reports: readonly RunReport[], locations: ReadonlyMap<string, SceneObject>) {
  const reading = report.reading, target = locations.get(report.entity_id);
  if (!reading || !target) return [];
  const roomFor = (item: SceneObject) => [...locations.values()].filter((room) => room.shape.kind === ShapeKind.Space && objectInSpace(item, room));
  const rooms = roomFor(target);
  if (rooms.length !== 1) return [];
  return reports.filter((item) => {
    const other = locations.get(item.entity_id);
    return item.id !== report.id && item.simulation_second === report.simulation_second
      && item.reading && item.reading.point !== reading.point && item.reading.entity_id !== reading.entity_id
      && item.reading.quantity === reading.quantity && item.reading.unit === reading.unit
      && other && roomFor(other).length === 1 && objectInSpace(other, rooms[0]);
  });
}
export function readingText(report: RunReport): string {
  const reading = report.reading;
  if (!reading) return "";
  return displayReading(reading.value, reading.unit);
}
export function ReportDetails({ report, comparisons }: { report: RunReport; comparisons: readonly RunReport[] }) {
  return <RecordDetails className="report-chat-details">
    <h4>{report.origin === "operator" ? "Person report" : report.reading ? "Sensor report" : "System report"}</h4>
    <dl className="record-fields">
      <div><dt>Location</dt><dd>{showName(report.entity_id)}</dd></div>
      {report.reading && <div><dt>Reading</dt><dd>{readingText(report)}</dd></div>}
      <div><dt>{report.origin === "operator" ? "Reported" : report.reading ? "Collected" : "Recorded"}</dt><dd><time dateTime={report.observed_at}>{vietnamTime(report.observed_at)}</time></dd></div>
      <div><dt>Received at</dt><dd><time dateTime={report.received_at}>{vietnamTime(report.received_at)}</time></dd></div>
    </dl>
    {report.text && <><h4>Reported observation</h4><p className="response-text">{report.text}</p></>}
    {comparisons.length > 0 && report.reading && <><h4>Same-room comparison at the same simulation time</h4>
      <ul>{comparisons.map((other) => <li key={other.id}>
        {showName(report.entity_id)}: {readingText(report)}; {showName(other.entity_id)}: {readingText(other)}.
        {" Difference: "}{displayReading(report.reading!.value - other.reading!.value, report.reading!.unit, true)}.
        <div>Comparison report: <code>{other.id}</code></div>
      </li>)}</ul></>}
    <h4>Source record</h4><dl className="record-fields">
      <div><dt>Report ID</dt><dd><code>{report.id}</code></dd></div>
      {report.reading && <div><dt>Point ID</dt><dd><code>{report.reading.point}</code></dd></div>}
      <div><dt>Source</dt><dd>{showName(report.source)}</dd></div>
    </dl>
  </RecordDetails>;
}
