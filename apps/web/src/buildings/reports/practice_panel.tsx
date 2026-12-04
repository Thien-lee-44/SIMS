import { displayReading } from "../../pages/display_reading";
import { roomReadings, SMOKE_DETECTED, type PracticeEvent, type PracticeScene, type PracticeState, type ShownPracticeReport } from "./practice_model";
import type { TelemetryFrame } from "../runs/replay_file";
import { showName, type SceneObject } from "../map/scene_file";

export type LightSetting = { on: boolean; second: number };

const numberText = new Intl.NumberFormat("en", { maximumFractionDigits: 1 });
const defaultLight: LightSetting = { on: true, second: 0 };

function reportText({ event, title }: ShownPracticeReport): string {
  return title ?? event.evidence_input.payload.text ?? showName(event.evidence_input.payload.state);
}

function reportTime(event: PracticeEvent): string {
  const observed = event.evidence_input.observed_offset_ms;
  const received = event.received_offset_ms;
  return observed === received ? `${received / 1000} s` : `Observed ${observed / 1000} s · received ${received / 1000} s`;
}

function sourceText({ event, sourceName }: ShownPracticeReport): string {
  return sourceName ?? showName(event.evidence_input.source_id);
}

export function PracticeControls({ scene, state, reports, onChoose, onNext, onReset, onLocate }: {
  scene: PracticeScene;
  state: PracticeState;
  reports: ShownPracticeReport[];
  onChoose: (id: string) => void;
  onNext: () => void;
  onReset: () => void;
  onLocate: (id: string) => void;
}) {
  const active = scene.cases.find(({ id }) => id === state.caseId);
  const count = reports.length;
  return (
    <section className="replay practice-controls" aria-label="SIMS practice">
      <div className="replay-heading">
        <label className="run-choice">Practice preview
          <select value={state.caseId} onChange={(event) => onChoose(event.currentTarget.value)}>
            {scene.cases.map(({ id, title }) => <option key={id} value={id}>{title}</option>)}
          </select>
        </label>
        <div className="practice-actions">
          <button type="button" disabled={!active || count >= active.reports.length}
            onClick={(event) => { if (event.detail <= 1) onNext(); }}>
            {count ? "Show next report" : "Start practice"}
          </button>
          {count > 0 && <button type="button" onClick={onReset}>Reset practice</button>}
        </div>
      </div>
      {reports.length > 0 && (
        <ol className="practice-reports" aria-label="Practice reports" aria-live="polite">
          {reports.map((report) => (
            <li key={report.event.event_id}>
              <strong>{reportText(report)}</strong>
              <span> · {sourceText(report)} · {reportTime(report.event)}</span>
              <button type="button" onClick={() => onLocate(report.objectId)}>{showName(report.objectId)}</button>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

export function PracticeDetails({ scene, item, frame, recorded, lights, alarms, reports, onLight }: {
  scene: PracticeScene;
  item: SceneObject;
  frame: TelemetryFrame | undefined;
  recorded: boolean;
  lights: ReadonlyMap<string, LightSetting>;
  alarms: ReadonlySet<string>;
  reports: ShownPracticeReport[];
  onLight: (space: string) => void;
}) {
  const id = item.entity_id;
  const device = scene.devices.get(id);
  const isPanel = id === scene.alarmPanel;
  const objectReports = reports.filter(({ event: { evidence_input: evidence } }) => isPanel
    ? evidence.payload.signal === SMOKE_DETECTED : evidence.entity_refs.includes(id));
  const lastReport = objectReports.at(-1)?.event;
  const reportedAreas = isPanel
    ? [...new Set(objectReports.map(({ event }) => event.evidence_input.entity_refs[0]))] : [];
  const readingIds = new Set(objectReports.flatMap((report) => report.readingIds ?? []).filter((point) => point !== id));
  const measurements = frame?.readings.filter((reading) => readingIds.has(reading.entity_id)) ?? [];
  const room = scene.rooms.get(device?.space ?? id);
  const lamp = lights.get(room?.space ?? "") ?? defaultLight;
  const readings = room && roomReadings(room, frame, lamp.on);
  const isDetector = device?.kind === "smoke_detector";

  return (
    <>
      {(isDetector || isPanel || alarms.has(id) || objectReports.length > 0) && (
        <section className="object-readings practice-details" aria-label="Practice reports for this object">
          <h3>SIMS practice</h3>
          {(isDetector || isPanel || alarms.has(id)) && (
            <div className={alarms.has(id) ? "reading alarm-reading" : "reading"}>
              <strong>{alarms.has(id) ? (isPanel ? "Practice alarm active" : "Smoke reported")
                : isPanel ? "Panel clear" : "Detector clear"}</strong>
              <span>{isPanel && "Panel in "}{device ? showName(device.space) : showName(id)}</span>
              {reportedAreas.map((area) => <span key={area}>Smoke reported in {showName(area)}</span>)}
              {lastReport && <span>Report at {lastReport.received_offset_ms / 1000} s</span>}
            </div>
          )}
          {objectReports.filter(({ event }) => event.evidence_input.payload.signal !== SMOKE_DETECTED).map((report) => {
            const { event } = report;
            const { payload } = event.evidence_input;
            return (
              <div className="reading" key={event.event_id}>
                <strong>{reportText(report)}</strong>
                {payload.value_c !== undefined && <span>{payload.value_c} °C</span>}
                {payload.text && <span>{payload.text}</span>}
                <span>{sourceText(report)} · {reportTime(event)}</span>
              </div>
            );
          })}
        </section>
      )}
      {readingIds.size > 0 && (
        <section className="object-readings" aria-label="BOPTEST readings for this report">
          <h3>{recorded ? "Recorded BOPTEST" : "BOPTEST readings"}</h3>
          {measurements.map((reading) => (
            <div className="reading" key={reading.point}>
              <span>{showName(reading.entity_id)}</span>
              <strong>{displayReading(reading.value, reading.unit)}</strong>
              <span>{showName(reading.quantity)}</span>
              <code>{reading.point}</code>
            </div>
          ))}
          {measurements.length === 0 && <p className="quiet">No BOPTEST readings.</p>}
        </section>
      )}
      {room && readings && (
        <section className="object-readings" aria-label="Room conditions">
          <h3>Room conditions <small>{showName(room.space)}</small></h3>
          <div className="reading">
            <span>Temperature</span>
            <strong>{numberText.format(readings.temperature)} °C</strong>
            <span>{readings.measured === undefined ? "Manually entered at 0 s"
              : `${recorded ? "Recorded BOPTEST" : "BOPTEST"} · ${readings.measured} s`}</span>
          </div>
          <div className="reading">
            <span>Relative humidity</span>
            <strong>{numberText.format(readings.humidity)} %</strong>
            <span>Room estimate · dew point set to {room.dewPoint} °C
              {readings.measured === undefined ? " · 0 s" : ` · temperature at ${readings.measured} s`}</span>
          </div>
          <div className="reading">
            <span>Light level</span>
            <strong>{numberText.format(readings.light)} lx</strong>
            <span>Room light estimate · {lamp.second} s · lamp {lamp.on ? "on" : "off"}</span>
          </div>
          <div className="practice-actions">
            <button type="button" onClick={() => onLight(room.space)}>Turn room light {lamp.on ? "off" : "on"}</button>
          </div>
        </section>
      )}
    </>
  );
}
