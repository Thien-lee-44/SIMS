import { useEffect, useId, useRef, useState, type FormEvent, type KeyboardEvent } from "react";

import { vietnamTime } from "../../pages/display_time";
import { ReportDetails, sameRoomComparisons } from "./report_details";
import { MapIcon } from "../map/map_icon";
import { TEMPERATURE_READING, type TelemetryReading } from "../runs/replay_file";
import { ShapeKind, showName, type SceneObject } from "../map/scene_file";
import {
  PEOPLE_REPORT_ORIGIN, REPORT_TEXT_LIMIT, SimulationRequestError, type PeopleReportInput,
  type RunReport, type SimulationRun,
} from "../runs/simulation";

const kelvinAtZeroCelsius = 273.15;
const valueText = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });
const changeText = new Intl.NumberFormat("en", { maximumFractionDigits: 3, useGrouping: false });
function findChanges(reports: readonly RunReport[]): ReadonlyMap<string, string> {
  const previousByPoint = new Map<string, RunReport>();
  const changes = new Map<string, string>();
  for (const report of [...reports].sort((a, b) => a.simulation_second - b.simulation_second)) {
    const reading = report.reading;
    if (reading?.quantity !== TEMPERATURE_READING) continue;
    const previous = previousByPoint.get(reading.point);
    const elapsed = report.simulation_second - (previous?.simulation_second ?? report.simulation_second);
    if (previous?.reading && previous.reading.entity_id === reading.entity_id && elapsed > 0) {
      const change = reading.value - previous.reading.value;
      const amount = changeText.format(Math.abs(change));
      changes.set(report.id, Number(amount) === 0
        ? "No change from the previous sample"
        : `${change > 0 ? "Up" : "Down"} ${amount} °C from the previous sample`);
    }
    previousByPoint.set(reading.point, report);
  }
  return changes;
}

function ReportReading({ reading }: { reading: TelemetryReading }) {
  const isTemperature = reading.quantity === TEMPERATURE_READING;
  return (
    <div className="report-chat-reading">
      <MapIcon name={isTemperature ? "temperature" : "air"} />
      <div>
        <span>{isTemperature ? "Temperature" : "Airflow"}</span>
        <strong>{valueText.format(isTemperature ? reading.value - kelvinAtZeroCelsius : reading.value)}
          {" "}{isTemperature ? "°C" : reading.unit}</strong>
      </div>
    </div>
  );
}

type PeopleReportDraft = Pick<PeopleReportInput, "floor_id" | "room_id" | "text">;
type SendReport = (report: PeopleReportDraft, requestId: string) => Promise<void>;
const ReportSection = { System: "system", People: "people" } as const;
type ReportSection = (typeof ReportSection)[keyof typeof ReportSection];
const REPORT_SECTIONS = [
  { id: ReportSection.System, title: "System reports" },
  { id: ReportSection.People, title: "People reports" },
] as const;

function SendPeopleReport({ objects, onSend, composerId }: {
  composerId: string;
  objects: readonly SceneObject[];
  onSend?: SendReport;
}) {
  const [floorId, setFloorId] = useState("");
  const [roomId, setRoomId] = useState("");
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const requestId = useRef<string | null>(null);
  const rooms = objects.filter((item) => item.shape.kind === ShapeKind.Space && item.object_kind === "room");
  const floors = objects.filter((item) => item.shape.kind === ShapeKind.Floor
    && rooms.some((room) => room.floor_id === item.floor_id));
  const roomsOnFloor = rooms.filter((item) => item.floor_id === floorId);
  const room = roomsOnFloor.find((item) => item.entity_id === roomId);

  async function send(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const description = text.trim();
    if (!onSend || sending || !room || !description || description.length > REPORT_TEXT_LIMIT) return;
    setSending(true);
    setMessage("");
    setError("");
    try {
      requestId.current ??= crypto.randomUUID();
      await onSend({ floor_id: room.floor_id, room_id: room.entity_id, text: description }, requestId.current);
      requestId.current = null;
      setText("");
      setMessage("Report sent.");
    } catch (problem) {
      setError(problem instanceof SimulationRequestError && problem.status < 500
        ? problem.message : "Could not confirm the report was sent. Check People reports before trying again.");
    } finally {
      setSending(false);
    }
  }

  return <form id={composerId} className="report-chat-form" aria-label="Send a report" onSubmit={(event) => void send(event)}>
    <fieldset disabled={!onSend || sending}>
      <legend>Send a report</legend>
      <div className="report-chat-location">
        <label>Floor
          <select required value={floorId} onChange={(event) => {
            requestId.current = null;
            setFloorId(event.currentTarget.value);
            setRoomId("");
          }}>
            <option value="">Choose a floor</option>
            {floors.map((floor) => <option key={floor.floor_id} value={floor.floor_id}>{showName(floor.floor_id)}</option>)}
          </select>
        </label>
        <label>Room
          <select required value={room?.entity_id ?? ""} disabled={!floorId}
            onChange={(event) => { requestId.current = null; setRoomId(event.currentTarget.value); }}>
            <option value="">Choose a room</option>
            {roomsOnFloor.map((item) => <option key={item.entity_id} value={item.entity_id}>{showName(item.entity_id)}</option>)}
          </select>
        </label>
      </div>
      <label>Description
        <textarea required maxLength={REPORT_TEXT_LIMIT} value={text} rows={2}
          onChange={(event) => {
            requestId.current = null;
            setText(event.currentTarget.value);
            setMessage("");
          }} />
      </label>
      <button type="submit" disabled={!room || !text.trim()}>{sending ? "Sending…" : "Send report"}</button>
    </fieldset>
    {!onSend && <p>Start a simulation to send a report.</p>}
    {message && <p role="status">{message}</p>}
    {error && <p role="alert">{error}</p>}
  </form>;
}

function ReportMessages({ reports, locations, onLocate, title, visible, selectedReportId, focusSelectedReport = true }: {
  reports: readonly RunReport[];
  locations: ReadonlyMap<string, SceneObject>;
  onLocate: (item: SceneObject, report?: RunReport) => void;
  title: string;
  visible: boolean; selectedReportId?: string; focusSelectedReport?: boolean; compactHeading?: boolean;
}) {
  const selectedCard = useRef<HTMLLIElement>(null);
  const list = useRef<HTMLOListElement>(null);
  const follow = useRef(true);
  const previousCount = useRef(0);
  const [unread, setUnread] = useState(0);
  useEffect(() => {
    const added = reports.length - previousCount.current;
    previousCount.current = reports.length;
    if (follow.current && visible && !selectedReportId) {
      list.current?.scrollTo({ top: list.current.scrollHeight });
    } else if (!follow.current && added > 0) {
      setUnread((count) => count + added);
    }
  }, [reports.length, visible, selectedReportId]);
  useEffect(() => {
    if (selectedReportId && visible) {
      follow.current = false;
      focusSelectedReport && selectedCard.current?.scrollIntoView({ block: "center", behavior: "instant" });
      focusSelectedReport && selectedCard.current?.focus({ preventScroll: true });
    }
  }, [selectedReportId, focusSelectedReport, visible]);
  const changes = findChanges(reports);
  return (
    <>
      {unread > 0 && <button type="button" className="report-chat-new" onClick={() => {
        follow.current = true;
        list.current?.scrollTo({ top: list.current.scrollHeight, behavior: "smooth" });
        setUnread(0);
      }}>{unread} new {unread === 1 ? "report" : "reports"} ↓</button>}
      {reports.length === 0 ? (
        <p className="report-chat-empty" role="status">No reports yet.</p>
      ) : (
        <ol ref={list} className="report-chat-list" aria-label={title} aria-live="polite"
          onScroll={(event) => {
            const node = event.currentTarget;
            follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < 40;
            if (follow.current) setUnread(0);
          }}>
          {reports.map((report) => {
            const location = locations.get(report.entity_id);
            const title = showName(report.entity_id);
            return (
              <li key={report.id} ref={selectedReportId === report.id ? selectedCard : undefined}
                tabIndex={selectedReportId === report.id ? -1 : undefined} className={selectedReportId === report.id ? "selected-record" : undefined} data-report-id={report.id}>
                <article className="report-chat-card" aria-label={title}>
                  <div className="report-chat-card-head">
                    <strong>{title}</strong>
                    <span>{report.illustration ? (report.origin === PEOPLE_REPORT_ORIGIN ? "Person report · illustration" : "Illustrated smoke indicator") : report.reading ? "Sensor reading"
                      : report.origin === PEOPLE_REPORT_ORIGIN ? "Report from a person" : "Exercise report"}</span>
                  </div>
                  {report.text && <p className="report-chat-text">{report.text}</p>}
                  {report.reading && <ReportReading reading={report.reading} />}
                  {changes.has(report.id) && <p className="report-chat-change">{changes.get(report.id)}</p>}
                  <p>{report.origin === PEOPLE_REPORT_ORIGIN ? "Reported" : report.reading ? "Collected" : "Recorded"}: {vietnamTime(report.observed_at)}</p>
                  <ReportDetails report={report} comparisons={sameRoomComparisons(report, reports, locations)} />
                  <footer className="report-chat-card-foot">
                    <span>Cause not confirmed by this report</span>
                    {location && <button type="button" aria-label={`Show ${title} on map`}
                      onClick={() => onLocate(location, report)}>Show on map</button>}
                    {!location && <span>No map location is registered for this report.</span>}
                  </footer>
                </article>
              </li>
            );
          })}
        </ol>
      )}
    </>
  );
}

export function IncidentReportChat({ run, objects, onLocate, onSendReport, visible, selectedReportId, focusSelectedReport = true, compactHeading = false }: {
  run?: SimulationRun;
  objects: readonly SceneObject[];
  onLocate: (item: SceneObject, report?: RunReport) => void;
  onSendReport?: SendReport;
  visible: boolean; selectedReportId?: string; focusSelectedReport?: boolean; compactHeading?: boolean;
}) {
  const groupId = useId();
  const composerId = useId();
  const [section, setSection] = useState<ReportSection>(ReportSection.System);
  const tabs = useRef<HTMLDivElement>(null);
  const reportsBySection: Record<ReportSection, RunReport[]> = {
    [ReportSection.System]: [], [ReportSection.People]: [],
  };
  for (const report of run?.reports ?? []) {
    const destination = report.origin === PEOPLE_REPORT_ORIGIN ? ReportSection.People : ReportSection.System;
    reportsBySection[destination].push(report);
  }
  const locations = new Map(objects.map((item) => [item.entity_id, item]));
  useEffect(() => {
    const report = run?.reports?.find((item) => item.id === selectedReportId);
    if (report) setSection(report.origin === PEOPLE_REPORT_ORIGIN ? ReportSection.People : ReportSection.System);
  }, [selectedReportId, run?.reports]);

  function moveTab(event: KeyboardEvent<HTMLDivElement>): void {
    let next: ReportSection;
    if (event.key === "Home") next = ReportSection.System;
    else if (event.key === "End") next = ReportSection.People;
    else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      next = section === ReportSection.System ? ReportSection.People : ReportSection.System;
    }
    else return;
    event.preventDefault();
    setSection(next);
    tabs.current?.querySelector<HTMLButtonElement>(`[data-report-section="${next}"]`)?.focus();
  }

  return <section className="report-chat" aria-label="Incident chat">
    <header className="report-chat-head">
      <div>
        {!compactHeading && <h2>Incident chat</h2>}
        {onSendReport && <button type="button" onClick={() => {
          setSection(ReportSection.People);
          requestAnimationFrame(() => {
            const input = document.getElementById(composerId)?.querySelector<HTMLElement>("select");
            input?.focus({ preventScroll: true });
            input?.scrollIntoView({ block: "center", behavior: "instant" });
          });
        }}>Send a report</button>}
      </div>
    </header>
    <div className="workspace-tabs report-chat-tabs" role="tablist" aria-label="Report sources"
      ref={tabs} onKeyDown={moveTab}>
      {REPORT_SECTIONS.map(({ id, title }) => <button type="button" role="tab" key={id}
        id={`${groupId}-${id}-tab`} aria-controls={`${groupId}-${id}`}
        aria-selected={section === id} tabIndex={section === id ? 0 : -1}
        data-report-section={id} onClick={() => setSection(id)}>
        {title} <span aria-hidden="true">{reportsBySection[id].length}</span>
      </button>)}
    </div>
    {REPORT_SECTIONS.map(({ id, title }) => <section key={id} id={`${groupId}-${id}`}
      className="report-chat-pane" role="tabpanel" aria-labelledby={`${groupId}-${id}-tab`}
      hidden={section !== id}>
      <ReportMessages reports={reportsBySection[id]} locations={locations} onLocate={onLocate}
        title={title} visible={visible && section === id} selectedReportId={selectedReportId} focusSelectedReport={focusSelectedReport} />
      {id === ReportSection.People && <SendPeopleReport composerId={composerId} objects={objects} onSend={onSendReport} />}
    </section>)}
  </section>;
}
