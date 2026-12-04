import { vietnamTime } from "./display_time";
import { revealRecord, returnToRecord } from "./record_details";
import { useEffect, useRef, useState } from "react";
import { logMinutes, readRecordLocation } from "./navigation";
import { LogReviewLink } from "./log_review_link";
import { readOperator, type OperatorLog } from "./operator_api";

const DEFAULT_LOG_MINUTES = "1440";

function LogLevel({ level }: { level: string }) {
  return <span className="status-chip log-level" data-level={level}>{level}</span>;
}

const logTime = vietnamTime;

export function LogsPage({ locationSearch }: { locationSearch: string }) {
  const linked = readRecordLocation(locationSearch);
  const linkedRow = useRef<HTMLTableRowElement>(null);
  const [pinned, setPinned] = useState<OperatorLog>();
  const eventDetail = useRef<HTMLElement>(null);
  const eventList = useRef<HTMLDivElement>(null);
  const filteredList = useRef(false);
  const [followLinkedEvent, setFollowLinkedEvent] = useState(true);
  const [linkMessage, setLinkMessage] = useState("");
  const [level, setLevel] = useState(linked.run || linked.event ? "DEBUG" : "INFO");
  const [component, setComponent] = useState("");
  const [run, setRun] = useState(linked.run ?? "");
  const [incident, setIncident] = useState(linked.incident ?? "");
  const [minutes, setMinutes] = useState(logMinutes(linked.at));
  const [items, setItems] = useState<OperatorLog[]>([]);
  const [selected, setSelected] = useState<string>();
  const [offset, setOffset] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [error, setError] = useState("");

  useEffect(() => {
    const cancel = new AbortController();
    setItems([]); setSelected(undefined); setState("loading");
    const timer = window.setTimeout(() => {
      setState("loading");
      const query = new URLSearchParams({ minutes, limit: "100", level, offset: String(offset) });
      if (component.trim()) query.set("component", component.trim());
      if (run.trim()) query.set("run_id", run.trim());
      if (incident.trim()) query.set("incident_id", incident.trim());
      void readOperator<{ items: OperatorLog[]; has_more: boolean }>(`logs?${query}`, cancel.signal)
        .then((result) => { if (cancel.signal.aborted) return; setItems(result.items); setHasMore(result.has_more); setState("ready"); setError("");
          if (filteredList.current) { filteredList.current = false; requestAnimationFrame(() => revealRecord(eventList.current)); } })
        .catch((cause: unknown) => {
          if (cancel.signal.aborted) return;
          setItems([]); setState("error"); setError(cause instanceof Error ? cause.message : "Logs could not be read.");
        });
    }, 250);
    return () => { window.clearTimeout(timer); cancel.abort(); };
  }, [level, component, run, incident, minutes, offset]);

  useEffect(() => {
    const cancel = new AbortController();
    setPinned(undefined); setLinkMessage("");
    if (!linked.event || !followLinkedEvent) return () => cancel.abort();
    const query = new URLSearchParams({ minutes, level, limit: "1", event_id: linked.event });
    if (run.trim()) query.set("run_id", run.trim());
    if (incident.trim()) query.set("incident_id", incident.trim());
    if (component.trim()) query.set("component", component.trim());
    void readOperator<{ items: OperatorLog[] }>("logs?" + query, cancel.signal).then((result) => {
      if (cancel.signal.aborted) return;
      const event = result.items.find((item) => item.event_id === linked.event);
      setPinned(event); setSelected(event?.event_id);
      if (!event) setLinkMessage("The linked event is unavailable in this time range and filter.");
    }).catch((cause: unknown) => {
      if (!cancel.signal.aborted) setLinkMessage(cause instanceof Error ? cause.message : "The linked event could not be read.");
    });
    return () => cancel.abort();
  }, [linked.event, followLinkedEvent, minutes, level, run, incident, component]);
  const visibleItems = pinned && !items.some((item) => item.event_id === pinned.event_id) ? [pinned, ...items] : items;
  const active = visibleItems.find((item) => item.event_id === selected);
  useEffect(() => { if (active) revealRecord(eventDetail.current); }, [active?.event_id]);
  function reset() { setFollowLinkedEvent(false); setLevel("INFO"); setComponent(""); setRun(""); setIncident(""); setMinutes(DEFAULT_LOG_MINUTES); setOffset(0); setSelected(undefined); }

  return <main className="site-page console-page">
    <div className="console-heading"><div><h1>System logs</h1></div></div>
    <section className="filter-panel" aria-label="Log filters">
      <label>Time range<select value={minutes} onChange={(event) => { setMinutes(event.target.value); setOffset(0); }}>{!["5", "60", "1440", "20160", "43200"].includes(minutes) && <option value={minutes}>Last {minutes} minutes · linked event</option>}<option value="5">Last 5 minutes</option><option value="60">Last hour</option><option value="1440">Last day</option><option value="20160">Last 14 days</option><option value="43200">Last 30 days</option></select></label>
      <label>Minimum level<select value={level} onChange={(event) => { setLevel(event.target.value); setOffset(0); }}>{["DEBUG", "INFO", "WARNING", "ERROR"].map((value) => <option key={value}>{value}</option>)}</select></label>
      <label>Component<input type="search" value={component} placeholder="Exact component" onChange={(event) => { setComponent(event.target.value); setOffset(0); }} /></label>
      <label>Run ID<input type="search" value={run} placeholder="Exact run ID" onChange={(event) => { setRun(event.target.value); setOffset(0); }} /></label>
      <label>Incident ID<input type="search" value={incident} placeholder="Exact incident ID" onChange={(event) => { setIncident(event.target.value); setOffset(0); }} /></label>
      <button className="site-button secondary" type="button" onClick={reset}>Clear filters</button>
    </section>
    <div className="results-heading"><h2 id="log-events-heading">Events</h2><p role="status">{state === "loading" ? "Loading…" : state === "error" ? error : `${items.length} events · page ${Math.floor(offset / 100) + 1}`}</p></div>
    {linkMessage && <p role="status">{linkMessage}</p>}
    {pinned && !items.some((item) => item.event_id === pinned.event_id) && <p>The selected event is shown above this page of run events.</p>}
    {state === "error" ? <div className="empty-state"><h3>Logs unavailable</h3><p>{error}</p></div> : <div className={active ? "log-layout has-detail" : "log-layout"}>
      <div ref={eventList} tabIndex={-1} aria-label="Log events" className="table-frame"><table className="site-table" aria-labelledby="log-events-heading"><thead><tr><th scope="col">Time</th><th scope="col">Level</th><th scope="col" className="optional-column">Component</th><th scope="col">Event</th><th scope="col" className="optional-column">Result</th></tr></thead><tbody>
        {visibleItems.map((item) => <tr id={"event-row-" + item.event_id} key={item.event_id} ref={item.event_id === selected ? linkedRow : undefined} tabIndex={-1} aria-current={item.event_id === selected ? true : undefined} className={active?.event_id === item.event_id ? "selected-row" : ""}><td><time dateTime={item.logged_at}>{logTime(item.logged_at)}</time></td><td><LogLevel level={item.severity_text} /></td><td className="optional-column"><code>{item.component}</code></td><td><button className="table-link" type="button" aria-expanded={active?.event_id === item.event_id} aria-controls="log-detail" onClick={() => setSelected(active?.event_id === item.event_id ? undefined : item.event_id)}>{item.event_name}</button><span className="table-meta">{item.run_id ?? "No run ID"}</span></td><td className="optional-column">{item.outcome ?? "—"}</td></tr>)}
      </tbody></table>{state === "ready" && visibleItems.length === 0 && <div className="empty-state"><h3>No events found</h3><p>Try a wider time range or clear the filters.</p></div>}</div>
      {active && <aside ref={eventDetail} tabIndex={-1} id="log-detail" className="detail-panel" aria-label="Event details"><div className="detail-heading"><h2>Event details</h2><button className="text-button" type="button" onClick={() => { const id = active.event_id; setSelected(undefined); returnToRecord("event-row-" + id); }}>← Back to event</button></div><LogLevel level={active.severity_text} /><h3>{active.event_name}</h3><dl className="record-fields">{[
        ["Time", logTime(active.logged_at)], ["Component", active.component], ["Stage", active.stage], ["Run ID", active.run_id], ["Incident ID", active.incident_id], ["Trace ID", active.sims_trace_id], ["Result", active.outcome], ["Duration", active.duration_ms === undefined ? undefined : `${active.duration_ms} ms`], ["Error code", active.error_code],
      ].filter((item): item is [string, string] => item[1] !== undefined).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl><div className="log-related">
        {active.run_id && active.run_id !== run.trim() && <button className="site-button secondary" type="button"
          onClick={() => { filteredList.current = true; setFollowLinkedEvent(false); setPinned(undefined);
            setSelected(undefined); setRun(active.run_id!); setIncident(""); setOffset(0); }}>
          Filter logs to this run</button>}
        <LogReviewLink key={active.event_id} log={active} />
      </div></aside>}
    </div>}
    {state === "ready" && <div className="operator-paging"><button className="site-button secondary" type="button" disabled={offset === 0} onClick={() => { setOffset(Math.max(0, offset - 100)); setSelected(undefined); }}>Previous</button><button className="site-button secondary" type="button" disabled={!hasMore} onClick={() => { setOffset(offset + 100); setSelected(undefined); }}>Next</button></div>}
  </main>;
}
