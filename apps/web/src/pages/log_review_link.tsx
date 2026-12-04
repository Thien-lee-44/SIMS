import { useEffect, useState } from "react";
import { pageUrl, type RecordLocation } from "./navigation";
import { readBuildingResult, type OperatorLog } from "./operator_api";
import type { AnalysisAttempt } from "../buildings/runs/simulation";

type Incident = { incident_id: string; building_run_id: string };
export function LogReviewLink({ log }: { log: OperatorLog }) {
  const [destination, setDestination] = useState<RecordLocation>();
  const [message, setMessage] = useState("Checking saved analyses…");
  useEffect(() => {
    const cancel = new AbortController();
    setDestination(undefined);
    if (!log.run_id && !log.incident_id) {
      setMessage("This event has no saved run or incident link.");
      return () => cancel.abort();
    }
    const query = new URLSearchParams({ analysed_only: "true", limit: "2" });
    if (log.run_id) query.set("run_id", log.run_id);
    if (log.incident_id) query.set("incident_id", log.incident_id);
    void (async () => {
      const result = await readBuildingResult<{ items: Incident[]; has_more: boolean }>("incidents?" + query, cancel.signal);
      if (cancel.signal.aborted) return;
      if (!result?.items.length) { setMessage("No saved building analysis is available for this event."); return; }
      if (result.items.length > 1 || result.has_more) {
        setDestination({ run: log.run_id, incident: log.incident_id }); setMessage(""); return;
      }
      const incident = result.items[0].incident_id;
      const saved = await readBuildingResult<{ attempts: AnalysisAttempt[] }>("analysis/" + encodeURIComponent(incident), cancel.signal);
      if (cancel.signal.aborted) return;
      if (!saved?.attempts.length) { setMessage("No readable analysis is saved for this incident."); return; }
      const exact = log.sims_trace_id ? saved.attempts.find((attempt) => attempt.trace_id === log.sims_trace_id) : undefined;
      setDestination({ run: log.run_id, incident, execution: exact?.execution_id });
      setMessage("");
    })().catch(() => {
      if (!cancel.signal.aborted) setMessage("The saved analysis is unavailable. The event details remain available here.");
    });
    return () => cancel.abort();
  }, [log.run_id, log.incident_id, log.sims_trace_id]);
  return destination ? <a className="site-button secondary" href={pageUrl("admin", destination)} data-page="admin">
    {destination.execution ? "Open this analysis ↗" : "View saved analyses ↗"}
  </a> : <p role="status">{message}</p>;
}
