import { SavedFields, savedLabel } from "./saved_fields";
import { revealRecord, returnToRecord } from "./record_details";
import { useEffect, useRef, useState } from "react";

import type { AnalysisAttempt } from "../buildings/runs/simulation";
import { ModelResponse } from "../buildings/runs/run_controls";
import { pageUrl, type RecordLocation } from "./navigation";
import { readBuildingResult } from "./operator_api";
import { SavedIncidentPicker } from "./saved_incidents";

type BuildingAnalysis = AnalysisAttempt & {
  trace_id: string;
  started_from_state: number; last_saved_state: number; roles_started: number;
  model_calls: number;
  answer: Record<string, unknown> | null; problems: Record<string, unknown>[];
};

export function BuildingAnalysisReview({ location }: { location: RecordLocation }) {
  const detail = useRef<HTMLElement>(null);
  const [source, setSource] = useState<"loading" | "ready" | "error">("loading");
  const [requestedIncident, setRequestedIncident] = useState("");
  const [incidentId, setIncidentId] = useState<string | null>(null);
  const [attempts, setAttempts] = useState<BuildingAnalysis[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [error, setError] = useState("");
  const [openedRow, setOpenedRow] = useState("");

  useEffect(() => {
    const cancel = new AbortController();
    setAttempts([]); setSelectedId(""); setError("");
    setIncidentId(requestedIncident || null);
    if (!requestedIncident) { setSource("ready"); return () => cancel.abort(); }
    setSource("loading");
    void readBuildingResult<{ attempts: BuildingAnalysis[] }>(
      "analysis/" + encodeURIComponent(requestedIncident), cancel.signal,
    ).then((result) => {
      if (cancel.signal.aborted) return;
      if (!result) { setSource("error"); setError("The saved analyses for this incident were not found."); return; }
      setAttempts(result.attempts); setSource("ready");
    }).catch((cause: unknown) => {
      if (cancel.signal.aborted) return;
      setSource("error"); setError(cause instanceof Error ? cause.message : "Building analyses could not be read.");
    });
    return () => cancel.abort();
  }, [requestedIncident]);

  const selected = attempts.find((attempt) => attempt.execution_id === (selectedId || location.execution))
    ?? (!location.execution ? attempts.at(-1) : undefined);
  useEffect(() => {
    if (selected) revealRecord(detail.current);
  }, [selected, location.execution, location.incident]);
  return <section className="building-analysis-review" aria-label="Saved building analyses">
    <div className="results-heading"><h2>Building analyses</h2><a href={pageUrl("building", selected ? { incident: selected.incident_id, execution: selected.execution_id } : {})} data-page="building">{selected ? "Open selected analysis ↗" : "Open Building ↗"}</a></div>
    {location.run && <p>Saved analyses for run <code>{location.run}</code>.</p>}
    <SavedIncidentPicker selectedId={requestedIncident} onSelect={setRequestedIncident} analysedOnly
      linkedRunId={location.run} linkedIncidentId={location.incident} onOpen={(_id, rowId) => setOpenedRow(rowId)} />
    {source === "loading" ? <p role="status">Loading building analyses…</p>
      : source === "error" ? <p role="alert">{error}</p>
        : incidentId === null ? <p>Select a saved incident above.</p>
          : <><p className="table-meta">Selected incident: <code>{incidentId}</code>.</p>
            {location.execution && source === "ready" && !selected && <p role="status">The linked analysis is not available for this incident. Select a saved analysis to inspect it.</p>}
            {attempts.length === 0 ? <p>No agent analysis has been saved for this incident.</p>
              : <div className="building-analysis-layout"><div className="building-analysis-list">
                {attempts.map((attempt) => <button key={attempt.execution_id} type="button" id={"analysis-row-" + attempt.execution_id}
                  aria-pressed={selected?.execution_id === attempt.execution_id}
                  onClick={() => setSelectedId(attempt.execution_id)}>
                  <strong>{attempt.configuration} · {savedLabel(attempt.status)}</strong><code>{attempt.execution_id}</code>
                  <span>{attempt.outcome ? savedLabel(attempt.outcome) : "No final outcome"}</span>
                </button>)}
              </div>{selected && <article ref={detail} tabIndex={-1} className="detail-panel selected-record"><button type="button" className="detail-back" onClick={() => returnToRecord("analysis-row-" + selected.execution_id)}>← Back to analysis</button>{openedRow && <button type="button" className="detail-back" onClick={() => returnToRecord(openedRow)}>← Back to incident</button>}<h3>{selected.configuration} analysis</h3>
                <dl className="record-fields"><div><dt>Status</dt><dd>{savedLabel(selected.status)}</dd></div>
                  <div><dt>Outcome</dt><dd>{selected.outcome ? savedLabel(selected.outcome) : "No final outcome"}</dd></div>
                  <div><dt>State used</dt><dd>{selected.started_from_state}</dd></div>
                  <div><dt>Last saved state</dt><dd>{selected.last_saved_state}</dd></div>
                  <div><dt>Roles started</dt><dd>{selected.roles_started}</dd></div>
                  <div><dt>Model calls</dt><dd>{selected.model_calls}</dd></div>
                  <div><dt>Trace ID</dt><dd><code>{selected.trace_id}</code></dd></div></dl>
                <ModelResponse attempt={selected} />
                {selected.answer == null && !selected.model_response && <p>No model response has been saved.</p>}
                {selected.problems.length > 0 && <details><summary>Recorded checks</summary><SavedFields value={selected.problems} /></details>}
              </article>}</div>}
          </>}
  </section>;
}
