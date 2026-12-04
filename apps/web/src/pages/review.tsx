import { SavedFields, hasSavedFields, savedLabel } from "./saved_fields";
import { revealRecord, returnToRecord } from "./record_details";
import { useEffect, useRef, useState } from "react";
import { OperatorResponse } from "./operator_response";
import { BuildingAnalysisReview } from "./building_analysis_review";
import { pageUrl, readRecordLocation } from "./navigation";
import { readOperator, type OperatorReview } from "./operator_api";

function showRecord(value: unknown): string {
  return value == null ? "Not saved for this run." : (JSON.stringify(value, null, 2) ?? "Not saved for this run.");
}

export function ReviewPage({ locationSearch }: { locationSearch: string }) {
  const linked = readRecordLocation(locationSearch);
  const initialRun = linked.run ?? "";
  const [benchmarkAvailable, setBenchmarkAvailable] = useState(false);
  const [items, setItems] = useState<OperatorReview[]>([]);
  const [runId, setRunId] = useState(initialRun);
  const [detail, setDetail] = useState<OperatorReview | null>(null);
  const [detailState, setDetailState] = useState<"loading" | "ready" | "error">("ready");
  const [detailError, setDetailError] = useState("");
  const [query, setQuery] = useState("");
  const [outcome, setOutcome] = useState("");
  const [offset, setOffset] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [error, setError] = useState("");

  useEffect(() => {
    const cancel = new AbortController();
    void readOperator<{ benchmark_results: boolean }>("capabilities", cancel.signal)
      .then((value) => { if (!cancel.signal.aborted) setBenchmarkAvailable(value.benchmark_results); })
      .catch(() => { if (!cancel.signal.aborted) setBenchmarkAvailable(false); });
    return () => cancel.abort();
  }, []);

  useEffect(() => {
    if (!benchmarkAvailable) return;
    const cancel = new AbortController();
    const timer = window.setTimeout(() => {
      setState("loading");
      const params = new URLSearchParams({ limit: "100", offset: String(offset) });
      if (query.trim()) params.set("search", query.trim());
      if (outcome) params.set("outcome", outcome);
      void readOperator<{ items: OperatorReview[]; has_more: boolean }>(`reviews?${params}`, cancel.signal)
        .then((result) => { if (cancel.signal.aborted) return; setItems(result.items); setHasMore(result.has_more); setState("ready"); setError(""); })
        .catch((cause: unknown) => {
          if (cancel.signal.aborted) return;
          setState("error"); setError(cause instanceof Error ? cause.message : "Reviews could not be read.");
        });
    }, 250);
    return () => { window.clearTimeout(timer); cancel.abort(); };
  }, [offset, query, outcome, benchmarkAvailable]);

  useEffect(() => {
    if (!benchmarkAvailable || !runId) { setDetail(null); setDetailState("ready"); return; }
    const cancel = new AbortController();
    setDetail(null);
    setDetailState("loading");
    void readOperator<OperatorReview>(`reviews/${encodeURIComponent(runId)}`, cancel.signal)
      .then((result) => { if (cancel.signal.aborted) return; setDetail(result); setDetailState("ready"); setDetailError(""); })
      .catch((cause: unknown) => {
        if (cancel.signal.aborted) return;
        setDetailState("error");
        setDetailError(cause instanceof Error ? cause.message : "The run could not be read.");
      });
    return () => cancel.abort();
  }, [runId, benchmarkAvailable]);

  const runs = items;
  const active = runId ? detail : runs[0];
  const outcomes = ["accepted_recommendation", "information_required", "human_handoff", "policy_handoff"];

  return <main className="site-page console-page">
    <div className="console-heading"><div><h1>Response review</h1></div></div>
    <BuildingAnalysisReview location={linked} />
    {benchmarkAvailable && <details><summary>Benchmark results</summary>
    <div className="review-layout"><section className="run-list" aria-label="Select a run">
      <h2>Run</h2><label>Find a run<input type="search" value={query} onChange={(event) => { setQuery(event.target.value); setOffset(0); setRunId(""); }} placeholder="Run ID or case name" /></label>
      <label>Final outcome<select value={outcome} onChange={(event) => { setOutcome(event.target.value); setOffset(0); setRunId(""); }}><option value="">All outcomes</option>{outcomes.map((item) => <option key={item} value={item}>{item.replaceAll("_", " ")}</option>)}</select></label>
      {state === "loading" ? <p role="status">Loading saved responses…</p> : state === "error" ?
        <div className="empty-state"><h2>Saved responses unavailable</h2><p>{error}</p></div> : <>
      <p className="result-count" role="status">{runs.length} saved runs on page {Math.floor(offset / 100) + 1}</p>
      {runs.map((run) => <button type="button" className="run-button" id={"benchmark-row-" + run.run_id} key={run.run_id} aria-pressed={active?.run_id === run.run_id} onClick={() => setRunId(run.run_id)}><span className="run-baseline">{run.baseline}</span><strong>{run.case_id}</strong><code>{run.run_id}</code><span>{run.final_outcome ?? `No final outcome · ${savedLabel(run.status)}`}</span></button>)}
      {runs.length === 0 && <p className="empty-state">No saved runs match these filters.</p>}
      <div className="operator-paging"><button className="site-button secondary" type="button" disabled={offset === 0} onClick={() => { setOffset(Math.max(0, offset - 100)); setRunId(""); }}>Previous</button><button className="site-button secondary" type="button" disabled={!hasMore} onClick={() => { setOffset(offset + 100); setRunId(""); }}>Next</button></div>
      </>}
    </section>{state === "ready" && (detailState === "loading" ? <p role="status">Loading run review…</p> : detailState === "error" ? <div className="empty-state"><h2>Review not found</h2><p>{detailError}</p></div> : active && <ReviewDetail run={active} />)}</div></details>}
  </main>;
}

function ReviewDetail({ run }: { run: OperatorReview }) {
  const panel = useRef<HTMLElement>(null);
  useEffect(() => { revealRecord(panel.current); }, [run.run_id]);
  const output = run.accepted_output ?? run.unaccepted_structured_candidate;
  const accepted = run.accepted_output != null;
  const reply = typeof output === "object" && output !== null && !Array.isArray(output)
    ? output as Record<string, unknown> : null;
  const basis = reply?.basis;
  return <section ref={panel} tabIndex={-1} className="review-detail" aria-label="Response details"><button type="button" className="detail-back" onClick={() => returnToRecord("benchmark-row-" + run.run_id)}>← Back to run</button><div className="review-title"><div><p className="site-eyebrow">{run.baseline} · {run.run_id}</p><h2>{run.case_id}</h2></div><a className="site-button secondary" href={pageUrl("logs", { run: run.run_id })} data-page="logs">View run logs ↗</a></div>
    <dl className="review-summary"><div><dt>Run status</dt><dd>{savedLabel(run.status)}</dd></div><div><dt>Final outcome</dt><dd>{run.final_outcome ? savedLabel(run.final_outcome) : "No final outcome"}</dd></div><div><dt>Digital Twin condition</dt><dd>{run.condition}</dd></div><div><dt>Scenario input</dt><dd>{run.scenario_input_id}</dd></div><div><dt>Repetition</dt><dd>{run.repetition}</dd></div><div><dt>Incident ID</dt><dd>{typeof reply?.incident_id === "string" ? reply.incident_id : "Not saved"}</dd></div><div><dt>State or evidence basis</dt><dd><SavedFields value={basis} /></dd></div><div><dt>Structured output</dt><dd>{accepted ? "Accepted" : output != null ? "Unaccepted candidate" : "Unavailable"}</dd></div></dl>
    <article className="agent-response"><h3>{accepted ? "Accepted output" : output != null ? "Unaccepted candidate" : "Output unavailable"}</h3><OperatorResponse value={output} verified={accepted} /><details><summary>Full response and citations</summary><pre className="review-record">{showRecord(output)}</pre></details>{output == null && <p>{run.structured_output_unavailable_reason ?? "No structured output was retained."}</p>}</article>
    <div className="claims-layout">{hasSavedFields(run.semantic_verifier) && <article className="detail-panel"><h3>Claim verification</h3><SavedFields value={run.semantic_verifier} /></article>}{hasSavedFields(run.recorded_source_observations) && <article className="detail-panel"><h3>Source observations</h3><SavedFields value={run.recorded_source_observations} /></article>}</div>
    {(hasSavedFields(run.grounded_handoff_summary) || run.grounded_handoff_unavailable_reason) && <article className="agent-response"><h3>Handoff summary</h3><SavedFields value={run.grounded_handoff_summary} />{run.grounded_handoff_summary == null && run.grounded_handoff_unavailable_reason && <p>{run.grounded_handoff_unavailable_reason}</p>}</article>}
  </section>;
}
