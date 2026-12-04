import { reportLocationLabels } from "../map/report_locations";
import { useEffect, useState } from "react";
import { readBuildingResult } from "../../pages/operator_api";
import { readScene } from "../map/scene_file";
import { AuditDownload } from "../../pages/audit_download";
import { displayReading } from "../../pages/display_reading";
import { vietnamTime } from "../../pages/display_time";
import { SavedFields, savedLabel } from "../../pages/saved_fields";
import { RecordDetails } from "../../pages/record_details";
import { showName } from "../map/scene_file";
import type { AnalysisAttempt, AnalysisResponse, SimulationOptions, SimulationRun } from "./simulation";
import { OperatorResponse, VerificationFindings } from "../../pages/operator_response";
import { pageUrl } from "../../pages/navigation";
import { SourceAvailability } from "../reports/source_assessment";

type RunControlsProps = {
  options?: SimulationOptions;
  run?: SimulationRun;
  profileId: string;
  scenarioId: string;
  busy: boolean;
  analyzing: boolean;
  analysis?: AnalysisResponse;
  savedAttempts: readonly AnalysisAttempt[];
  analysisChoice: string;
  reportId: string;
  onReport: (id: string) => void;
  onAnalysisChoice: (configuration: string) => void;
  onProfile: (id: string) => void;
  onScenario: (id: string) => void;
  onStart: () => void;
  onPrepare?: () => void;
  onStop: () => void;
  onAnalyze: () => void;
};

export function RunControls({
  options, run, profileId, scenarioId, busy, analyzing, analysis, savedAttempts,
  analysisChoice, onAnalysisChoice, reportId, onReport, onProfile, onScenario, onStart, onPrepare, onStop, onAnalyze,
}: RunControlsProps) {
  const profile = options?.profiles.find((item) => item.id === profileId);
  const status = run?.status ?? "idle";
  const automatic = options?.automatic_analysis === true;
  const running = status === "preparing" || status === "starting" || status === "running" || status === "stopping";
  const canStart = !busy && !analyzing && !running && Boolean(profile && scenarioId)
    && (!automatic || (status === "ready" && run?.profile_id === profileId && run?.scenario_id === scenarioId));
  const canStop = !busy && (status === "preparing" || status === "ready" || status === "starting" || status === "running");
  const choices = options?.analysis_configurations ?? [];
  const hasChoice = choices.includes(analysisChoice);
  const canAnalyze = !busy && !analyzing && hasChoice && Boolean(run?.incident_id) && Boolean(run?.reports?.some((report) => report.id === reportId));

  const displayedAttempt = analysis?.result ?? savedAttempts[savedAttempts.length - 1];
  const earlierAttempts = savedAttempts.filter((attempt) => attempt.execution_id !== analysis?.result.execution_id);

  return (
    <section className="run-panel" aria-label="Building run">
      <div className="run-panel-title">
        <h2>Building run</h2>
        <span className={`run-state run-state-${status}`} role="status">{showName(status)}</span>
      </div>
      <div className="run-settings">
        <label>Building
          <select value={profileId} disabled={running || busy || !options} onChange={(event) => onProfile(event.currentTarget.value)}>
            {options?.profiles.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
        <label>Scenario
          <select value={scenarioId} disabled={running || busy || !profile} onChange={(event) => onScenario(event.currentTarget.value)}>
            {profile?.scenarios.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
        {!automatic && choices.length > 0 && <label>Analysis configuration
          <select value={hasChoice ? analysisChoice : ""} disabled={analyzing} onChange={(event) => onAnalysisChoice(event.currentTarget.value)}>
            <option value="">Choose a configuration</option>
            {choices.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>}
        {!automatic && run?.reports && run.reports.length > 0 && <label>Report to analyze
          <select value={run.reports.some((report) => report.id === reportId) ? reportId : ""} disabled={analyzing}
            onChange={(event) => onReport(event.currentTarget.value)}>
            <option value="">Choose a saved report</option>
            {run.reports.map((report) => <option key={report.id} value={report.id}>
              {showName(report.entity_id)} · {vietnamTime(report.observed_at)} · {report.origin === "operator" ? "User report" : "System report"}
            </option>)}
          </select>
        </label>}
        <div className="run-buttons">
          {automatic && <button type="button" disabled={busy || analyzing || running || status === "ready"} onClick={onPrepare}>Prepare</button>}
          <button type="button" disabled={!canStart} onClick={onStart}>Start</button>
          <button type="button" disabled={!canStop} onClick={onStop}>Stop</button>
          {!automatic && <button type="button" disabled={!canAnalyze} onClick={onAnalyze}>
            {analyzing ? "Analyzing…" : "Analyze incident"}
          </button>}
        </div>
      </div>
      {automatic && <div className="run-clock" role="region" tabIndex={0} aria-label="Run timing">
        <strong>B3 · Digital Twin on · 1×</strong>
        {run?.started_at && <p>Started {vietnamTime(run.started_at)}</p>}
        {run?.automatic_analysis?.observed_at && <p>Collected {vietnamTime(run.automatic_analysis.observed_at)}</p>}
        {run?.automatic_analysis?.alert_at && <p>Alert {vietnamTime(run.automatic_analysis.alert_at)}</p>}
        {run?.automatic_analysis?.started_at && <p>Analysis started {vietnamTime(run.automatic_analysis.started_at)}</p>}
        {run?.automatic_analysis?.finished_at && <p>Analysis finished {vietnamTime(run.automatic_analysis.finished_at)}</p>}
        {run?.automatic_analysis?.message && <p role="alert">{run.automatic_analysis.message}</p>}
      </div>}
      {Boolean(run?.watch_findings?.length) && <section aria-label="Readings under review"><h3>Readings under review</h3>
        <ul className="compact-rows">{run!.watch_findings!.map((item) => <li key={item.room_id}>
          <strong>{showName(item.room_id)} · {showName(item.floor_id)}</strong><p>{item.reason}</p>
          {item.observed_at && <p>Collected {vietnamTime(item.observed_at)}</p>}
          <ul>{item.readings.map((reading) => <li key={reading.entity_id}>{showName(reading.entity_id)}: {displayReading(reading.value, reading.unit)}</li>)}</ul>
        </li>)}</ul></section>}
      {(run?.incident_ids?.length ?? 0) > 1 && <nav aria-label="Incidents from this run" className="compact-rows">
        {run!.incident_ids!.map((id, index) => <a key={id} data-page="building" href={pageUrl("building", { incident: id })}>Incident {index + 1}</a>)}
      </nav>}
      {displayedAttempt && <ModelResponse attempt={displayedAttempt} />}
      {run?.message && <p className="run-message" role={status === "failed" ? "alert" : "status"}>{run.message}</p>}
      {run?.run_id && <details className="run-records"><summary>Run details</summary><div role="region" tabIndex={0} aria-label="Saved run records">
        <p className="run-meta">Run <code>{run.run_id}</code>
          {run.incident_id && <> · Incident <code>{run.incident_id}</code></>}
        </p>
        {analysis && <div className="run-analysis" role="status">
          <strong>{analysis.result.configuration}: {showName(analysis.result.outcome ?? analysis.status)}</strong>
          <AuditDownload value={analysis.result} />
        </div>}
        {earlierAttempts.length > 0 && <div className="run-analysis">
          <strong>Saved analyses</strong>
          {earlierAttempts.map((attempt) => <details key={attempt.execution_id}>
            <summary>{attempt.configuration}: {showName(attempt.outcome ?? attempt.status)}</summary>
            <AuditDownload value={attempt} />
          </details>)}
        </div>}
      </div></details>}
    </section>
  );
}


export function ModelResponse({ attempt, showSavedLink = true }: { attempt: AnalysisAttempt; showSavedLink?: boolean }) {
  const [labels, setLabels] = useState<Record<string, string>>({});
  useEffect(() => {
    const cancel = new AbortController(); setLabels({});
    void readBuildingResult<{ scene: unknown; run: SimulationRun }>("reports/" + encodeURIComponent(attempt.incident_id), cancel.signal)
      .then((saved) => {
        if (cancel.signal.aborted || !saved || saved.run.incident_id !== attempt.incident_id) return;
        const scene = readScene(JSON.stringify(saved.scene));
        if (attempt.building_id && scene.building_id !== attempt.building_id) return;
        setLabels(reportLocationLabels(scene));
      }).catch(() => { /* Only checked measurement identities remain available without a map. */ });
    return () => cancel.abort();
  }, [attempt.incident_id, attempt.execution_id, attempt.building_id]);
  const knownLabels = { ...attempt.operator_labels, ...labels };
  const displayLabels = attempt.source_assessment?.source
    ? { ...knownLabels, [attempt.source_assessment.source]: showName(attempt.source_assessment.source) }
    : knownLabels;
  const response = attempt.model_response;
  const invalidJson = attempt.problems?.some((problem) =>
    ["INVALID_JSON", "DUPLICATE_JSON_KEY", "NON_FINITE_NUMBER", "UNSAFE_INTEGER", "INVALID_UNICODE", "JSON_TOO_DEEP"].includes(String(problem.code)));
  let payload: unknown;
  try { const parsed = !invalidJson && response && JSON.parse(response.content); payload = parsed ? parsed.payload ?? parsed : undefined; }
  catch { /* Keep the exact original available for invalid responses. */ }
  const checked = attempt.answer != null;
  const handoff = attempt.outcome === "human_handoff" || attempt.outcome === "policy_handoff";
  let verification: unknown;
  try { const parsed = attempt.verification_response && JSON.parse(attempt.verification_response.content);
    verification = parsed?.payload ?? parsed; } catch { /* Original remains available. */ }
  if (!response && !checked && !attempt.outcome && !attempt.problems?.length) return null;
  return <section className="run-model-response" tabIndex={0} aria-label="Model response">
    <h3>Model response</h3>
    <p>{attempt.building_id ? showName(attempt.building_id) : "Building analysis"} · {attempt.configuration} · {savedLabel(attempt.status)}</p>
    <p><strong>{attempt.outcome ? savedLabel(attempt.outcome) : checked ? "Verified output available" : "Not verified for operational use"}</strong>
      {response && <> · {(response.resolved_model ?? response.requested_model).model_id}</>}</p>
    {checked ? <OperatorResponse value={attempt.answer} verified measurements={attempt.operator_measurements} labels={displayLabels} sourceAssessment={attempt.source_assessment ?? undefined} evidenceTimes={attempt.operator_evidence_times} /> : <>
      {handoff && <section className="run-next-step"><h4>Next action</h4>
        <p>Operator review is required. The model proposal is not an approved operational action.</p></section>}
      {attempt.problems && attempt.problems.length > 0 && <><h4>Recorded checks</h4><ul className="compact-rows">{attempt.problems.map((problem, index) => <li key={index}>{typeof problem.message === "string" ? problem.message : "The response did not pass its required checks."}</li>)}</ul></>}
      {verification != null && <RecordDetails title="Verification findings"><VerificationFindings value={verification} proposal={payload} labels={displayLabels} measurements={attempt.operator_measurements} /></RecordDetails>}
      {invalidJson && <p>The model reply has an invalid format. Its original text is available in the audit download.</p>}
      {payload != null && <RecordDetails title="Model draft — not the final decision"><OperatorResponse value={payload} verified={false} measurements={attempt.operator_measurements} labels={displayLabels} sourceAssessment={attempt.source_assessment ?? undefined} evidenceTimes={attempt.operator_evidence_times} /></RecordDetails>}
    </>}
    <SourceAvailability attempt={attempt} />
    {showSavedLink && <a href={pageUrl("building", { incident: attempt.incident_id, execution: attempt.execution_id })} data-page="building">Open this saved analysis</a>}
    {(response || checked || attempt.verification_response) && <AuditDownload value={attempt} />}

  </section>;
}
