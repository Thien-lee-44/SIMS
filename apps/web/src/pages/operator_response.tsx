import type { EvidenceTime, MeasurementGroup, SourceAssessment } from "../buildings/runs/simulation";
import { measurementText } from "./measurement_text";
import { MeasurementEvidence, measurementChangeSummary, matchingAirflowSummary } from "./measurement_display";

import { SavedFields, hasSavedFields } from "./saved_fields";
import { RecordDetails } from "./record_details";
/** Render only saved fields; prose is never promoted into an approved action. */
type RecordValue = Record<string, unknown>;
const record = (value: unknown): RecordValue => value && typeof value === "object" && !Array.isArray(value) ? value as RecordValue : {};
const text = (value: unknown): string => typeof value === "string" ? value : "";
const rows = (value: unknown): RecordValue[] => Array.isArray(value) ? value.map(record) : [];

export function labelledText(value: string, labels: readonly string[]): Record<string, string> | null {
  const result: Record<string, string> = {};
  let active = "";
  const separated = labels.reduce((result, label) => result.split(" " + label + ":").join("\n" + label + ":"), value);
  for (const line of separated.split("\n")) {
    const label = labels.find((key) => line.startsWith(key + ":"));
    if (label) {
      if (label in result) return null;
      active = label; result[active] = line.slice(label.length + 1).trim();
    } else if (active) result[active] += "\n" + line;
    else if (line.trim()) return null;
  }
  return Object.keys(result).length ? result : null;
}

export function operatorReply(value: unknown) {
  const payload = record(value);
  const assessment = record(payload.assessment);
  const outcome = record(payload.outcome);
  const summary = text(assessment.summary);
  const savedReason = text(outcome.reason);
  const savedHandoff = text(outcome.operator_decision_requested);
  const marker = "Operator decision requested:";
  const segments = savedReason.split(marker);
  // A checked handoff can explicitly contain its full instruction in the reason.
  // Move only that labelled block, without inventing or promoting another sentence.
  const linkedHandoff = savedHandoff.includes("outcome.reason") && segments.length === 2 && segments[1].trim();
  const brief = labelledText(summary, ["Context", "Main finding"]);
  return {
    context: brief && text(brief["Context"]),
    formatted: Boolean(brief?.["Main finding"]),
    finding: brief?.["Main finding"] || summary,
    decision: text(payload.recommended_decision),
    reason: linkedHandoff ? segments[0].trim() : savedReason,
    handoff: linkedHandoff ? segments[1].trim() : savedHandoff,
    actions: rows(payload.proposed_actions).filter((row) => text(row.description)),
    missing: rows(payload.mandatory_missing_information).filter((row) => text(row.question)),
    claims: rows(assessment.claims).filter((row) => text(row.statement)),
  };
}

function evidenceReferences(value: RecordValue): unknown[] {
  return Array.isArray(value.evidence_refs) ? value.evidence_refs : Array.isArray(value.evidence_ids) ? value.evidence_ids : [];
}
function SourceReferences({ value }: { value: RecordValue }) {
  const measurements = evidenceReferences(value).length;
  const procedures = rows(value.sop_refs).length;
  const building = rows(value.digital_twin_refs).length;
  if (!measurements && !procedures && !building) return null;
  return <ul className="compact-rows">
    {measurements > 0 && <li>{measurements} referenced {measurements === 1 ? "report" : "reports"}</li>}
    {procedures > 0 && <li>{procedures} referenced procedure {procedures === 1 ? "step" : "steps"}</li>}
    {building > 0 && <li>{building} referenced building {building === 1 ? "context" : "contexts"}</li>}
  </ul>;
}

/** Break up saved limits for reading without rewriting or dropping a sentence. */
function ResponseLimits({ value }: { value: string }) {
  const sentences = Array.from(new Intl.Segmenter("en", { granularity: "sentence" }).segment(value),
    ({ segment }) => segment.trim()).filter(Boolean);
  return <div className="response-limits">{sentences.map((sentence, index) =>
    <p className="response-text" key={index}>{sentence}</p>)}</div>;
}

export function OperatorResponse({ value, verified, measurements = [], labels = {}, sourceAssessment, evidenceTimes = [] }: { value: unknown; verified: boolean; measurements?: readonly MeasurementGroup[]; labels?: Readonly<Record<string, string>>; sourceAssessment?: SourceAssessment; evidenceTimes?: readonly EvidenceTime[] }) {
  const reply = operatorReply(value);
  const isRecommendation = reply.decision === "recommend_action";
  const isRequest = reply.decision === "request_information";
  const isHandoff = reply.decision === "human_handoff";
  const actionSources = reply.actions.filter((action) =>
    evidenceReferences(action).length || rows(action.sop_refs).length || rows(action.digital_twin_refs).length);
  const claimReferences = reply.claims.flatMap(evidenceReferences);
  const leadingReferences = reply.claims[0] ? evidenceReferences(reply.claims[0]) : [];
  const change = /\d\s*(?:K|°C|kg\/s|ppm|%)(?![A-Za-z])/.test(reply.finding) ? null : measurementChangeSummary(measurements.filter((group) => group.basis !== "simulated_zone_mass_balance"), leadingReferences);
  const airflowSummary = /airflow[^.]*match/i.test(reply.finding) ? null : matchingAirflowSummary(measurements);
  const reason = sourceAssessment?.source === null ? reply.reason.replace(
    /\b(?:Its|The) source class is null(?: for all \w+ rooms)?\./g, "The source could not be identified.") : reply.reason;
  const shown = (value: string, refs: unknown) => measurementText(value, refs, measurements, labels, evidenceTimes);
  const handoffParts = labelledText(shown(reply.handoff, claimReferences), ["Next action", "Details", "Required result"]);
  const actionDetails = reply.actions.map((action) => labelledText(shown(text(action.description), evidenceReferences(action)), ["Next action", "Required result", "Details"])?.Details).filter((item): item is string => Boolean(item));
  const actionConditions = reply.actions.map((action) => Object.fromEntries(Object.entries(action).filter(([key]) =>
    !["description", "action_id", "claim_id", "evidence_ids", "evidence_refs", "sop_refs", "digital_twin_refs"].includes(key)))).filter(hasSavedFields);
  return <section aria-label="Operator response">
    {reply.context && <p className="response-context">{shown(reply.context, claimReferences)}</p>}
    {reply.finding && <><h4>Main finding</h4>{change && <p className="response-text">{change}</p>}<p className="response-text">{shown(reply.finding, claimReferences)}</p>{airflowSummary && <p className="response-text">{airflowSummary}</p>}</>}
    {(isRecommendation && reply.actions.length > 0 || isRequest && reply.missing.length > 0 || isHandoff && reply.handoff) &&
      <section className="run-next-step" aria-label={verified ? "Next action" : "Proposed next action — not verified"}>
        <h4>{verified ? "Next action" : "Proposed next action — not verified"}</h4>
        {isRecommendation && reply.actions.map((action, index) => {
          const description = shown(text(action.description), evidenceReferences(action));
          const parts = labelledText(description, ["Next action", "Required result", "Details"]);
          return <div key={text(action.action_id) || index}>
            <p className="response-text">{parts?.["Next action"] || description}</p>
            {parts?.["Required result"] && <><h5>Required result</h5><p className="response-text">{parts["Required result"]}</p></>}
          </div>;
        })}
        {isRequest && <ul>{reply.missing.map((item, index) => <li key={text(item.missing_information_id) || index}>
          {shown(text(item.question), [])}
          {text(item.required_by) && <p>Required by: {text(item.required_by)}</p>}</li>)}</ul>}
        {isHandoff && <><p className="response-text">{handoffParts?.["Next action"] || shown(reply.handoff, claimReferences)}</p>
          {handoffParts?.["Required result"] && <><h5>Required result</h5><p className="response-text">{handoffParts["Required result"]}</p></>}</>}
      </section>}
    {(handoffParts?.Details || actionDetails.length > 0 || reply.reason || reply.claims.length > 0 || !isRequest && reply.missing.length > 0 || actionSources.length > 0 || actionConditions.length > 0) && <RecordDetails title="Details and evidence">
      {(handoffParts?.Details || actionDetails.length > 0) && <><h4>Action details</h4>
        {handoffParts?.Details && <ResponseLimits value={handoffParts.Details} />}
        {actionDetails.map((value, index) => <ResponseLimits key={index} value={value} />)}</>}
      {reply.reason && <><h4>Reason and limits</h4><ResponseLimits value={shown(reason, claimReferences)} /></>}
      {measurements.length > 0 && <><h4>Key evidence</h4><MeasurementEvidence groups={measurements} labels={labels} sourceAssessment={sourceAssessment} leadingReferences={reply.claims[0] ? evidenceReferences(reply.claims[0]) : []} /></>}
      {measurements.length > 0 && reply.claims.some((claim) => !/\d(?:[\d.]*\s*)(?:ppm|K|°C|kg\/s)\b/.test(text(claim.statement))) &&
        <ul className="compact-rows">{reply.claims.filter((claim) => !/\d(?:[\d.]*\s*)(?:ppm|K|°C|kg\/s)\b/.test(text(claim.statement))).map((claim, index) =>
          <li key={text(claim.claim_id) || index}><p>{shown(text(claim.statement), evidenceReferences(claim))}</p><SourceReferences value={claim} /></li>)}</ul>}
      {measurements.length === 0 && reply.claims.length > 0 && <><h4>Key evidence</h4><ul>{reply.claims.map((claim, index) =>
        <li key={text(claim.claim_id) || index}><p>{shown(text(claim.statement), evidenceReferences(claim))}</p>
          <SourceReferences value={claim} />
        </li>)}</ul></>}
      {!isRequest && reply.missing.length > 0 && <><h4>Missing information</h4><ul>{reply.missing.map((item, index) =>
        <li key={text(item.missing_information_id) || index}>{shown(text(item.question), [])}
          {text(item.required_by) && <p>Required by: {text(item.required_by)}</p>}</li>)}</ul></>}
      {actionConditions.length > 0 && <><h4>Action conditions</h4><SavedFields value={actionConditions} labels={labels} measurements={measurements} /></>}
      {actionSources.length > 0 && <details><summary>Action sources</summary>{actionSources.map((action, index) => <SourceReferences key={index} value={action} />)}</details>}
    </RecordDetails>}
  </section>;
}


/** Show review findings without exposing role transport fields or private record identifiers. */
export function VerificationFindings({ value, proposal, measurements = [], labels = {} }: {
  value: unknown; proposal: unknown; measurements?: readonly MeasurementGroup[];
  labels?: Readonly<Record<string, string>>;
}) {
  const verification = record(value);
  const reply = operatorReply(proposal);
  const claims = [...reply.claims, ...reply.actions];
  const allReferences = reply.claims.flatMap(evidenceReferences);
  const status: Record<string, string> = { supported: "Supported", unsupported: "Not supported", uncertain: "Needs review" };
  return <section aria-label="Verification findings">
    {rows(verification.claim_checks).length === 0 && text(verification.reason) && <ResponseLimits value={measurementText(text(verification.reason), allReferences, measurements, labels)} />}
    <ul className="compact-rows">{rows(verification.claim_checks).map((check, index) => {
      const original = claims.find((claim) => claim.claim_id === check.claim_id);
      const references = check.claim_id === "assessment-summary" ? allReferences : original ? evidenceReferences(original) : [];
      return <li key={text(check.claim_id) || index}>
        <strong>{status[text(check.status)] ?? "Review result unavailable"}</strong>
        {text(check.status) === "supported" && original && <p className="response-text">{measurementText(text(original.statement) || text(original.description), references, measurements, labels)}</p>}
        {text(check.status) !== "supported" && text(check.reason) && <p className="response-text">{measurementText(text(check.reason), references, measurements, labels)}</p>}
      </li>;
    })}</ul>
  </section>;
}
