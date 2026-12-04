import assert from "node:assert/strict";
import { after, test } from "node:test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
const root = fileURLToPath(new URL("../", import.meta.url));
const output = mkdtempSync(join(tmpdir(), "sims-response-test-"));
execFileSync(process.execPath, [join(root, "node_modules/typescript/bin/tsc"), "--ignoreConfig",
  "--module", "commonjs", "--target", "ES2022", "--lib", "ES2022,DOM", "--jsx", "react-jsx",
  "--esModuleInterop", "--skipLibCheck", "--outDir", output,
  join(root, "src/pages/operator_response.tsx"), join(root, "src/pages/navigation.ts"),
  join(root, "src/pages/display_time.ts"), join(root, "src/buildings/runs/run_controls.tsx"),
  join(root, "src/buildings/reports/report_details.tsx")]);
symlinkSync(join(root, "node_modules"), join(output, "node_modules"), "dir");
const require = createRequire(import.meta.url);
const React = require("react");
const { renderToStaticMarkup: html } = require("react-dom/server");
const { OperatorResponse } = require(join(output, "pages/operator_response.js"));
const { SourceAvailability, selectedSamples, sourceSampleTime, sourceLocation } = require(join(output, "buildings/reports/source_assessment.js"));
const { displayReading } = require(join(output, "pages/display_reading.js"));
const { ModelResponse } = require(join(output, "buildings/runs/run_controls.js"));
const { ReportDetails } = require(join(output, "buildings/reports/report_details.js"));
const { pageUrl, readRecordLocation, logMinutes } = require(join(output, "pages/navigation.js"));
const { vietnamTime } = require(join(output, "pages/display_time.js"));
after(() => rmSync(output, { recursive: true, force: true }));
const render = (value, verified = true) => html(React.createElement(OperatorResponse, { value, verified }));
const base = { assessment: { summary: "Context: Check a reported room reading.\nMain finding: The readings disagree.",
  claims: [{ claim_id: "claim", statement: "One channel differs.", evidence_refs: [{ evidence_id: "original" }] }] },
  proposed_actions: [], mandatory_missing_information: [], outcome: { reason: "Cause is not established." } };
test("recommendation puts the checked next action and required result before long evidence", () => {
  const rendered = render({ ...base, recommended_decision: "recommend_action",
    proposed_actions: [{ action_id: "check", description: "Next action: Read the second sensor.\nRequired result: A same-time reading with its unit.", evidence_refs: [{ evidence_id: "original" }] }] });
  assert.ok(rendered.indexOf("Main finding") < rendered.indexOf("Next action"));
  assert.ok(rendered.indexOf("Required result") < rendered.indexOf("Key evidence"));
  assert.match(rendered, /same-time reading/);
  assert.doesNotMatch(rendered, /Replace|Control recommendation/);
});
test("request information states the registered question without inventing controls", () => {
  const rendered = render({ ...base, recommended_decision: "request_information",
    mandatory_missing_information: [{ missing_information_id: "where", question: "Which room has the smoke indication?", required_by: "Smoke review" }] });
  assert.match(rendered, /Which room has the smoke indication/);
  assert.equal((rendered.match(/Which room has the smoke indication/g) ?? []).length, 1);
  assert.match(rendered, /Required by: Smoke review/);
  assert.doesNotMatch(rendered, /<h4>Missing information/);
  assert.doesNotMatch(rendered, /Required result|Replace|Temperature/);
});
test("handoff uses the actual operator decision, including non-measurement reports", () => {
  const rendered = render({ ...base, recommended_decision: "human_handoff",
    assessment: { summary: "A person reports smoke near the stair door.", claims: [] },
    outcome: { reason: "No detector reading is available.", operator_decision_requested: "Operator: review the reported location and decide who can inspect it." } });
  assert.ok(rendered.indexOf("A person reports") < rendered.indexOf("Operator: review"));
  assert.doesNotMatch(rendered, /°C|ignition|Required result/);
});
test("old text is retained and no action is extracted from narrative prose", () => {
  const rendered = render({ ...base, recommended_decision: "recommend_action", proposed_actions: [],
    assessment: { summary: "A long original response says to change equipment.", claims: [] } });
  assert.match(rendered, /A long original response/);
  assert.doesNotMatch(rendered, /<h4>Next action/);
});
test("saved handoff remains the final result when the raw planner proposed a recommendation", () => {
  const attempt = { incident_id: "incident_a", execution_id: "execution_a", configuration: "B3",
    status: "completed", outcome: "human_handoff", answer: null, source_assessment: null,
    source_assessment_reason: "calibration_operating_references_not_prepared",
    model_response: { requested_model: { model_id: "configured_model" }, content: JSON.stringify({ ...base, recommended_decision: "recommend_action" }) } };
  const rendered = html(React.createElement(ModelResponse, { attempt }));
  assert.match(rendered, /Human review required/);
  assert.match(rendered, /Model draft — not the final decision/);
  assert.match(rendered, /not an approved operational action/);
  assert.ok(rendered.indexOf("Operator review is required") < rendered.indexOf("Model draft"));
  assert.match(rendered, /incident=incident_a&amp;execution=execution_a/);
  assert.match(rendered, /operating references required by the source search have not been prepared/);
});
test("time display distinguishes Vietnam dates and elapsed simulation, including midnight", () => {
  assert.equal(vietnamTime("2026-11-30T01:15:02.030Z"), "30 Nov 2026, 08:15:02 Hanoi time");
  assert.equal(vietnamTime("2026-11-30T20:30:00Z"), "01 Dec 2026, 03:30:00 Hanoi time");
  assert.equal(vietnamTime("2026-11-30T08:15:02"), "Time unavailable");
});
test("report details retain actual collection/receipt times and native airflow units", () => {
  const report = { id: "flow_report", entity_id: "supply", source: "sensor", origin: "simulation",
    simulation_second: 600, observed_at: "2026-11-30T01:15:02Z", received_at: "2026-11-30T01:40:22Z",
    reading: { point: "flow", entity_id: "supply", value: 0.19, unit: "kg/s", quantity: "airflow" } };
  const rendered = html(React.createElement(ReportDetails, { report, comparisons: [] }));
  assert.match(rendered, /0.19 kg\/s/); assert.match(rendered, /Collected/); assert.match(rendered, /Received at/);
  assert.doesNotMatch(rendered, /Scenario clock|°C|Same-room comparison/);
  assert.doesNotMatch(rendered, /← Back/);
});
test("exact navigation carries only record identities and excludes credential fragments", () => {
  const values = { run: "building:abc", incident: "practice_abc", execution: "analysis_abc", report: "report_4", target: "sensor_a", event: "evt", at: "2026-11-30T01:15:02Z" };
  const url = pageUrl("building", values);
  assert.deepEqual(readRecordLocation(url.slice(url.indexOf("?"))), values);
  assert.doesNotMatch(url, /#|simulation=/);
  assert.equal(logMinutes("invalid"), "1440");
});

test("accepted saved answer renders without a retained raw provider reply", () => {
  const rendered = html(React.createElement(ModelResponse, { attempt: {
    incident_id: "incident", execution_id: "execution", configuration: "B3", status: "completed",
    outcome: "accepted_recommendation", answer: { ...base, recommended_decision: "recommend_action" },
  }}));
  assert.match(rendered, /The readings disagree/);
  assert.match(rendered, /Accepted recommendation/);
  assert.doesNotMatch(rendered, /Original model response|Model draft/);
});
test("old finding remains prominent and empty evidence has no dead Details", () => {
  const rendered = render({ assessment: { summary: "A reported door is blocked." }, recommended_decision: "request_information" });
  assert.match(rendered, /Main finding/);
  assert.doesNotMatch(rendered, /Details and evidence/);
});

test("inline required-result marker keeps both saved action sections readable", () => {
  const rendered = render({ ...base, recommended_decision: "recommend_action",
    proposed_actions: [{ action_id: "read", description: "Next action: Read the indicated point. Required result: Its value and unit." }] });
  assert.match(rendered, /<h5>Required result<\/h5>/);
  assert.match(rendered, /Its value and unit/);
});

test("typed values convert absolute Kelvin only and retain mass-flow units", () => {
  assert.equal(displayReading(298.15, "K"), "25 °C");
  assert.equal(displayReading(2.8, "K", true), "+2.8 °C");
  assert.equal(displayReading(0.1785, "kg/s"), "0.179 kg/s");
  assert.equal(displayReading(20, "%"), "20 %");
  assert.equal(displayReading(298.15, "kelvin"), "25 °C");
  assert.equal(displayReading(25, "degC"), "25 °C");
  assert.equal(displayReading(3.5, "unknown-unit"), "3.5 unknown-unit");
});
test("source selection maps one or multiple typed samples without elapsed-only clock joins", () => {
  const a = { simulation_second: 12600, received_at: "2026-11-30T01:16:16.547Z", reading: { point: "probe_y", entity_id: "room_probe", value: 298.15, unit: "K", kind: "temperature" } };
  const b = { ...a, reading: { ...a.reading, point: "other_y", entity_id: "room_other" } };
  assert.deepEqual(selectedSamples("probe_y_at_12600", [a, b]), [a]);
  assert.deepEqual(selectedSamples("room_probe_minus_room_other_at_12600", [a, b]), [a, b]);
  assert.deepEqual(selectedSamples("unknown_at_12600", [a, b]), []);
  assert.equal(sourceSampleTime(a), "Collected 30 Nov 2026, 08:16:16 Hanoi time");
  assert.equal(sourceSampleTime({ ...a, received_at: undefined }), "Collection time unavailable");
  assert.equal(sourceSampleTime({ ...a, received_at: "invalid" }), "Collection time unavailable");
  assert.equal(sourceSampleTime({ ...a, received_at: "2026-11-30T08:16:16" }), "Collection time unavailable");
});
test("source labels resolve stable location and floor, not same-named guesses", () => {
  const scene = { building_id: "building", objects: [{ entity_id: "room_a", floor_id: "upper_floor" }, { entity_id: "room-a", floor_id: "ground_floor" }] };
  assert.equal(sourceLocation("room_a", scene), "Room a · Upper floor");
  assert.equal(sourceLocation("room-a", scene), "Room a · Ground floor");
  assert.equal(sourceLocation("missing", scene), "Location unavailable");
});
test("source unavailable, execution failure and absent result stay distinct", () => {
  const make = (reason) => html(React.createElement(SourceAvailability, { attempt: { incident_id: "a", execution_id: "b", source_assessment_reason: reason } }));
  assert.match(make("calibration_operating_references_not_prepared"), /Source search unavailable/);
  assert.match(make("physical_reading_contract_mismatch"), /Source search failed/);
  assert.match(make(null), /No source result saved/);
  assert.doesNotMatch(make(null), /Search completed|normal/);
});

test("inline Context and Main finding keep the actual sections separate", () => {
  const rendered = render({ ...base, assessment: { summary: "Context: Comparing saved airflow reports in three rooms. Main finding: Two rooms show reduced airflow while the third matches its reference.", claims: [] } });
  assert.match(rendered, /response-context">Comparing saved airflow reports in three rooms\.<\/p>/);
  assert.match(rendered, /<h4>Main finding<\/h4><p class="response-text">Two rooms show reduced airflow/);
  assert.equal((rendered.match(/Comparing saved airflow/g) ?? []).length, 1);
});

test("primary cited comparisons use Celsius and Hanoi clocks while original prose remains audit material", () => {
  const value = { ...base, assessment: { summary: "The sensor was 299.15 K at 4200 seconds.", claims: [{ statement: "Original 299.15 K measurement.", evidence_refs: [{ evidence_id: "sample" }, { evidence_id: "reference" }] }] } };
  const measurements = [{ room_id: "training_room", entity_id: "temperature_sensor", point: "sample_y", quantity: "temperature", unit: "K", samples: [
    { evidence_id: "sample", simulation_second: 4200, reported_value: 299.15, collected_at: "2026-11-30T01:15:02Z", operating_references: [{ evidence_id: "reference", reference_value: 297.15, reported_minus_reference: 2 }] },
  ] }];
  const rendered = html(React.createElement(OperatorResponse, { value, verified: true, measurements }));
  const primary = rendered.split("Details and evidence")[0];
  assert.match(primary, /The sensor was 26 °C/);
  assert.match(rendered, /24 °C/);
  assert.match(primary, /08:15:02 Hanoi time/);
  assert.doesNotMatch(primary, /299.15 K|4200|Simulation/);
  assert.doesNotMatch(rendered, /The sensor was 299.15 K at 4200 seconds/);
  const audit = html(React.createElement(ModelResponse, { attempt: {
    incident_id: "sample_incident", execution_id: "sample_execution", status: "completed", configuration: "B3",
    outcome: "accepted_recommendation", answer: value, operator_measurements: measurements,
    model_response: { content: JSON.stringify(value), requested_model: { model_id: "configured_model" } },
  } }));
  assert.match(audit, /Download original audit/);
  assert.doesNotMatch(audit, />The sensor was 299.15 K at 4200 seconds/);
  assert.doesNotMatch(rendered, /← Back/);
});

test("action observation times resolve only from the action's exact cited samples", () => {
  const samples = [
    { evidence_id: "early", simulation_second: 8400, reported_value: 299.15, collected_at: "2026-11-30T01:15:39Z", operating_references: [] },
    { evidence_id: "late", simulation_second: 10500, reported_value: 300.15, collected_at: "2026-11-30T01:15:57Z", operating_references: [] },
  ];
  const groups = [{ room_id: "room", entity_id: "probe", point: "temperature_probe_y", quantity: "temperature", unit: "K", samples }];
  const value = { ...base, recommended_decision: "recommend_action", proposed_actions: [{
    action_id: "check", description: "Next action: Confirm temperature_probe_y, unit (K), for reports at Simulation +140 and +175 min.",
    evidence_refs: [{ evidence_id: "early" }, { evidence_id: "late" }],
  }] };
  const rendered = html(React.createElement(OperatorResponse, { value, verified: true, measurements: groups })).split("Details and evidence")[0];
  assert.match(rendered, /Confirm Probe, display unit \(°C\)/);
  assert.match(rendered, /08:15:39 Hanoi time.*08:15:57 Hanoi time/);
  assert.doesNotMatch(rendered, /Simulation|temperature_probe_y|\+140/);
  const missing = structuredClone(value); missing.proposed_actions[0].evidence_refs = [{ evidence_id: "another" }];
  const unresolved = html(React.createElement(OperatorResponse, { value: missing, verified: true, measurements: groups })).split("Details and evidence")[0];
  assert.match(unresolved, /Collection time unavailable/);
  assert.doesNotMatch(unresolved, /08:15:39|Simulation \+/);
});
test("small nonzero differences stay visible and zero has no positive sign", () => {
  assert.equal(displayReading(0, "K", true), "0 °C");
  assert.equal(displayReading(0.000064, "K", true), "+0.000064 °C");
});
test("discrepant evidence precedes collapsed matching channels without calling a room normal", () => {
  const make = (point, value) => ({ room_id: point, entity_id: point, point, quantity: "airflow", unit: "kg/s",
    samples: [{ evidence_id: point, simulation_second: 600, reported_value: value,
      operating_references: [{ evidence_id: "reference_" + point, reference_value: 0.37 }] }] });
  const measurements = [make("matching_point", 0.37), make("changed_point", 0.2)];
  const value = { ...base, recommended_decision: "recommend_action" };
  const rendered = html(React.createElement(OperatorResponse, { value, verified: true, measurements }));
  const evidence = rendered.slice(rendered.indexOf("<h4>Key evidence"));
  assert.ok(evidence.indexOf("Changed point") < evidence.indexOf("Other readings checked"));
  assert.ok(evidence.indexOf("Other readings checked") < evidence.indexOf("Matching point"));
  assert.match(evidence, /<details><summary>Other readings checked/);
  assert.doesNotMatch(evidence, /open=|room is normal|safe/);
});


test("known identities resolve in context, limits and structured evidence without changing unknown prose", () => {
  const measurements = [{ room_id: "computer_room", entity_id: "temperature_sensor", point: "sample_y", quantity: "temperature", unit: "K", samples: [
    { evidence_id: "sample", simulation_second: 4200, reported_value: 299.15, collected_at: "2026-11-30T01:15:02Z", operating_references: [] },
  ] }];
  const value = { ...base, assessment: { summary: "Context: Checking computer_room and an unknown_location. Main finding: computer_room needs review.", claims: [] },
    outcome: { reason: "The computer_room point needs checking." }, recommended_decision: "recommend_action",
    proposed_actions: [{ description: "Confirm computer_room at Simulation +01:10:00.", evidence_refs: [{ evidence_id: "sample" }] }] };
  const rendered = html(React.createElement(OperatorResponse, { value, verified: true, measurements, labels: { computer_room: "Computer room · Upper floor" } }));
  assert.match(rendered, /Checking Computer room · Upper floor and an unknown_location/);
  assert.match(rendered, /The Computer room · Upper floor point/);
  assert.doesNotMatch(rendered, /computer_room|Simulation \+|sample_y/);
  assert.match(rendered, /08:15:02 Hanoi time/);
});


test("saved limits keep every sentence, number and distinct condition without changing the record", () => {
  const reason = "A 0.19 kg/s reading supports checking the outlet. It does not confirm an equipment fault. The other room was not measured; its condition remains unknown.";
  const value = { ...base, outcome: { reason }, recommended_decision: "human_handoff" };
  const original = JSON.stringify(value);
  const rendered = render(value);
  assert.match(rendered, /response-limits"><p class="response-text">A 0.19 kg\/s reading supports checking the outlet\.<\/p>/);
  assert.match(rendered, /<p class="response-text">It does not confirm an equipment fault\.<\/p>/);
  assert.match(rendered, /<p class="response-text">The other room was not measured; its condition remains unknown\.<\/p>/);
  assert.equal(JSON.stringify(value), original);
  assert.doesNotMatch(rendered, /Required result|Next action/);
});

test("action sources keep citations and control metadata without repeating the action", () => {
  const value = { ...base, recommended_decision: "recommend_action", proposed_actions: [{
    action_id: "check_outlet", claim_id: "outlet_claim",
    description: "Next action: Confirm the outlet reading; do not change equipment. Required result: A value and unit.",
    evidence_refs: [{ evidence_id: "outlet_reading" }], sop_refs: [{ step_id: "check_measurement" }],
    digital_twin_refs: [{ entity_id: "outlet" }], approval_required: true,
  }] };
  const original = JSON.stringify(value);
  const rendered = render(value);
  assert.equal((rendered.match(/Confirm the outlet reading; do not change equipment/g) ?? []).length, 1);
  assert.equal((rendered.match(/A value and unit/g) ?? []).length, 1);
  for (const source of ["1 referenced report", "1 referenced procedure step", "1 referenced building context", "Approval required"]) assert.ok(rendered.includes(source));
  assert.doesNotMatch(rendered, /outlet_reading|check_measurement|outlet_claim|Action id|Claim id/);
  assert.equal(JSON.stringify(value), original);
});

test("a request-only answer displays the question and its condition once without empty details", () => {
  const rendered = render({ recommended_decision: "request_information",
    mandatory_missing_information: [{ missing_information_id: "location", question: "Where was smoke reported?", required_by: "Location review" }] });
  assert.equal((rendered.match(/Where was smoke reported/g) ?? []).length, 1);
  assert.match(rendered, /Required by: Location review/);
  assert.doesNotMatch(rendered, /Details and evidence|Action sources|Required result/);
});

test("description-only actions have no empty source disclosure", () => {
  const rendered = render({ recommended_decision: "recommend_action",
    proposed_actions: [{ description: "Read the indicated point without changing equipment." }] });
  assert.match(rendered, /Read the indicated point without changing equipment/);
  assert.doesNotMatch(rendered, /Action sources|Details and evidence/);
});

test("an unaccepted compact draft uses its own measured value and clock without exposing internal citation IDs", () => {
  const groups = [{ room_id: "room_a", entity_id: "probe", point: "temperature_probe_y", quantity: "temperature", unit: "K",
    samples: [{ evidence_id: "sample", simulation_second: 100, reported_value: 298.0918998849239,
      collected_at: "2026-11-30T14:38:31.235472Z", operating_references: [] }] }];
  const payload = { recommended_decision: "recommend_action",
    assessment: { summary: "Context: Checking room_a. Main finding: 298.0918998849239 K at simulation +1 min 40 s (scenario clock 30 Nov 2026 21:38:12 ICT).",
      claims: [{ claim_id: "internal_claim", statement: "temperature_probe_y measured 298.0918998849239 K at simulation +1 min 40 s (scenario clock 30 Nov 2026 21:38:12 ICT); collected 30 Nov 2026 21:38:31 ICT.", evidence_ids: ["sample"] }] },
    proposed_actions: [{ action_id: "internal_action", claim_id: "internal_action_claim",
      description: "Next action: Recheck temperature_probe_y at simulation +1 min 40 s (scenario clock 30 Nov 2026 21:38:12 ICT). Required result: A comparison reading.",
      evidence_ids: ["sample"], sop_refs: [{ evaluation_id: "internal_eval", step_id: "internal_step" }] }],
    outcome: { reason: "weak_supply_fan is an estimate, not a confirmed cause." } };
  const original = JSON.stringify(payload);
  const rendered = html(React.createElement(OperatorResponse, { value: payload, verified: false, measurements: groups,
    labels: { room_a: "Meeting room", probe: "Room temperature sensor", weak_supply_fan: "Weak supply fan" } }));
  assert.match(rendered, /24.942 °C/);
  assert.match(rendered, /30 Nov 2026, 21:38:31 Hanoi time/);
  assert.match(rendered, /Weak supply fan is an estimate, not a confirmed cause/);
  assert.match(rendered, /Proposed next action — not verified/);
  assert.doesNotMatch(rendered, /298\.091| ICT|scenario clock|40 s|internal_|temperature_probe_y|weak_supply_fan|Action id|Claim id|Evidence ids|Evaluation id|Step id/);
  assert.equal(JSON.stringify(payload), original);
});

test("unbound draft clocks stay unavailable rather than borrowing another report time", () => {
  const { measurementText } = require(join(output, "pages/measurement_text.js"));
  assert.equal(measurementText("at simulation +1 min 40 s (scenario clock 30 Nov 2026 21:38:12 ICT)", [], []),
    "at Collection time unavailable");
  assert.equal(measurementText("Wait for 40 s; airflow is 0.12 kg/s.", [], []),
    "Wait for 40 s; airflow is 0.12 kg/s.");
});

test("source comparisons require the same typed signal and step within that stored assessment", () => {
  const { matchedSourceReference, SystemSourceEstimate } = require(join(output, "buildings/reports/source_assessment.js"));
  const sample = { simulation_second: 100, received_at: "2026-11-30T14:38:31Z",
    reading: { point: "airflow_outlet_y", entity_id: "outlet_sensor", kind: "airflow", unit: "kg/s", value: 0.12 } };
  const reference = { ...sample, received_at: "2026-11-30T12:31:45Z", reading: { ...sample.reading, value: 0.2 } };
  const result = { source: "weak_supply_fan", reads: 1, reading_order: ["airflow_outlet_y_at_100"], recovered_reads: [],
    rooms_to_watch: [], selected_readings: [sample], reference_readings: [reference], reference_run_id: "independent_run" };
  assert.equal(matchedSourceReference(sample, result), reference);
  for (const other of [{ ...reference, simulation_second: 90 }, { ...reference, reading: { ...reference.reading, unit: "m3/s" } },
    { ...reference, reading: { ...reference.reading, point: "different_y" } }]) {
    assert.equal(matchedSourceReference(sample, { ...result, reference_readings: [other] }), undefined);
  }
  assert.equal(matchedSourceReference(sample, { ...result, reference_run_id: null }), undefined);
  assert.equal(matchedSourceReference(sample, { ...result, reference_readings: [reference, reference] }), undefined);
  const rendered = html(React.createElement(SystemSourceEstimate, { assessment: result }));
  assert.match(rendered, /0.12 kg\/s/);
  assert.match(rendered, /Matched operating reference: 0.2 kg\/s/);
  assert.match(rendered, /Difference: -0.08 kg\/s/);
  assert.doesNotMatch(rendered, /100 s|airflow_outlet_y/);
});

test("a saved long response is a labelled keyboard scroll target", () => {
  const rendered = html(React.createElement(ModelResponse, { attempt: {
    incident_id: "incident", execution_id: "execution", configuration: "B3", status: "completed",
    outcome: "accepted_recommendation", answer: base, operator_measurements: [],
  } }));
  assert.match(rendered, /class="run-model-response" tabindex="0" aria-label="Model response"/);
});

test("a cited sample can display a separately recorded source comparison only with exact sample identity", () => {
  const { recordedSourceReference, MeasurementEvidence } = require(join(output, "pages/measurement_display.js"));
  const group = { room_id: "meeting_room", entity_id: "probe", point: "temperature_probe_y", quantity: "temperature", unit: "K",
    samples: [{ evidence_id: "sample", simulation_second: 100, reported_value: 298.0918998849239,
      collected_at: "2026-11-30T14:38:31.235472Z", operating_references: [] }] };
  const sample = group.samples[0];
  const measured = { simulation_second: 100, received_at: sample.collected_at,
    reading: { point: group.point, entity_id: group.entity_id, kind: group.quantity, unit: group.unit, value: sample.reported_value } };
  const reference = { ...measured, received_at: "2026-11-30T12:31:45Z",
    reading: { ...measured.reading, value: 298.0816241813015 } };
  const assessment = { source: null, reads: 1, reading_order: [], recovered_reads: [], rooms_to_watch: [], outside_model: false,
    reference_run_id: "independent_run", assessment_readings: [measured], assessment_reference_readings: [reference] };
  const original = JSON.stringify({ group, assessment });
  assert.equal(recordedSourceReference(group, sample, assessment), reference);
  for (const changed of [{ ...sample, simulation_second: 40 }, { ...sample, collected_at: "2026-11-30T14:38:32Z" },
    { ...sample, collected_at: undefined }, { ...sample, reported_value: 298 }]) {
    assert.equal(recordedSourceReference(group, changed, assessment), undefined);
  }
  for (const changed of [{ ...group, entity_id: "different" }, { ...group, unit: "degC" },
    { ...group, point: "different_y" }, { ...group, quantity: "airflow" }]) {
    assert.equal(recordedSourceReference(changed, sample, assessment), undefined);
  }
  assert.equal(recordedSourceReference(group, sample, { ...assessment, reference_run_id: null }), undefined);
  assert.equal(recordedSourceReference(group, sample, { ...assessment, assessment_readings: [measured, measured] }), undefined);
  assert.equal(recordedSourceReference(group, sample, { ...assessment, assessment_reference_readings: [{ ...reference, simulation_second: 40 }] }), undefined);
  const rendered = html(React.createElement(MeasurementEvidence, { groups: [group], sourceAssessment: assessment }));
  assert.match(rendered, /24.942 °C/);
  assert.match(rendered, /24.932 °C/);
  assert.match(rendered, /0.01 °C/);
  assert.match(rendered, /Recorded source comparison · not cited by model/);
  assert.doesNotMatch(rendered, /Not available|40 s|100 s|298\./);
  assert.equal(JSON.stringify({ group, assessment }), original);
});


test("a duplicate-key draft is not parsed with last-wins semantics on operator screens", () => {
  const attempt = { incident_id: "incident_invalid", execution_id: "execution_invalid", configuration: "B3",
    status: "failed", outcome: null, answer: null, source_assessment: null,
    problems: [{ code: "DUPLICATE_JSON_KEY", loc: ["response"], message: "The saved model response is not valid JSON." }],
    model_response: { requested_model: { model_id: "configured_model" },
      content: '{"payload":{"assessment":{"summary":"internal_sensor_y at simulation second 50, 298.091 K"},"outcome":{"operator_decision_requested":"first","operator_decision_requested":"second"}}}' } };
  const rendered = html(React.createElement(ModelResponse, { attempt }));
  assert.match(rendered, /model reply has an invalid format/);
  assert.doesNotMatch(rendered, /internal_sensor_y|simulation second|298.091|Model draft/);
  assert.match(rendered, /Download original/);
});

test("the model finding remains primary and its leading quantity orders the checked evidence", () => {
  const groups = [
    { room_id: "room", entity_id: "thermometer", point: "temperature_y", quantity: "temperature", unit: "K",
      samples: [{ evidence_id: "temperature", simulation_second: 40, reported_value: 298.132672625702,
        collected_at: "2026-11-30T16:18:43.944637Z", operating_references: [{ evidence_id: "reference_t", reference_value: 298.1223546575174 }] }] },
    { room_id: "room", entity_id: "airflow_sensor", point: "airflow_y", quantity: "airflow", unit: "kg/s",
      samples: [{ evidence_id: "airflow", simulation_second: 40, reported_value: 0.222,
        collected_at: "2026-11-30T16:18:43.944637Z", operating_references: [{ evidence_id: "reference_f", reference_value: 0.37 }] }] },
  ];
  for (const [lead, finding, firstSensor] of [
    ["airflow", "Airflow is below its matched reference at simulation second 40.", "Airflow sensor"],
    ["temperature", "Temperature differs from its matched reference at simulation second 40.", "Thermometer"],
  ]) {
    const value = { ...base, assessment: { summary: "Context: Checking room. Main finding: " + finding,
      claims: [{ statement: finding, evidence_refs: [{ evidence_id: lead }, { evidence_id: lead === "airflow" ? "temperature" : "airflow" }] },
               { statement: "Other measured channels were checked.", evidence_refs: [{ evidence_id: lead === "airflow" ? "temperature" : "airflow" }] }] } };
    const snapshot = JSON.stringify(value);
    const rendered = html(React.createElement(OperatorResponse, { value, verified: true, measurements: groups,
      labels: { room: "Room · First floor", thermometer: "Thermometer · First floor", airflow_sensor: "Airflow sensor · First floor" } }));
    const main = rendered.split("<h4>Main finding</h4>")[1].split("<details")[0];
    assert.match(main, /below its matched reference|differs from its matched reference/);
    assert.match(main, /23:18:43 Hanoi time/);
    assert.doesNotMatch(main, /simulation second|cited samples|298\\./);
    const evidence = rendered.split("<h4>Key evidence</h4>")[1];
    assert.ok(evidence.indexOf(firstSensor) < evidence.indexOf("Other readings checked"));
    assert.match(rendered, /0.222 kg\/s/);
    assert.equal(JSON.stringify(value), snapshot);
  }
});

test("registered room and sensor labels include the exact floor throughout report prose", () => {
  const { reportLocationLabels } = require(join(output, "buildings/map/report_locations.js"));
  const { measurementText } = require(join(output, "pages/measurement_text.js"));
  const scene = { building_id: "centre", objects: [
    { entity_id: "meeting_room", floor_id: "ground_floor" },
    { entity_id: "meeting-room", floor_id: "first_floor" },
    { entity_id: "probe", floor_id: "first_floor" },
  ] };
  const labels = reportLocationLabels(scene);
  assert.equal(measurementText("Measurements in centre: meeting_room.", [], [], labels),
    "Measurements in Centre: Meeting room · Ground floor.");
  assert.equal(measurementText("centre:unregistered_identifier", [], [], labels), "centre:unregistered_identifier");
  assert.equal(labels.meeting_room, "Meeting room · Ground floor");
  assert.equal(labels["meeting-room"], "Meeting room · First floor");
  assert.equal(sourceLocation("meeting-room", scene), labels["meeting-room"]);
  const groups = [{ room_id: "meeting-room", entity_id: "probe", point: "probe_y", quantity: "temperature", unit: "K", samples: [] }];
  assert.equal(measurementText("Check probe_y (K) in meeting-room; also inspect meeting_room.", [], groups, labels),
    "Check Probe · First floor (°C) in Meeting room · First floor; also inspect Meeting room · Ground floor.");
  assert.equal(sourceLocation("unregistered", scene), "Location unavailable");
});


test("cited temperature differences use Celsius without converting unrelated Kelvin numbers", () => {
  const { measurementText } = require(join(output, "pages/measurement_text.js"));
  const groups = [{ room_id: "room", entity_id: "probe", point: "probe_y", quantity: "temperature", unit: "K",
    samples: [{ simulation_second: 120, collected_at: "2026-11-30T20:10:07Z", evidence_id: "measured",
      reported_value: 302.14638842912274, operating_references: [{ evidence_id: "reference",
        reference_value: 298.14638842912274, reported_minus_reference: 4 }] }] }];
  const text = measurementText("probe_y was 302.14638842912274 K, 4 K above its reference at simulation second 120.",
    ["measured"], groups, { probe: "Temperature sensor · Ground floor" });
  assert.match(text, /28.996 °C, 4 °C above/);
  assert.match(text, /01 Dec 2026, 03:10:07 Hanoi time/);
  assert.doesNotMatch(text, /probe_y|120| K/);
  assert.equal(measurementText("The unrelated object is 4 K.", ["measured"], groups), "The unrelated object is 4 K.");
  assert.match(measurementText("Difference is 7 K.", ["measured"], groups), /7 K/);
  assert.equal(measurementText("Subtraction gives 4.0 K.", ["measured"], groups), "Subtraction gives 4 °C.");
  assert.equal(measurementText("Airflow is 0.19 kg/s.", ["measured"], groups), "Airflow is 0.19 kg/s.");
});

test("verification findings show reasons and statuses without transport IDs", () => {
  const { VerificationFindings } = require(join(output, "pages/operator_response.js"));
  const verification = { schema_id: "role_reply_with_source_ids", basis: { state_hash: { value: "secretless_hash" } },
    reason: "The cited comparison is supported.", claim_checks: [{ claim_id: "comparison", status: "supported",
      reason: "The two cited values agree.", source_ids: ["source_1"] }] };
  const rendered = html(React.createElement(VerificationFindings, { value: verification,
    proposal: { assessment: { claims: [{ claim_id: "comparison", statement: "The values agree.", evidence_ids: ["measured"] }] } } }));
  assert.match(rendered, /Supported|The two cited values agree/);
  assert.doesNotMatch(rendered, /schema_id|state_hash|secretless_hash|source_1|Claim id|Basis/);
});


test("summary quantifies cited changes and keeps forecasts separate from measured references", () => {
  const groups = [0.31, 0.36].map((change, index) => ({ room_id: "room_" + index, entity_id: "sensor_" + index,
    point: "point_" + index, quantity: "temperature", unit: "K", samples: [
      { evidence_id: "first_" + index, simulation_second: 110, collected_at: "2026-12-01T06:49:16Z", reported_value: 298.15, operating_references: [], model_expectations: [{ evidence_id: "model", expected_value: 298.14 }] },
      { evidence_id: "last_" + index, simulation_second: 220, collected_at: "2026-12-01T06:51:06Z", reported_value: 298.15 + change, operating_references: [], model_expectations: [{ evidence_id: "model", expected_value: 298.16 }] },
    ] }));
  const value = { ...base, assessment: { summary: "Context: Review temperatures. Main finding: The cited readings rose.",
    claims: [{ statement: "Measured endpoints", evidence_refs: ["first_0", "last_0", "first_1", "last_1"].map(evidence_id => ({ evidence_id })) }] } };
  const original = JSON.stringify(value);
  const rendered = html(React.createElement(OperatorResponse, { value, verified: true, measurements: groups }));
  assert.match(rendered.split("Details and evidence")[0], /Measured temperature change: \+0.31 °C to \+0.36 °C/);
  assert.match(rendered, /Model expectation|Measured − model/);
  assert.match(rendered, /not independently measured healthy references/);
  assert.doesNotMatch(rendered, /Not available|298.15 K/);
  assert.equal(JSON.stringify(value), original);
  const { measurementChangeSummary } = require(join(output, "pages/measurement_display.js"));
  const flow = [{ ...groups[0], quantity: "airflow", unit: "kg/s", samples: groups[0].samples.map((row, i) => ({ ...row, reported_value: i ? 0.12 : 0.2 })) }];
  assert.match(measurementChangeSummary(flow, ["first_0"]), /-0.08 kg\/s/);
  const missing = structuredClone(groups); missing[1].samples[1].collected_at = "2026-12-01T06:51:07Z";
  assert.equal(measurementChangeSummary(missing, ["first_0"]), null);
});

test("non-numeric smoke observations use their exact cited clock and registered procedure labels", () => {
  const value = { ...base, recommended_decision: "human_handoff", assessment: {
    summary: "Main finding: Indicator recorded at 01 Dec 2026 14:05:21 ICT.",
    claims: [{ statement: "Indicator recorded at 01 Dec 2026 14:05:21 ICT.", evidence_refs: [{ evidence_id: "indicator" }] }] },
    outcome: { operator_decision_requested: "Follow procedure_check, step check_record." } };
  const props = { value, verified: true, labels: { procedure_check: "Review measurements", check_record: "Review measurements, step 1" },
    evidenceTimes: [{ evidence_id: "indicator", timestamp: "2026-12-01T07:05:21Z", clock: "illustration_indicator_recorded", field: "observed_at" }] };
  const rendered = html(React.createElement(OperatorResponse, props));
  assert.match(rendered, /14:05:21 Hanoi time/);
  assert.match(rendered, /Follow Review measurements/);
  assert.doesNotMatch(rendered, / ICT|Collection time unavailable|procedure_check|check_record|°C/);
  const wrong = html(React.createElement(OperatorResponse, { ...props, evidenceTimes: [{ ...props.evidenceTimes[0], evidence_id: "other" }] }));
  assert.match(wrong, /Collection time unavailable/);
});


test("checked handoff block is promoted without inventing or duplicating an action", () => {
  const payload = { recommended_decision: "human_handoff", assessment: {summary:"Observed room warming.",claims:[]}, outcome: {
    reason: "Cause remains uncertain.\nOperator decision requested: Operator: obtain the actual outlet temperature. Compare it with the current target; if it differs, arrange inspection. Do not change controls.",
    operator_decision_requested: "Arrange the check described in outcome.reason." } };
  const saved = JSON.stringify(payload); const rendered = render(payload);
  assert.match(rendered, /Next action.*Operator: obtain the actual outlet temperature/);
  assert.doesNotMatch(rendered, /outcome.reason|Operator decision requested:/);
  assert.equal((rendered.match(/obtain the actual outlet temperature/g) ?? []).length,1);
  assert.match(rendered, /Reason and limits.*Cause remains uncertain/);
  assert.equal(JSON.stringify(payload),saved);
  const unlabelled = structuredClone(payload); unlabelled.outcome.reason = "Someone may inspect the system.";
  assert.match(render(unlabelled), /Arrange the check described in outcome.reason/);
});

test("shared-unit ranges and cited design temperature use typed data without changing quantities", () => {
  const { measurementText } = require(join(output,"pages/measurement_text.js"));
  const groups=[{room_id:"zone",entity_id:"probe",point:"probe_y",quantity:"temperature",unit:"K",
    model_parameters:[{evidence_id:"forecast",quantity:"temperature",unit:"K",value:288.15,basis:"design, not measured"}],
    samples:[{evidence_id:"first",simulation_second:0,reported_value:298.15,operating_references:[]},
             {evidence_id:"last",simulation_second:1,reported_value:299.15,operating_references:[]}]}];
  const refs=["first","last","forecast"];
  assert.equal(measurementText("from 298.15 to 299.15 K; design supply temperature 288.15 K, not measured.",refs,groups),
    "from 25 °C to 26 °C; design supply temperature 15 °C, not measured.");
  assert.equal(measurementText("from 297 to 299.15 K",refs,groups),"from 297 to 299.15 K");
  assert.equal(measurementText("Design supply temperature 288.15 K",["first","last"],groups),"Design supply temperature 288.15 K");
  assert.equal(measurementText("Airflow is 0.2 kg/s",refs,groups),"Airflow is 0.2 kg/s");
});


test("an exact cited indicator ISO clock is displayed in Hanoi without borrowing another clock", () => {
  const {measurementText}=require(join(output,"pages/measurement_text.js"));
  const time={evidence_id:"indicator",field:"observed_at",clock:"illustration_indicator_recorded",timestamp:"2026-12-01T07:47:43.986775Z"};
  assert.equal(measurementText("Recorded 2026-12-01T07:47:43.986775Z",["indicator"],[],{},[time]),"Recorded 01 Dec 2026, 14:47:43 Hanoi time");
  assert.equal(measurementText("Recorded 2026-12-01T07:47:43.986775Z",["other"],[],{},[time]),"Recorded 2026-12-01T07:47:43.986775Z");
});


test("known prose equipment locations inherit their authoritative floor only once", () => {
  const {measurementText}=require(join(output,"pages/measurement_text.js"));
  const labels={air_handler:"Air handler · Ground floor",mechanical_room:"Mechanical room · Ground floor",air_handler_fan:"Air handler fan · Ground floor"};
  assert.equal(measurementText("Check the air handler fan in the mechanical room.",[],[],labels),"Check the Air handler fan · Ground floor in the Mechanical room · Ground floor.");
  assert.equal(measurementText("Air handler · Ground floor",[],[],labels),"Air handler · Ground floor");
});


test("numeric evidence never displaces a distinct accepted finding without a comparison", () => {
  const value={recommended_decision:"human_handoff",assessment:{summary:"Context: Check the room.\nMain finding: Temperature rose. A separate door indication requires review.",claims:[
    {claim_id:"thermal",statement:"Temperature rose.",evidence_refs:[{evidence_id:"first"},{evidence_id:"last"}]},
    {claim_id:"door",statement:"A separate door indication requires review.",evidence_refs:[{evidence_id:"door_record"}]}]},outcome:{reason:"Door cause is unconfirmed.",operator_decision_requested:"Review the door indication."}};
  const measurements=[{room_id:"room",entity_id:"probe",point:"probe_y",quantity:"temperature",unit:"K",samples:[
    {evidence_id:"first",simulation_second:0,collected_at:"2026-12-01T07:00:00Z",reported_value:298.15,operating_references:[]},
    {evidence_id:"last",simulation_second:1,collected_at:"2026-12-01T07:01:00Z",reported_value:299.15,operating_references:[]}]}];
  const rendered=html(React.createElement(OperatorResponse,{value,verified:true,measurements}));
  const primary=rendered.slice(rendered.indexOf("Main finding"),rendered.indexOf("Next action"));
  assert.match(primary,/Measured temperature change/);
  assert.match(primary,/A separate door indication requires review/);
  assert.match(rendered,/Door cause is unconfirmed/);
});


test("flow change over time is separate from a same-time zero model gap", () => {
  const {airflowIntervalChange,matchingAirflowSummary,MeasurementEvidence}=require(join(output,"pages/measurement_display.js"));
  const group={room_id:"room",entity_id:"flow",point:"flow_y",quantity:"airflow",unit:"kg/s",samples:[
    {evidence_id:"first",simulation_second:0,collected_at:"2026-12-01T07:00:00Z",reported_value:0.2,model_expectations:[{evidence_id:"model",expected_value:0.2}],operating_references:[]},
    {evidence_id:"last",simulation_second:1,collected_at:"2026-12-01T07:01:00Z",reported_value:0.136,model_expectations:[{evidence_id:"model",expected_value:0.136}],operating_references:[]}]};
  assert.equal(airflowIntervalChange(group),"Change over the displayed interval: 0.2 kg/s to 0.136 kg/s (-0.064 kg/s; -32%).");
  assert.match(matchingAirflowSummary([group]),/same collection time/);
  const table=html(React.createElement(MeasurementEvidence,{groups:[group]}));
  assert.match(table,/Measured − model \(same time\)/);assert.equal((table.match(/>0 kg\/s</g)||[]).length,2);
  const zero=structuredClone(group);zero.samples[0].reported_value=0;assert.doesNotMatch(airflowIntervalChange(zero),/%|Infinity/);
});

test("source-null wording is plain only for the saved source-search abstention", () => {
  const value={recommended_decision:"human_handoff",assessment:{summary:"Finding.",claims:[]},outcome:{reason:"Its source class is null for all three rooms.",operator_decision_requested:"Review."}};
  const original=JSON.stringify(value);
  const rendered=html(React.createElement(OperatorResponse,{value,verified:true,sourceAssessment:{source:null}}));
  assert.match(rendered,/The source could not be identified\./);assert.doesNotMatch(rendered,/source class is null/);assert.equal(JSON.stringify(value),original);
});


test("CO display rounds only checked cited values and keeps the independent smoke finding", () => {
  const groups = [{room_id:"public_waiting",entity_id:"co_point",point:"co_point",quantity:"carbon_monoxide",unit:"ppm",basis:"simulated_zone_mass_balance",samples:[
    {evidence_id:"smoke",simulation_second:null,reported_value:0.4,collected_at:"2026-12-01T08:00:00Z",operating_references:[]},
    {evidence_id:"smoke",simulation_second:null,reported_value:0.4908381120883353,collected_at:"2026-12-01T08:01:00Z",operating_references:[]}
  ]}];
  const response = {recommended_decision:"human_handoff",assessment:{summary:"Context: Public waiting, Ground floor. Main finding: Smoke is active; CO changed from 0.4 to 0.4908381120883353 ppm.",claims:[
    {claim_id:"indicator",statement:"The smoke indicator is active in Public waiting on the Ground floor.",evidence_refs:["smoke"]},
    {claim_id:"co",statement:"CO changed from 0.4 to 0.4908381120883353 ppm.",evidence_refs:["smoke"]}]},outcome:{reason:"Origin is not established.",operator_decision_requested:"Contact the authorized site safety contact."}};
  const rendered = html(React.createElement(OperatorResponse,{value:response,verified:true,measurements:groups,labels:{public_waiting:"Public waiting · Ground floor",co_point:"CO observation point"}}));
  assert.match(rendered,/0.491 ppm/);
  assert.doesNotMatch(rendered,/0.490838112/);
  assert.match(rendered,/The smoke indicator is active/);
  assert.match(rendered,/Estimated CO/);
  assert.doesNotMatch(rendered.slice(rendered.indexOf("Main finding"),rendered.indexOf("Next action")), /carbon monoxide change:/);
  assert.doesNotMatch(rendered,/Ground floor, Ground floor/);
  assert.doesNotMatch(rendered,/Ground floor on the Ground floor/);
});


test("rounded temporal temperature range keeps its delta while using Celsius", () => {
  const {measurementText}=require(join(output,"pages/measurement_text.js"));
  const groups=[.29016,.30177].map((delta,index)=>({room_id:"r"+index,entity_id:"p"+index,point:"y"+index,quantity:"temperature",unit:"K",samples:[
    {evidence_id:"start",reported_value:298.2,collected_at:"2026-12-01T09:00:00Z",simulation_second:0,operating_references:[]},
    {evidence_id:"end",reported_value:298.2+delta,collected_at:"2026-12-01T09:02:00Z",simulation_second:120,operating_references:[]}]}));
  assert.equal(measurementText("Temperatures rose by 0.290–0.302 K.",["start","end"],groups),"Temperatures rose by 0.290–0.302 °C.");
  assert.equal(measurementText("Temperatures rose by 2.900–3.020 K.",["start","end"],groups),"Temperatures rose by 2.900–3.020 K.");
  assert.equal(measurementText("Absolute range 0.290–0.302 K.",["start","end"],groups),"Absolute range 0.290–0.302 K.");
});


test("explicit action detail blocks keep every condition outside the first step", () => {
  const value={recommended_decision:"human_handoff",assessment:{summary:"Context: Room check. Main finding: Recorded warming.",claims:[]},outcome:{reason:"Cause remains uncertain.",operator_decision_requested:"Next action: Operator: establish the serving unit and current cooling target. Details: If supply air is warmer than target, investigate cooling delivery; meeting target alone does not exclude low airflow. Required result: Record both observations."}};
  const original=JSON.stringify(value);
  const rendered=html(React.createElement(OperatorResponse,{value,verified:true}));
  assert.match(rendered,/Action details/);assert.match(rendered,/meeting target alone/);
  assert.ok(rendered.indexOf("Details and evidence") < rendered.indexOf("If supply air"));
  assert.equal(JSON.stringify(value),original);
});

test("rounded cited absolute temperature and temporal change display Celsius", () => {
  const {measurementText}=require(join(output,"pages/measurement_text.js"));
  const groups=[{room_id:"room",entity_id:"sensor",point:"sensor_y",quantity:"temperature",unit:"K",samples:[
    {evidence_id:"a",reported_value:298.15,collected_at:"2026-12-01T09:00:00Z",simulation_second:0,operating_references:[]},
    {evidence_id:"b",reported_value:296.4516791468157,collected_at:"2026-12-01T09:00:10Z",simulation_second:10,operating_references:[]}]}];
  assert.equal(measurementText("Temperature fell 1.698 K from 298.15 K to 296.451679 K.",["a","b"],groups),"Temperature fell 1.698 °C from 25 °C to 23.302 °C.");
  assert.equal(measurementText("Unrelated value 296.9 K.",["a","b"],groups),"Unrelated value 296.9 K.");
  assert.equal(measurementText("Public waiting room, Ground floor.",[],[],{public_waiting:"Public waiting · Ground floor"}),"Public waiting room, Ground floor.");
});


test("watch findings remain visible without an incident and keep exact incident links separate", () => {
  const {RunControls}=require(join(output,"buildings/runs/run_controls.js"));
  const rendered=html(React.createElement(RunControls,{profileId:"building",scenarioId:"case",busy:false,analyzing:false,savedAttempts:[],analysisChoice:"B3",reportId:"",run:{run_id:"run",status:"running",incident_ids:["incident_a","incident_b"],watch_findings:[{room_id:"permit_office",floor_id:"ground_floor",reason:"An isolated sensor disagreement needs another paired observation.",confirmed:false,episodes:1,observed_at:"2026-12-01T09:00:00Z",readings:[{entity_id:"thermometer",value:298.15,unit:"K"}]}]}}));
  assert.match(rendered,/Readings under review/);assert.match(rendered,/Permit office · Ground floor/);
  assert.match(rendered,/25 °C/);assert.match(rendered,/16:00:00 Hanoi time/);
  assert.match(rendered,/incident=incident_a/);assert.match(rendered,/incident=incident_b/);
  assert.doesNotMatch(rendered,/Estimated source|Model response/);
});
