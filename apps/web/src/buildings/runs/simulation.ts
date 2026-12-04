import { clearSimulationSession, readSimulationSession } from "./simulation_session";
import type { TelemetryFrame, TelemetryReading } from "./replay_file";
import { readScene, type BuildingScene } from "../map/scene_file";

type FanReading = {
  entity_id: string;
  input_point: string;
  input_value: number;
  override_enabled: boolean;
  running: boolean;
  airflow_ids: string[];
};

const READINGS_REQUEST_TIMEOUT_MS = 4000;
const SIMULATION_REQUEST_TIMEOUT_MS = 15000;

function simulationSignal(parent?: AbortSignal) {
  const timeout = AbortSignal.timeout(SIMULATION_REQUEST_TIMEOUT_MS);
  return parent ? AbortSignal.any([parent, timeout]) : timeout;
}
export const COLLECTION_FAILED = "failed";
export const COLLECTION_WAITING = "waiting_for_storage";
export const REPORT_WAITING = "waiting_for_report";
export const COLLECTION_COMPLETED = "completed";
export const PEOPLE_REPORT_ORIGIN = "operator";
export const REPORT_TEXT_LIMIT = 2000;

export class SimulationRequestError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

export type SimulationReadings = {
  confirmed: boolean;
  collection_status: typeof COLLECTION_FAILED | typeof COLLECTION_WAITING | typeof REPORT_WAITING | typeof COLLECTION_COMPLETED | null;
  frame: TelemetryFrame;
  previous_frame: TelemetryFrame | null;
  fans: FanReading[];
};

export type SimulationView = {
  scene: BuildingScene;
  input_ids: string[];
  readings: SimulationReadings;
  practice_enabled: boolean;
  collect_every_seconds: number | null;
  step_seconds?: number;
};

export type ScenarioOption = { id: string; name: string };
export type ProfileOption = { id: string; name: string; scenarios: ScenarioOption[] };
export type SimulationOptions = {
  profiles: ProfileOption[]; analysis_configurations: string[];
  fire_illustration_available?: boolean;
  automatic_analysis?: boolean;
};
export type RunStatus = "preparing" | "ready" | "idle" | "starting" | "running" | "stopping" | "completed" | "stopped" | "failed";
export type RunReport = {
  illustration?: boolean;
  id: string;
  entity_id: string;
  source: string;
  origin: "simulation" | typeof PEOPLE_REPORT_ORIGIN;
  simulation_second: number;
  observed_at: string;
  scenario_observed_at?: string | null;
  received_at: string;
  reading?: TelemetryReading | null;
  text?: string | null;
  signal?: string;
  state?: string;
  room_id?: string;
  smoke_tone?: "gray" | "white" | "black";
};
export type PeopleReportInput = {
  run_id: string;
  floor_id: string;
  room_id: string;
  text: string;
};
export type SimulationRun = {
  profile_id?: string | null;
  scenario_id?: string | null;
  run_id: string | null;
  status: RunStatus;
  incident_id?: string | null;
  incident_ids?: string[];
  watch_findings?: {room_id: string; floor_id: string; reason: string; observed_at: string | null; confirmed: boolean; episodes: number; readings: {entity_id: string; value: number; unit: string}[]}[];
  message?: string | null;
  reports?: RunReport[];
  prepared_at?: string | null;
  started_at?: string | null;
  automatic_analysis?: { status?: string; observed_at?: string; alert_at?: string; started_at?: string; finished_at?: string; message?: string };
};
export type SavedModelResponse = {
  call_id: string;
  role: string;
  resolved_model: { provider: string; model_id: string } | null;
  requested_model: { provider: string; model_id: string };
  content: string;
};
export type MeasurementGroup = {
  room_id: string; entity_id: string; point: string; quantity: string; unit: string; basis?: string;
  model_parameters?: { evidence_id: string; quantity: string; unit: string; value: number; basis?: string }[];
  samples: { evidence_id: string; simulation_second: number | null; reported_value: number; collected_at?: string;
    model_expectations?: { evidence_id: string; expected_value: number }[];
    operating_references: { evidence_id: string; reference_value: number; reported_minus_reference: number }[] }[];
};
export type EvidenceTime = { evidence_id: string; timestamp: string; clock: string; field: string };
export type AnalysisAttempt = {
  operator_evidence_times?: EvidenceTime[];
  operator_labels?: Record<string, string>;
  operator_measurements?: MeasurementGroup[];
  trace_id?: string;
  execution_id: string;
  building_id?: string | null;
  incident_id: string;
  configuration: string;
  status: string;
  outcome: string | null;
  source_assessment?: SourceAssessment | null;
  source_assessment_reason?: string | null;
  answer?: unknown;
  problems?: Record<string, unknown>[];
  model_response?: SavedModelResponse | null;
  verification_response?: SavedModelResponse | null;
};
export type SourceTimedReading = {
  simulation_second: number; simulated_observed_at: string; received_at: string;
  reading: { point: string; entity_id: string; value: number; unit: string; kind: string };
};
export type SourceAssessment = {
  assessment_readings?: SourceTimedReading[];
  assessment_reference_readings?: SourceTimedReading[];
  reference_readings?: SourceTimedReading[];
  reference_run_id?: string | null;
  selected_readings?: SourceTimedReading[];
  source: string | null;
  reading_order: string[];
  reads: number;
  rooms_to_watch: string[];
  recovered_reads: string[];
  outside_model: boolean;
};
export type AnalysisResponse = {
  status: string;
  result: AnalysisAttempt;
};

export function readAnalysisAttempt(key: string, incidentId: string, executionId: string, signal: AbortSignal) {
  return request<AnalysisAttempt>(
    "/simulation/analysis/" + encodeURIComponent(incidentId) + "/" + encodeURIComponent(executionId),
    key, { signal: simulationSignal(signal) },
  );
}

export function readAnalysisAttempts(key: string, incidentId: string, signal: AbortSignal) {
  return request<{ attempts: AnalysisAttempt[] }>(
    `/simulation/analysis/${encodeURIComponent(incidentId)}`, key, { signal: simulationSignal(signal) },
  );
}

async function request<T>(path: string, key: string, options: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...options, cache: "no-store", headers: {
      Authorization: `Bearer ${key}`,
      ...options.headers,
    },
  });
  if (key !== readSimulationSession()) throw new DOMException("The operator session changed.", "AbortError");
  if (response.status === 403) clearSimulationSession();
  if (!response.ok) {
    const result: unknown = await response.json().catch(() => null);
    const detail = result && typeof result === "object" && "detail" in result ? result.detail : null;
    const message = detail && typeof detail === "object" && "message" in detail ? detail.message : null;
    throw new SimulationRequestError(typeof detail === "string" ? detail
      : typeof message === "string" ? message : "The simulation rejected the request.", response.status);
  }
  const result = await response.json() as T;
  if (key !== readSimulationSession()) throw new DOMException("The operator session changed.", "AbortError");
  return result;
}

export function readSimulationOptions(key: string, signal?: AbortSignal) {
  return request<SimulationOptions>("/simulation/options", key, { signal: simulationSignal(signal) });
}

export function readSimulationRun(key: string, signal?: AbortSignal) {
  return request<SimulationRun>("/simulation/run", key, { signal: simulationSignal(signal) });
}

export function sendPeopleReport(key: string, report: PeopleReportInput, requestId: string) {
  return request<RunReport>("/simulation/reports", key, {
    method: "POST", signal: simulationSignal(),
    headers: { "Content-Type": "application/json", "Idempotency-Key": requestId },
    body: JSON.stringify(report),
  });
}

export function prepareSimulationRun(key: string, profileId: string, scenarioId: string) {
  return request<SimulationRun>("/simulation/prepare", key, {
    method: "POST", signal: simulationSignal(), headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile_id: profileId, scenario_id: scenarioId }),
  });
}

export function startSimulationRun(key: string, profileId: string, scenarioId: string) {
  return request<SimulationRun>("/simulation/run", key, {
    method: "POST", signal: simulationSignal(), headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile_id: profileId, scenario_id: scenarioId }),
  });
}

export function stopSimulationRun(key: string) {
  return request<SimulationRun>("/simulation/stop", key, { method: "POST", signal: simulationSignal() });
}

export function analyzeIncident(key: string, incidentId: string, configuration: string, reportId?: string) {
  return request<AnalysisResponse>("/simulation/analyze", key, {
    method: "POST", signal: AbortSignal.timeout(180000), headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ incident_id: incidentId, configuration, report_id: reportId }),
  });
}

export async function openSimulation(key: string, signal?: AbortSignal): Promise<SimulationView> {
  const result = await request<SimulationView>("/simulation", key, { signal: simulationSignal(signal) });
  return { ...result, scene: readScene(JSON.stringify(result.scene)) };
}

export function readSimulationReadings(key: string, signal: AbortSignal) {
  return request<SimulationReadings>("/simulation/readings", key, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(READINGS_REQUEST_TIMEOUT_MS)]),
  });
}

export function switchFan(key: string, id: string, running: boolean, time: number) {
  return request<SimulationReadings>(`/simulation/fans/${encodeURIComponent(id)}`, key, {
    method: "PUT",
    signal: simulationSignal(),
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ running, time_seconds: time }),
  });
}
