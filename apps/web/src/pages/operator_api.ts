import { clearSimulationSession, readSimulationSession, saveSimulationSession } from "../buildings/runs/simulation_session";

export type OperatorLog = {
  event_id: string; logged_at: string; severity_text: string; component: string;
  event_name: string; stage: string; run_id?: string; incident_id?: string;
  sims_trace_id?: string; outcome?: string; duration_ms?: number; error_code?: string;
};

export type OperatorReview = {
  run_id: string; baseline: string; case_id: string; status: string; final_outcome: string | null;
  condition: string; scenario_input_id: string; repetition: number;
  accepted_output: unknown | null; unaccepted_structured_candidate: unknown | null;
  structured_output_unavailable_reason?: string | null; semantic_verifier?: unknown;
  recorded_source_observations?: unknown; grounded_handoff_summary?: unknown;
  grounded_handoff_unavailable_reason?: string | null;
};

function accessKey(): string | null {
  return readSimulationSession();
}

export async function readOperator<T>(resource: string, signal: AbortSignal): Promise<T> {
  const key = accessKey();
  if (!key) throw new Error("Sign in to view saved records.");
  const response = await fetch(`/internal/operator/${resource}`, {
    headers: { Authorization: `Bearer ${key}` }, signal, cache: "no-store",
  });
  if (key !== accessKey()) throw new DOMException("The operator session changed.", "AbortError");
  if (!response.ok) {
    if (response.status === 403) {
      clearSimulationSession();
      throw new Error("Access to these records was denied.");
    }
    if (response.status === 404) throw new Error(resource.startsWith("reviews/")
      ? "No saved agent review exists for this run."
      : "The saved record route is not available on this server.");
    if (response.status === 409) throw new Error("The saved records contain invalid data. Check the original source.");
    if (response.status === 503) throw new Error("The saved record source is unavailable. Check the operator service settings.");
    throw new Error(`The record request failed (${response.status}).`);
  }
  const result = await response.json() as T;
  if (key !== accessKey()) throw new DOMException("The operator session changed.", "AbortError");
  return result;
}

export async function readBuildingResult<T>(resource: string, signal: AbortSignal): Promise<T | null> {
  const key = accessKey();
  if (!key) return null;
  const response = await fetch(`/simulation/${resource}`, {
    headers: { Authorization: `Bearer ${key}` }, signal, cache: "no-store",
  });
  if (key !== accessKey()) throw new DOMException("The operator session changed.", "AbortError");
  if (response.status === 404) throw new Error("This saved record is not available in the connected workspace.");
  if (response.status === 403) {
    clearSimulationSession();
    throw new Error("Access to the building results was denied.");
  }
  if (response.status === 409) throw new Error(resource.startsWith("reports/")
    ? "The saved report map is unavailable because its model or map does not match this workspace."
    : "The saved analysis could not be validated against its original records.");
  if (!response.ok) throw new Error(`Building results could not be read (${response.status}).`);
  const result = await response.json() as T;
  if (key !== accessKey()) throw new DOMException("The operator session changed.", "AbortError");
  return result;
}


export async function signInOperator(key: string, signal: AbortSignal): Promise<void> {
  const previous = readSimulationSession();
  const response = await fetch("/internal/operator/session", {
    headers: { Authorization: "Bearer " + key }, signal, cache: "no-store",
  });
  if (signal.aborted || readSimulationSession() !== previous) {
    throw new DOMException("The operator session changed.", "AbortError");
  }
  if (!response.ok) throw new Error(response.status === 403
    ? "The access key was not accepted by this app."
    : "Sign-in is not available on this server.");
  const result: unknown = await response.json();
  if (signal.aborted || readSimulationSession() !== previous) {
    throw new DOMException("The operator session changed.", "AbortError");
  }
  if (!result || typeof result !== "object" || !("authenticated" in result) || result.authenticated !== true) {
    throw new Error("The app did not confirm sign-in.");
  }
  saveSimulationSession(key);
}
