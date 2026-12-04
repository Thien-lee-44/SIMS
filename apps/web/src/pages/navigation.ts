export const pages = [
  { id: "home", label: "Home", title: "Building incident management" },
  { id: "about", label: "About", title: "About SIMS" },
  { id: "building", label: "Building", title: "Building map" },
  { id: "logs", label: "Logs", title: "System logs" },
  { id: "admin", label: "Admin", title: "Agent response review" },
] as const;
export type Page = typeof pages[number]["id"];

export type RecordLocation = {
  run?: string; incident?: string; execution?: string; report?: string; target?: string;
  event?: string; at?: string;
};

export function readRecordLocation(search: string): RecordLocation {
  const query = new URLSearchParams(search);
  return Object.fromEntries(["run", "incident", "execution", "report", "target", "event", "at"]
    .flatMap((key) => query.get(key) ? [[key, query.get(key)!]] : []));
}

// Query routes also work when the operator serves the app with StaticFiles.
export function pageUrl(page: Page, records: RecordLocation = {}): string {
  const query = new URLSearchParams({ page });
  for (const [name, value] of Object.entries(records)) if (value) query.set(name, value);
  return "/?" + query;
}

export const LOG_HISTORY_MINUTES = 43200;
export function logMinutes(at?: string, now = Date.now()): string {
  const time = at ? Date.parse(at) : NaN;
  return String(Number.isFinite(time)
    ? Math.min(LOG_HISTORY_MINUTES, Math.max(1440, Math.ceil((now - time) / 60000) + 5)) : 1440);
}

export const RECORD_NAVIGATION_EVENT = "sims-record-navigation";
export function navigateRecord(url: URL) {
  if (url.origin !== window.location.origin) throw new Error("Record navigation must stay in this app.");
  history.pushState(null, "", url.pathname + url.search);
  window.dispatchEvent(new Event(RECORD_NAVIGATION_EVENT));
}
