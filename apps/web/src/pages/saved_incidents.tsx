import { vietnamTime } from "./display_time";
import { useEffect, useId, useState } from "react";
import { showName } from "../buildings/map/scene_file";
import { readSimulationSession } from "../buildings/runs/simulation_session";
import { readBuildingResult } from "./operator_api";

type SavedIncident = {
  incident_id: string; building_id: string; building_run_id: string;
  latest_report_at: string; attempt_count: number;
};
type IncidentPage = { items: SavedIncident[]; has_more: boolean };
const PAGE_SIZE = 20;

export function SavedIncidentPicker({ selectedId, onSelect, buildingId = "", analysedOnly = false,
  activeIncidentId, linkedRunId = "", linkedIncidentId = "", onOpen }: {
  selectedId: string; onSelect: (id: string) => void; buildingId?: string; analysedOnly?: boolean;
  activeIncidentId?: string | null; linkedRunId?: string; linkedIncidentId?: string; onOpen?: (id: string, rowId: string) => void;
}) {
  const rowPrefix = useId();
  const open = (id: string, rowId: string) => { onSelect(id); onOpen?.(id, rowId); };
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [items, setItems] = useState<SavedIncident[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  useEffect(() => {
    const cancel = new AbortController();
    setLoading(true); setItems([]); setError(""); setHasMore(false);
    onSelect("");
    const timer = setTimeout(() => {
      const query = new URLSearchParams({
        limit: String(PAGE_SIZE), offset: String(offset), search: search.trim(),
        building_id: buildingId, analysed_only: String(analysedOnly),
        run_id: linkedRunId, incident_id: linkedIncidentId,
      });
      void readBuildingResult<IncidentPage>("incidents?" + query, cancel.signal).then((result) => {
        if (cancel.signal.aborted) return;
        if (!result) throw new Error(readSimulationSession()
          ? "Saved incident listing is not available on this viewer."
          : "Select Sign in to view saved records. This tab uses one session for Admin, Logs and Incident chat.");
        setItems(result.items); setHasMore(result.has_more);
        onSelect(linkedIncidentId ? result.items.find((item) => item.incident_id === linkedIncidentId)?.incident_id ?? ""
          : !search && !offset && activeIncidentId ? activeIncidentId
          : linkedRunId && result.items.length !== 1 ? "" : result.items[0]?.incident_id ?? "");
      }).catch((cause: unknown) => {
        if (!cancel.signal.aborted) setError(cause instanceof Error ? cause.message : "Saved incidents could not be read.");
      }).finally(() => { if (!cancel.signal.aborted) setLoading(false); });
    }, 250);
    return () => { clearTimeout(timer); cancel.abort(); };
  }, [buildingId, analysedOnly, activeIncidentId, linkedRunId, linkedIncidentId, offset, search, onSelect]);
  return <section className="saved-incidents" aria-label="Saved incidents">
    <div className="record-controls"><label>Find incident or building<input type="search" value={search}
      onChange={(event) => { setSearch(event.target.value); setOffset(0); }} placeholder="Incident ID or building ID" /></label></div>
    {loading ? <p role="status">Loading saved incidents…</p> : error ? <p role="alert">{error}</p>
      : <><div className="building-analysis-list">
        {activeIncidentId && <button type="button" id={rowPrefix + "-current-" + activeIncidentId} aria-pressed={selectedId === activeIncidentId}
          onClick={() => open(activeIncidentId, rowPrefix + "-current-" + activeIncidentId)}>Current run</button>}
        {items.map((item) => <button type="button" id={rowPrefix + "-" + item.incident_id} key={item.incident_id}
          aria-pressed={selectedId === item.incident_id} onClick={() => open(item.incident_id, rowPrefix + "-" + item.incident_id)}>
          <strong>{showName(item.building_id)}</strong><code>{item.incident_id}</code>
          <span>{item.attempt_count} analyses · Last report: {vietnamTime(item.latest_report_at)}</span>
        </button>)}
        {!items.length && <p>No saved incidents match this selection in this viewer.</p>}
      </div><div className="operator-paging">
        <button type="button" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Previous incidents</button>
        <button type="button" disabled={!hasMore} onClick={() => setOffset(offset + PAGE_SIZE)}>Next incidents</button>
      </div></>}
  </section>;
}
