import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { navigateRecord } from "../../pages/navigation";
import { readBuildingResult } from "../../pages/operator_api";
import { ShapeKind, readScene, showName, type BuildingScene, type SceneObject } from "../map/scene_file";
import { RoomDetails, roomObjects } from "../room_details";
import type { RunReport, SimulationRun } from "../runs/simulation";
import { IncidentReportChat } from "./incident_report_chat";

const FloorPlan = lazy(() => import("../map/floor_plan"));
type SavedReports = { scene: BuildingScene; run: SimulationRun };
const empty = new Set<string>();

export function SavedReportMap({ incidentId, targetId, reportId, expectedBuildingId, active = true, onReady }: {
  incidentId: string; targetId?: string | null; reportId?: string; expectedBuildingId?: string; active?: boolean; onReady?: () => void;
}) {
  const location = useRef<HTMLElement>(null);
  const [locateCount, setLocateCount] = useState(0);
  const [saved, setSaved] = useState<SavedReports>();
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<SceneObject>();
  const [selectedReportId, setSelectedReportId] = useState(reportId);
  const [locationError, setLocationError] = useState("");
  useEffect(() => {
    const cancel = new AbortController();
    setSaved(undefined); setError(""); setSelected(undefined);
    void readBuildingResult<SavedReports>(`reports/${encodeURIComponent(incidentId)}`, cancel.signal)
      .then((value) => {
        if (cancel.signal.aborted) return;
        if (!value) { setError("No saved reports are available for this incident."); return; }
        const scene = readScene(JSON.stringify(value.scene));
        if (value.run.incident_id !== incidentId || (expectedBuildingId && scene.building_id !== expectedBuildingId)) {
          setError("The saved reports do not match the selected incident and building."); return;
        }
        setSaved({ ...value, scene });
      }).catch((cause: unknown) => {
        if (!cancel.signal.aborted) setError(cause instanceof Error ? cause.message : "Could not read saved reports.");
      });
    return () => cancel.abort();
  }, [incidentId, expectedBuildingId]);
  useEffect(() => { if (saved) onReady?.(); }, [saved, onReady]);
  useEffect(() => {
    if (!saved) return;
    setSelected(undefined); setLocationError(""); setSelectedReportId(reportId);
    const report = reportId ? saved.run.reports?.find((item) => item.id === reportId) : undefined;
    if (reportId && !report) { setLocationError("The linked report is not available in this incident."); return; }
    if (report && targetId && report.entity_id !== targetId) {
      setLocationError("The linked report and map target do not match."); return;
    }
    const id = targetId ?? report?.entity_id;
    if (!id) return;
    const target = saved.scene.objects.find((item) => item.entity_id === id);
    if (target) { setSelected(target); setLocateCount((value) => value + 1); }
    else setLocationError("The requested location is not present in this incident's checked map.");
  }, [saved, targetId, reportId]);
  useEffect(() => {
    const element = location.current;
    if (!active || !selected || !targetId || !element) return;
    // The lazy map changes the containing scroll range only after it mounts.
    const observer = new ResizeObserver(() => {
      if (!element.querySelector(".floor-plan")) return;
      element.scrollIntoView({ block: "start", behavior: "instant" });
      element.focus({ preventScroll: true });
      observer.disconnect();
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [active, selected, locateCount, targetId]);
  const containingRooms = saved && selected ? saved.scene.objects.filter((room) =>
    room.shape.kind === ShapeKind.Space && roomObjects(saved.scene, room).some((item) => item.entity_id === selected.entity_id)) : [];
  if (error) return <p role="alert">{error}</p>;
  if (!saved) return <p role="status">Loading saved reports…</p>;
  const locate = (item: SceneObject, report?: RunReport) => {
    setLocationError(""); setSelectedReportId(report?.id);
    setSelected(item); setLocateCount((value) => value + 1);
    const url = new URL(window.location.href);
    url.searchParams.set("incident", incidentId);
    url.searchParams.set("target", item.entity_id);
    if (report) url.searchParams.set("report", report.id); else url.searchParams.delete("report");
    navigateRecord(url);
  };
  return <section aria-label="Saved report locations">
    <h2>Saved reports · {showName(saved.scene.building_id)}</h2>
    {locationError && <p role="status">{locationError}</p>}
    <IncidentReportChat run={saved.run} objects={saved.scene.objects} visible={active} selectedReportId={selectedReportId} focusSelectedReport={!targetId}
      onLocate={locate} />
    {selected && <section ref={location} tabIndex={-1} aria-label="Report location">
      <h2>{showName(selected.floor_id)}</h2>
      <p><strong>{showName(selected.entity_id)}</strong></p>
      {containingRooms.length === 1 && <button type="button" onClick={() => {
        locate(containingRooms[0]);
      }}>View {showName(containingRooms[0].entity_id)} details</button>}
      <Suspense fallback={<p>Loading map…</p>}>
        <FloorPlan fitRequest={locateCount} objects={saved.scene.objects.filter((item) => item.floor_id === selected.floor_id)}
          focusId={containingRooms.length === 1 ? containingRooms[0].entity_id : selected.shape.kind === ShapeKind.Space ? selected.entity_id : null} selectedId={selected.entity_id} marked={empty} alarms={empty}
          readingIds={new Set(saved.run.reports?.flatMap((report) => report.reading ? [report.entity_id] : []))}
          onSelect={(id) => { const item = saved.scene.objects.find((value) => value.entity_id === id); if (item) locate(item); }}
          onFloor={() => {}} />
      </Suspense>
      {selected.shape.kind === ShapeKind.Space && <RoomDetails room={selected} scene={saved.scene}
        run={saved.run} frame={(() => {
          const reports = saved.run.reports?.filter((report) => report.reading) ?? [];
          const second = Math.max(...reports.map((report) => report.simulation_second));
          return reports.length ? { time_seconds: second,
            readings: reports.filter((report) => report.simulation_second === second).flatMap((report) => report.reading ? [report.reading] : []) } : undefined;
        })()} onLocate={locate} />}
    </section>}
  </section>;
}
