import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { SavedIncidentPicker } from "../../pages/saved_incidents";
import { revealRecord, returnToRecord } from "../../pages/record_details";
import { SavedReportMap } from "./saved_report_map";

export function SavedIncidentReports({ buildingId, activeIncidentId, children }: {
  buildingId: string; activeIncidentId?: string | null; children: ReactNode;
}) {
  const [incidentId, setIncidentId] = useState("");
  const [opened, setOpened] = useState<{ id: string; rowId: string; click: number }>();
  const heading = useRef<HTMLHeadingElement>(null);
  const ready = useCallback(() => {
    if (opened?.id === incidentId) requestAnimationFrame(() => revealRecord(heading.current));
  }, [opened, incidentId]);
  useEffect(() => { if (incidentId === activeIncidentId) ready(); }, [incidentId, activeIncidentId, ready]);
  return <>
    <SavedIncidentPicker buildingId={buildingId} selectedId={incidentId} onSelect={setIncidentId}
      activeIncidentId={activeIncidentId} onOpen={(id, rowId) => setOpened((last) => ({ id, rowId, click: (last?.click ?? 0) + 1 }))} />
    {incidentId && <section className="selected-incident-details" aria-label="Selected incident reports">
      <div className="detail-heading"><h2 ref={heading} tabIndex={-1}>{incidentId === activeIncidentId ? "Current run reports" : "Saved incident reports"}</h2>
        {opened?.id === incidentId && <button type="button" className="detail-back" onClick={() => returnToRecord(opened.rowId)}>← Back to incident</button>}
      </div>
      {incidentId === activeIncidentId ? children
        : <SavedReportMap key={incidentId} incidentId={incidentId} expectedBuildingId={buildingId} onReady={ready} />}
    </section>}
  </>;
}
