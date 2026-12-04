import type { CSSProperties } from "react";

import { MapIcon } from "./map_icon";
import type { EquipmentIssue, FanMotion, SmokeReport } from "./scene_effects";
import type { MapPoint } from "./view_options";

export type SmokeShape = { id: string; outline: MapPoint[] };

export function ReportedSmoke({ shapes, reports }: {
  shapes: SmokeShape[];
  reports: ReadonlyMap<string, SmokeReport>;
}) {
  return shapes.map(({ id, outline }) => {
    const report = reports.get(id);
    if (!report) return null;
    const left = Math.min(...outline.map(([x]) => x));
    const top = Math.min(...outline.map(([, y]) => y));
    const width = Math.max(...outline.map(([x]) => x)) - left;
    const height = Math.max(...outline.map(([, y]) => y)) - top;
    if (width < 2 || height < 2) return null;
    const points = outline.map(([x, y]) => `${x - left}px ${y - top}px`).join(", ");
    return <div key={report.eventId} className={`reported-smoke smoke-${report.tone}`}
      data-space={id} aria-hidden="true" style={{ left, top, width, height, clipPath: `polygon(${points})` }}>
      <span />
    </div>;
  });
}

export function EquipmentMark({ fan, issue }: { fan?: FanMotion; issue?: EquipmentIssue }) {
  const speed = fan?.rate ?? 0;
  // Match the icon's pace to the airflow or recorded fan setting.
  const style = speed > 0 ? { "--fan-turn": `${1 / speed}s` } as CSSProperties : undefined;
  return <span className="equipment-mark" data-fan-state={fan?.status} aria-hidden="true">
    {fan && <span className={speed > 0 ? "fan-turning" : undefined} style={style}><MapIcon name="fan" /></span>}
    {issue && <span className="fault-mark"><MapIcon name="fault" /></span>}
  </span>;
}
