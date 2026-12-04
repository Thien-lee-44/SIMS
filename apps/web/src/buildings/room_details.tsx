import { displayReading } from "../pages/display_reading";
import { ShapeKind, showName, type BuildingScene, type SceneObject } from "./map/scene_file";
import { objectInSpace } from "./map/view_options";
import type { TelemetryFrame } from "./runs/replay_file";
import type { SimulationRun } from "./runs/simulation";


export function roomObjects(scene: BuildingScene, room: SceneObject) {
  return scene.objects.filter((item) => item.shape.kind === ShapeKind.Object
    && objectInSpace(item, room) && scene.objects.filter((space) =>
      space.shape.kind === ShapeKind.Space && objectInSpace(item, space)).length === 1);
}

export function RoomDetails({ room, scene, frame, run, onLocate, onReports }: {
  room: SceneObject; scene: BuildingScene; frame?: TelemetryFrame;
  run?: SimulationRun; onReports?: () => void; onLocate: (item: SceneObject) => void;
}) {
  if (room.shape.kind !== ShapeKind.Space) return null;
  const objects = roomObjects(scene, room);
  const ids = new Set([room.entity_id, ...objects.map((item) => item.entity_id)]);
  const readings = frame?.readings.filter((reading) => ids.has(reading.entity_id)) ?? [];
  const reports = run?.reports?.filter((report) => ids.has(report.entity_id)) ?? [];
  return <section className="room-details" aria-label="Room details">
    <h3>{showName(room.entity_id)}</h3>
    <p className="room-location">{showName(room.floor_id)}</p>
    {objects.length > 0 && <><h4>Equipment</h4><ul className="compact-rows">{objects.map((item) => <li key={item.entity_id}>
      <button type="button" onClick={() => onLocate(item)}>{showName(item.entity_id)}</button>
      <span>{showName(item.object_kind)}</span>
    </li>)}</ul></>}
    {readings.length > 0 && <><h4>Readings </h4>
      <ul className="compact-rows">{readings.map((reading) => <li key={reading.point}>
        <span>{showName(reading.entity_id)}</span><strong title={String(reading.value)}>{displayReading(reading.value, reading.unit)}</strong>
      </li>)}</ul></>}
    {reports.length > 0 && <p className="room-report-count">{onReports
      ? <button type="button" onClick={onReports}>View {reports.length} room reports →</button>
      : <span>{reports.length} reports in Incident chat</span>}</p>}
  </section>;
}
