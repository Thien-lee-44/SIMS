import type { ReactNode } from "react";

import { ShapeKind, type SceneObject } from "./scene_file";

const icons = {
  search: <><circle cx="10.8" cy="10.8" r="5.8" /><path d="m15 15 4.3 4.3" /></>,
  filter: <><path d="M4 6h16M7 12h10m-7 6h4" /><circle cx="8" cy="6" r="1.5" fill="white" /><circle cx="15" cy="12" r="1.5" fill="white" /></>,
  chevron: <path d="m9 6 6 6-6 6" />,
  floors: <><path d="m3 8 9-5 9 5-9 5-9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></>,
  building: <><path d="M3 21h18M6 21V4h9v17m0-11h3v11M9 8h3m-3 4h3m-3 4h3" /></>,
  room: <><rect x="4" y="4" width="16" height="16" rx="2" /><path d="M4 13h6m4 0h6m-8-9v5m0 7v4" /></>,
  corridor: <><path d="M4 19V5h5v5h6V5h5v14h-5v-5H9v5H4Z" /></>,
  stairs: <path d="M4 20h16V4h-4v4h-4v4H8v4H4v4Z" />,
  elevator: <><rect x="4" y="3" width="16" height="18" rx="2" /><path d="M12 4v16m-5-7 2-2-2-2m10 4-2-2 2-2" /></>,
  door: <><path d="M4 21h16M7 21V4h10v17m-6-8h1" /></>,
  temperature: <><path d="M10 14.2V6a2 2 0 1 1 4 0v8.2a4 4 0 1 1-4 0Z" /><path d="M12 10v7" /><circle cx="12" cy="17.5" r="1" /></>,
  air: <><path d="M3 8h11a2.5 2.5 0 1 0-2.5-2.5M2 12h16a2.5 2.5 0 1 1-2.5 2.5M5 16h5a2 2 0 1 1-2 2" /></>,
  humidity: <><path d="M12 3c2.4 3.5 6 7.6 6 11a6 6 0 1 1-12 0c0-3.4 3.6-7.5 6-11Z" /><path d="M9 14a3 3 0 0 0 3 3" /></>,
  light: <><path d="M9 18h6m-5 3h4m-5-6a5.5 5.5 0 1 1 6 0l-.5 1h-5L9 15ZM12 1v1M4 5l1 1m14 0 1-1" /></>,
  smoke: <><path d="M5 12h14l2 3H3l2-3Zm2 6h10M8 8c-1.5-1-.5-2 0-3m4 3c-1.5-1-.5-2 0-3m4 3c-1.5-1-.5-2 0-3" /></>,
  alarm: <><path d="M6 17v-5a6 6 0 0 1 12 0v5M4 17h16v3H4zM12 2v2M3.5 6l2 1.5m15-1.5-2 1.5" /></>,
  fan: <><circle cx="12" cy="12" r="2" /><path d="M11 10c-3-4-1-7 1-7 3 0 4 3 2 7m0 1c5-1 7 2 6 4-1.2 2.5-4.8 2.2-7 0m-3-2c-2 4-6 4-7 2.5-1.5-2.5 1-5 6-4.5" /></>,
  fault: <><path d="M12 3 2 20h20L12 3Zm0 6v5" /><circle cx="12" cy="17" r="0.8" /></>,
  coil: <><path d="M3 6h13a2 2 0 1 1 0 4H8a2 2 0 1 0 0 4h9a2 2 0 1 1 0 4H3M3 4v4m0 8v4" /></>,
  equipment: <><rect x="4" y="4" width="16" height="16" rx="2" /><path d="M7 8h10M7 12h5m-5 4h3m4 0h3" /></>,
  power: <><path d="m13 3-7 10h5l-1 8 8-11h-5l1-7Z" /></>,
  camera: <><rect x="3" y="7" width="14" height="11" rx="2" /><path d="m17 11 4-3v9l-4-3M7 7l1-2h5l1 2" /><circle cx="10" cy="12.5" r="2.1" /></>,
  furniture: <><path d="M3 10h18v4H3zM5 14v6m14-6v6M8 10V5h8v5" /></>,
  chair: <><path d="M7 4h10v9H7zM5 13h14v4H5zM7 17v4m10-4v4" /></>,
  settings: <><path d="m10 3-.6 2.7-2 .9-2.4-1.1L3.5 8l1.9 2v2l-2 2 1.6 2.6 2.6-.8 1.8 1 .6 2.7h3.5l.6-2.7 1.8-1 2.6.8 1.5-2.6-2-2v-2l1.9-2-1.5-2.5-2.4 1.1-2-.9-.6-2.7H10Z" /><circle cx="11.8" cy="11.2" r="3" /></>,
  close: <path d="m6 6 12 12m0-12L6 18" />,
  plus: <path d="M12 5v14M5 12h14" />,
  copy: <><rect x="8" y="8" width="11" height="12" rx="2" /><path d="M15 5a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v9a2 2 0 0 0 1 1.7" /></>,
  check: <path d="m5 12 4 4 10-10" />,
  type: <><path d="M4 4h7l9 9-7 7-9-9V4Z" /><circle cx="8" cy="8" r="1" /></>,
  position: <><path d="M5 19h14M5 19V5m0 0L2 8m3-3 3 3m11 11-3-3m3 3-3 3M5 19l8-8m0 0h-4m4 0v4" /></>,
  size: <><path d="M5 9V5h4m6 0h4v4m0 6v4h-4m-6 0H5v-4M6 18 18 6m-8 2 2 2m2 2 2 2" /></>,
  heading: <><circle cx="12" cy="12" r="8" /><path d="m15.5 8.5-2 5-5 2 2-5 5-2Z" /></>,
  mount: <><path d="M17 4v16m3-15v2m0 3v2m0 3v2M4 12h9m-3-3 3 3-3 3" /></>,
  link: <><path d="M10 8 8 6a3 3 0 0 0-4 4l3 3a3 3 0 0 0 4 0m2-2a3 3 0 0 1 4 0l3 3a3 3 0 0 1-4 4l-2-2M8 16l8-8" /></>,
  height: <><path d="M5 19h14M5 5h14m-7 2v10m-3-7 3-3 3 3m-6 4 3 3 3-3" /></>,
  readings: <><path d="M3 12h4l2-6 4 12 2-6h6" /></>,
  noReading: <><path d="M8 5.3A7.8 7.8 0 0 1 19 16m-3 2.7A7.8 7.8 0 0 1 5 8m-2-5 18 18" /></>,
  cube: <><path d="m12 3 8 4.4v9.2L12 21l-8-4.4V7.4L12 3Z" /><path d="M4 7.4 12 12l8-4.6M12 12v9" /></>,
  fit: <><path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5" /><rect x="8" y="8" width="8" height="8" rx="1" /></>,
} satisfies Record<string, ReactNode>;

export type MapIconName = keyof typeof icons;

export function MapGlyph({ name }: { name: MapIconName }) {
  return icons[name];
}

export function MapIcon({ name, className }: { name: MapIconName; className?: string }) {
  return <svg aria-hidden="true" focusable="false" data-icon={name} className={className ? `map-icon ${className}` : "map-icon"}
    viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
    strokeLinecap="round" strokeLinejoin="round">
    <MapGlyph name={name} />
  </svg>;
}

const deviceIcons: Readonly<Partial<Record<string, MapIconName>>> = {
  floor: "floors",
  room: "room",
  corridor: "corridor",
  stairwell: "stairs",
  stairs: "stairs",
  elevator: "elevator",
  elevator_shaft: "elevator",
  door: "door",
  emergency_exit: "door",
  temperature_sensor: "temperature",
  heat_detector: "temperature",
  airflow_sensor: "air",
  air_outlet: "air",
  humidity_sensor: "humidity",
  light_sensor: "light",
  ceiling_light: "light",
  smoke_detector: "smoke",
  fire_alarm_panel: "alarm",
  fire_call_point: "alarm",
  supply_fan: "fan",
  cooling_coil: "coil",
  power_panel: "power",
  backup_power: "power",
  security_camera: "camera",
  desk: "furniture",
  chair: "chair",
};

export function objectIcon(item: SceneObject): MapIconName {
  return deviceIcons[item.object_kind] ?? (item.shape.kind === ShapeKind.Space ? "room" : "equipment");
}
