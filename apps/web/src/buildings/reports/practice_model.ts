import { TEMPERATURE_READING, type TelemetryFrame } from "../runs/replay_file";
import { SceneMount, ShapeKind, isId, isObject, type BuildingScene, type PlacedShape, type Point3, type SceneObject, type SpaceShape } from "../map/scene_file";

export const SMOKE_DETECTED = "smoke_detected";
export type SmokeTone = "gray" | "white" | "black";

type PracticeDevice = {
  id: string;
  space: string;
  kind: string;
  offset: [number, number];
  height: number | "ceiling";
  size: PlacedShape["size_m"];
  mount: PlacedShape["mount"];
  heading?: PlacedShape["heading_degrees"];
};

type RoomSettings = {
  space: string;
  temperature: string;
  humidity: string;
  light: string;
  lamp: string;
  dewPoint: number;
  daylight: number;
  lumens: number;
  lightFraction: number;
  exampleTemperature: number;
};

type Report = {
  id?: string;
  title?: string;
  object: string;
  space: string;
  second: number;
  observedSecond?: number;
  signal: string;
  state: string;
  modality?: "sensor" | "field_report";
  source?: { id: string; name: string };
  target?: string;
  observedSpace?: string;
  text?: string;
  temperatureC?: number;
  smokeTone?: SmokeTone;
  readingIds?: string[];
};

export type PracticeCase = {
  id: string;
  title: string;
  reports: Report[];
};

export type PracticePlan = {
  building: string;
  alarmPanel: string;
  devices: PracticeDevice[];
  rooms: RoomSettings[];
  cases: PracticeCase[];
};

export type PracticeEvent = {
  event_id: string;
  sequence: number;
  event_type: "evidence_injection";
  received_offset_ms: number;
  evidence_input: {
    evidence_id: string;
    source_id: string;
    modality: "sensor" | "field_report";
    observed_offset_ms: number;
    entity_refs: string[];
    payload: { signal: Report["signal"]; state: Report["state"]; text?: string; value_c?: number };
    raw_ref: string;
    processing_steps: { operation: string; producer: string }[];
  };
};

export type ShownPracticeReport = {
  event: PracticeEvent;
  objectId: string;
  title?: string;
  sourceName?: string;
  readingIds?: string[];
  smokeTone?: SmokeTone;
};

export type PracticeScene = {
  objects: SceneObject[];
  devices: Map<string, PracticeDevice>;
  rooms: Map<string, RoomSettings & { area: number }>;
  cases: PracticeCase[];
  alarmPanel: string;
};

export type PracticeState = {
  caseId: string;
  reportCount: number;
};

const milliseconds = 1000;

function isNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function readPracticePlan(text: string): PracticePlan {
  const value: unknown = JSON.parse(text);
  if (!isObject(value) || !isId(value.building) || !isId(value.alarmPanel)
      || !Array.isArray(value.devices) || !value.devices.every((device: unknown) => isObject(device)
        && isId(device.id) && isId(device.space) && isId(device.kind)
        && Array.isArray(device.offset) && device.offset.length === 2 && device.offset.every(isNumber)
        && (isNumber(device.height) || device.height === "ceiling")
        && Array.isArray(device.size) && device.size.length === 3 && device.size.every((size: unknown) => isNumber(size) && size > 0)
        && Object.values(SceneMount).some((mount) => mount === device.mount)
        && (device.heading === undefined || device.heading === 0 || device.heading === 90
          || device.heading === 180 || device.heading === 270))
      || !Array.isArray(value.rooms) || !value.rooms.every((room: unknown) => isObject(room)
        && [room.space, room.temperature, room.humidity, room.light, room.lamp].every(isId)
        && [room.dewPoint, room.daylight, room.lumens, room.lightFraction, room.exampleTemperature].every(isNumber))
      || !Array.isArray(value.cases) || !value.cases.every((practiceCase: unknown) => isObject(practiceCase)
        && isId(practiceCase.id) && typeof practiceCase.title === "string"
        && Array.isArray(practiceCase.reports) && practiceCase.reports.every((report: unknown) => isObject(report)
          && isId(report.object) && isId(report.space)
          && (report.id === undefined || isId(report.id))
          && (report.title === undefined || typeof report.title === "string")
          && (report.target === undefined || isId(report.target))
          && (report.observedSpace === undefined || isId(report.observedSpace))
          && isNumber(report.second) && report.second >= 0
          && typeof report.signal === "string" && typeof report.state === "string"
          && (report.observedSecond === undefined || isNumber(report.observedSecond))
          && (report.source === undefined || (isObject(report.source) && isId(report.source.id)
            && typeof report.source.name === "string"))
          && (report.modality === undefined || report.modality === "sensor" || report.modality === "field_report")
          && (report.temperatureC === undefined || isNumber(report.temperatureC))
          && (report.smokeTone === undefined || report.smokeTone === "gray"
            || report.smokeTone === "white" || report.smokeTone === "black")
          && (report.readingIds === undefined || (Array.isArray(report.readingIds) && report.readingIds.every(isId)))))) {
    throw new Error("The practice data needs valid devices, rooms and reports.");
  }
  return value as unknown as PracticePlan;
}

function place(device: PracticeDevice, space: SceneObject & { shape: SpaceShape }): SceneObject & { shape: PlacedShape } {
  const { outline_xz_m: outline, elevation_m: floor, floor_height_m: height } = space.shape;
  const xs = outline.map(([x]) => x);
  const zs = outline.map(([, z]) => z);
  const left = Math.min(...xs), back = Math.min(...zs);
  return {
    entity_id: device.id, floor_id: space.floor_id, object_kind: device.kind,
    shape: {
      kind: ShapeKind.Object,
      position_m: [
        left + device.offset[0],
        floor + (device.height === "ceiling" ? height - device.size[1] : device.height),
        back + device.offset[1],
      ],
      size_m: device.size,
      mount: device.mount,
      heading_degrees: device.heading ?? 0,
      support_id: null,
      air_handler_id: null,
    },
  };
}

function inSpace([x, , z]: Point3, space: SpaceShape): boolean {
  const points = space.outline_xz_m;
  let inside = false;
  for (let index = 0; index < points.length; index += 1) {
    const [a, b] = points[index];
    const [c, d] = points[(index + 1) % points.length];
    if ((b > z) !== (d > z) && x < a + (c - a) * (z - b) / (d - b)) inside = !inside;
  }
  return inside;
}

function belongsTo(item: SceneObject | undefined, space: SceneObject | undefined): boolean {
  return Boolean(item && item.floor_id === space?.floor_id && (
    item === space || (space.shape.kind === ShapeKind.Space && item.shape.kind === ShapeKind.Object
      && inSpace(item.shape.position_m, space.shape))
  ));
}

export function openPractice(scene: BuildingScene | null, plan: PracticePlan): PracticeScene | undefined {
  if (scene?.building_id !== plan.building) return;
  const known = new Map(scene.objects.map((item) => [item.entity_id, item]));
  const devices = new Map<string, PracticeDevice>();
  const rooms = new Map<string, RoomSettings & { area: number }>();
  const objects: SceneObject[] = [];
  for (const device of plan.devices) {
    const space = known.get(device.space);
    if (known.has(device.id) || space?.shape.kind !== ShapeKind.Space) continue;
    const object = place(device, { ...space, shape: space.shape });
    if (!inSpace(object.shape.position_m, space.shape)) continue;
    devices.set(device.id, device);
    known.set(device.id, object);
    objects.push(object);
  }
  for (const settings of plan.rooms) {
    const space = known.get(settings.space);
    const temperatureDevice = known.get(settings.temperature);
    if (space?.shape.kind !== ShapeKind.Space || temperatureDevice?.object_kind !== "temperature_sensor"
        || !belongsTo(temperatureDevice, space)
        || ![settings.humidity, settings.light, settings.lamp].every((id) => devices.get(id)?.space === settings.space)) continue;
    const points = space.shape.outline_xz_m;
    const area = Math.abs(points.reduce((sum, [x, z], index) => {
      const [nextX, nextZ] = points[(index + 1) % points.length];
      return sum + x * nextZ - z * nextX;
    }, 0)) / 2;
    if (area > 0) rooms.set(settings.space, { ...settings, area });
  }
  const cases = plan.cases.filter(({ reports }) => reports.every(({ object, space, target, observedSpace, readingIds }) => {
    const place = known.get(space);
    const observed = observedSpace ? known.get(observedSpace) : undefined;
    return belongsTo(known.get(object), place) && (!target || belongsTo(known.get(target), place))
      && (!observedSpace || (observed?.shape.kind === ShapeKind.Space && observed.floor_id === place?.floor_id))
      && (!readingIds || readingIds.every((id) => belongsTo(known.get(id), observed ?? place)));
  }));
  if (!known.has(plan.alarmPanel)) return;
  return { objects, devices, rooms, cases, alarmPanel: plan.alarmPanel };
}

export function practiceEvents(active: PracticeCase): PracticeEvent[] {
  return active.reports.map((report, index) => {
    const time = report.second * milliseconds;
    const id = report.id ?? `${report.object}_${report.state}`;
    const source = report.source?.id ?? report.object;
    const refs = [report.space, report.object];
    if (report.target) refs.push(report.target);
    if (report.observedSpace) refs.push(report.observedSpace);
    return {
      event_id: `deliver_${id}`,
      sequence: index + 1,
      event_type: "evidence_injection",
      received_offset_ms: time,
      evidence_input: {
        evidence_id: id,
        source_id: source,
        modality: report.modality ?? "sensor",
        observed_offset_ms: (report.observedSecond ?? report.second) * milliseconds,
        entity_refs: [...new Set(refs)],
        payload: {
          signal: report.signal, state: report.state,
          ...(report.text !== undefined && { text: report.text }),
          ...(report.temperatureC !== undefined && { value_c: report.temperatureC }),
        },
        raw_ref: `simulation:${active.id}/${source}/${id}`,
        processing_steps: [{ operation: "read_practice_report", producer: "building_viewer" }],
      },
    };
  });
}

export function showPracticeReports(active: PracticeCase, count: number): ShownPracticeReport[] {
  return practiceEvents(active).slice(0, count).map((event, index) => {
    const report = active.reports[index];
    return {
      event, objectId: report.object, title: report.title, sourceName: report.source?.name, readingIds: report.readingIds,
      smokeTone: report.smokeTone,
    };
  });
}

export function alarmObjects(reports: ShownPracticeReport[], panel: string): ReadonlySet<string> {
  const ids = new Set<string>();
  for (const { event: { evidence_input: evidence } } of reports) {
    if (evidence.payload.signal === SMOKE_DETECTED && evidence.payload.state === "alarm") {
      evidence.entity_refs.forEach((id) => ids.add(id));
      ids.add(panel);
    }
  }
  return ids;
}

export function roomReadings(
  room: RoomSettings & { area: number }, frame: TelemetryFrame | undefined, lightOn: boolean,
) {
  const measured = frame?.readings.find((item) => item.entity_id === room.temperature && item.quantity === TEMPERATURE_READING);
  const temperature = measured ? measured.value - 273.15 : room.exampleTemperature;
  const pressure = (value: number) => Math.exp(17.67 * value / (value + 243.5));
  return {
    temperature,
    measured: measured ? frame?.time_seconds : undefined,
    humidity: 100 * pressure(Math.min(room.dewPoint, temperature)) / pressure(temperature),
    light: room.daylight + (lightOn ? room.lumens * room.lightFraction / room.area : 0),
  };
}
