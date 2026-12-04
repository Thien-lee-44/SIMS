import { isHash, isId, isObject, type BuildingScene } from "../map/scene_file";

export const TEMPERATURE_READING = "temperature";
export const AIRFLOW_READING = "airflow";

type PointReading = {
  entity_id: string;
  point: string;
  value: number;
};

export type TelemetryReading = PointReading & (
  { quantity: typeof TEMPERATURE_READING; unit: "K" } | { quantity: typeof AIRFLOW_READING; unit: "kg/s" }
);

export type TelemetryFrame = {
  time_seconds: number;
  readings: TelemetryReading[];
};

export type TelemetryRun = {
  building_id: string;
  design_revision: number;
  building_hash: string;
  fmu_checksum: string;
  signal_map_checksum: string;
  run_id: string;
  step_seconds: number;
  frames: TelemetryFrame[];
};

export class ReplayFileError extends Error {}

function hasFields(value: Record<string, unknown>, fields: string[]): boolean {
  return Object.keys(value).length === fields.length
    && fields.every((field) => Object.hasOwn(value, field));
}

function isWholeNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value);
}

function isReading(value: unknown): value is TelemetryReading {
  if (!isObject(value) || !hasFields(value, ["entity_id", "point", "quantity", "unit", "value"])
      || !isId(value.entity_id) || !isId(value.point)
      || typeof value.value !== "number" || !Number.isFinite(value.value)) {
    return false;
  }
  return (value.quantity === TEMPERATURE_READING && value.unit === "K" && value.value > 0)
    || (value.quantity === AIRFLOW_READING && value.unit === "kg/s" && value.value >= 0);
}

function isFrame(value: unknown): value is TelemetryFrame {
  if (!isObject(value) || !hasFields(value, ["time_seconds", "readings"])
      || !isWholeNumber(value.time_seconds) || value.time_seconds < 0
      || !Array.isArray(value.readings) || value.readings.length === 0
      || !value.readings.every(isReading)) {
    return false;
  }
  return new Set(value.readings.map(({ point }) => point)).size === value.readings.length;
}

function isRun(value: unknown): value is TelemetryRun {
  if (!isObject(value) || !hasFields(value, [
    "building_id", "design_revision", "building_hash", "fmu_checksum", "signal_map_checksum",
    "run_id", "step_seconds", "frames",
  ]) || !isId(value.building_id) || !isId(value.run_id)
      || !isWholeNumber(value.design_revision) || value.design_revision < 1
      || !isHash(value.building_hash) || !isHash(value.fmu_checksum)
      || !isHash(value.signal_map_checksum)
      || !isWholeNumber(value.step_seconds) || value.step_seconds < 1
      || !Array.isArray(value.frames) || value.frames.length === 0
      || !value.frames.every(isFrame)) {
    return false;
  }

  const step = value.step_seconds;
  const points = value.frames[0].readings;
  return value.frames.every((frame, index) => {
    const expectedTime = index * step;
    return Number.isSafeInteger(expectedTime) && frame.time_seconds === expectedTime
      && frame.readings.length === points.length
      && frame.readings.every((reading, pointIndex) => {
        const expected = points[pointIndex];
        return reading.point === expected.point && reading.entity_id === expected.entity_id
          && reading.quantity === expected.quantity && reading.unit === expected.unit;
      });
  });
}

export function readTelemetry(text: string, scene: BuildingScene): TelemetryRun {
  const value: unknown = JSON.parse(text);
  if (!isRun(value)) {
    throw new ReplayFileError("Choose a readings file with valid units, times and source points.");
  }
  if (value.building_id !== scene.building_id || value.design_revision !== scene.design_revision
      || value.building_hash !== scene.building_hash) {
    throw new ReplayFileError("These readings belong to a different building design.");
  }
  const entityIds = new Set(scene.objects.map(({ entity_id }) => entity_id));
  if (value.frames[0].readings.some(({ entity_id }) => !entityIds.has(entity_id))) {
    throw new ReplayFileError("The readings name an object outside this scene.");
  }
  return value;
}
