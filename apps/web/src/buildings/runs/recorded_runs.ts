import { readTelemetry, ReplayFileError, type TelemetryRun } from "./replay_file";
import { isId, isObject, showName, type BuildingScene } from "../map/scene_file";

type ControlSample = { value: number; enabled: boolean; applied?: number };
export type RecordedControl = {
  entityId: string;
  quantity: string;
  unit: string;
  point: string;
  appliedPoint: string;
  normal: number;
  samples: (ControlSample | undefined)[];
};

export type RecordedRun = {
  name: string;
  readings: TelemetryRun;
  controls: RecordedControl[];
};

function numberInRange(value: unknown, minimum: number, maximum: number): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= minimum && value <= maximum;
}

async function readControls(mapFile: File, replyFile: File, run: TelemetryRun, scene: BuildingScene) {
  const bytes = await mapFile.arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const checksum = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
  if (checksum !== run.signal_map_checksum) {
    throw new ReplayFileError("The signal map does not match the readings file.");
  }
  const map: unknown = JSON.parse(new TextDecoder().decode(bytes));
  const replies: unknown = JSON.parse(await replyFile.text());
  if (!isObject(map) || map.building_id !== scene.building_id
      || map.design_revision !== scene.design_revision || map.building_hash !== scene.building_hash
      || !Array.isArray(map.inputs) || !Array.isArray(replies)
      || replies.length !== run.frames.length || !replies.every((reply, index) => {
        if (!isObject(reply) || reply.time !== run.frames[index].time_seconds) return false;
        return run.frames[index].readings.every((reading) => reply[reading.point] === reading.value);
      })) {
    throw new ReplayFileError("The simulator replies do not match the recorded readings.");
  }

  const entityIds = new Set(scene.objects.map(({ entity_id }) => entity_id));
  const controls: RecordedControl[] = [];
  const points = new Set<string>();
  for (const input of map.inputs) {
    if (!isObject(input) || !isId(input.entity_id) || !entityIds.has(input.entity_id)
        || !isId(input.quantity) || !isId(input.point) || !isId(input.activation_point)
        || !isId(input.applied_point) || typeof input.unit !== "string"
        || typeof input.min !== "number" || typeof input.max !== "number"
        || !numberInRange(input.normal, input.min, input.max) || points.has(input.point)) {
      throw new ReplayFileError("The signal map has an invalid simulator control.");
    }
    points.add(input.point);
    const point = input.point, activation = input.activation_point, applied = input.applied_point;
    const minimum = input.min, maximum = input.max;
    const samples = replies.map((reply: Record<string, unknown>) => {
      const value = reply[point], enabled = reply[activation], feedback = reply[applied];
      if (!numberInRange(value, minimum, maximum)
          || (enabled !== true && enabled !== false && enabled !== 0 && enabled !== 1)) return undefined;
      return {
        value, enabled: enabled === true || enabled === 1,
        applied: numberInRange(feedback, minimum, maximum) ? feedback : undefined,
      };
    });
    controls.push({
      entityId: input.entity_id, quantity: input.quantity, unit: input.unit, point,
      appliedPoint: applied, normal: input.normal, samples,
    });
  }
  return controls;
}

export async function readRunFolder(files: File[], scene: BuildingScene): Promise<RecordedRun[]> {
  const byPath = new Map(files.map((file) => [file.webkitRelativePath || file.name, file]));
  const runs = [];
  for (const [path, file] of [...byPath].sort(([left], [right]) => left.localeCompare(right))) {
    if (file.name !== "readings.json") continue;
    const folder = path.slice(0, path.length - file.name.length);
    const readings = readTelemetry(await file.text(), scene);
    const map = byPath.get(folder + "simulator/signal_map.json");
    const replies = byPath.get(folder + "simulator/replies.json");
    const name = folder.split("/").filter(Boolean).at(-1) ?? readings.run_id;
    runs.push({
      name: showName(name),
      readings,
      controls: map && replies ? await readControls(map, replies, readings, scene) : [],
    });
  }
  if (runs.length === 0) throw new ReplayFileError("Choose a folder that contains recorded readings.");
  if (new Set(runs.map((run) => run.readings.run_id)).size !== runs.length) {
    throw new ReplayFileError("Keep one folder for each recorded run.");
  }
  return runs;
}

export function changedControls(run: RecordedRun): RecordedControl[] {
  return run.controls.filter((control) => control.samples.some((sample) => (
    sample?.enabled && sample.value !== control.normal
  )));
}
