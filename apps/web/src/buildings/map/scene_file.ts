export const ShapeKind = {
  Floor: "floor_outline",
  Space: "space_volume",
  Object: "placed_object",
} as const;

export const SceneMount = {
  Floor: "floor",
  Wall: "wall",
  Ceiling: "ceiling",
  BelowEquipment: "under_equipment",
  Doorway: "doorway",
  InsideHousing: "inside_housing",
} as const;

export type Point3 = [number, number, number];
type Outline = [number, number][];

export type FloorShape = {
  kind: typeof ShapeKind.Floor;
  outline_xz_m: Outline;
  elevation_m: number;
  slab_depth_m: number;
};

export type SpaceShape = {
  kind: typeof ShapeKind.Space;
  outline_xz_m: Outline;
  elevation_m: number;
  floor_height_m: number;
};

export type PlacedShape = {
  kind: typeof ShapeKind.Object;
  position_m: Point3;
  size_m: Point3;
  heading_degrees: 0 | 90 | 180 | 270;
  mount: (typeof SceneMount)[keyof typeof SceneMount];
  support_id: string | null;
  air_handler_id: string | null;
};

export type SceneShape = FloorShape | SpaceShape | PlacedShape;

export type SceneObject = {
  entity_id: string;
  floor_id: string;
  object_kind: string;
  shape: SceneShape;
};

export type BuildingScene = {
  building_id: string;
  design_revision: number;
  building_hash: string;
  map_ref: {
    map_id: string;
    map_revision: string;
    value: string;
    hash_algorithm: "sha-256";
    json_format: "rfc8785";
    hash_fields: "building_map";
  };
  axes: { horizontal_axes: ["x", "z"]; vertical_axis: "y"; origin_m: Point3 };
  objects: SceneObject[];
};

const idPattern = /^[A-Za-z0-9](?:[A-Za-z0-9._:-]{0,126}[A-Za-z0-9])?$/;
const hashPattern = /^[0-9a-f]{64}$/;

export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isId(value: unknown): value is string {
  return typeof value === "string" && idPattern.test(value);
}

export function isHash(value: unknown): value is string {
  return typeof value === "string" && hashPattern.test(value);
}

function isCoordinate(value: unknown): value is number {
  return typeof value === "number" && Math.abs(value) <= Number.MAX_SAFE_INTEGER;
}

function isPoint(value: unknown, length: number): boolean {
  return Array.isArray(value) && value.length === length && value.every(isCoordinate);
}

function isPlacedShape(shape: Record<string, unknown>): boolean {
  return isPoint(shape.position_m, 3)
    && Array.isArray(shape.size_m) && shape.size_m.length === 3
    && shape.size_m.every((dimension) => isCoordinate(dimension) && dimension > 0)
    && (shape.heading_degrees === 0 || shape.heading_degrees === 90
      || shape.heading_degrees === 180 || shape.heading_degrees === 270)
    && (shape.mount === SceneMount.Floor || shape.mount === SceneMount.Wall || shape.mount === SceneMount.Ceiling
      || shape.mount === SceneMount.BelowEquipment || shape.mount === SceneMount.Doorway || shape.mount === SceneMount.InsideHousing)
    && (shape.mount === SceneMount.BelowEquipment ? isId(shape.support_id) : shape.support_id === null)
    && (shape.mount === SceneMount.InsideHousing ? isId(shape.air_handler_id) : shape.air_handler_id === null);
}

function isSceneObject(value: unknown): value is SceneObject {
  if (!isObject(value) || !isId(value.entity_id) || !isId(value.floor_id)
      || !isId(value.object_kind) || !isObject(value.shape)) {
    return false;
  }
  const shape = value.shape;
  if (shape.kind === ShapeKind.Object) return isPlacedShape(shape);
  if (!Array.isArray(shape.outline_xz_m) || shape.outline_xz_m.length < 3
      || !shape.outline_xz_m.every((point) => isPoint(point, 2))
      || !isCoordinate(shape.elevation_m)) {
    return false;
  }
  if (shape.kind === ShapeKind.Floor) {
    return value.entity_id === value.floor_id && value.object_kind === "floor"
      && isCoordinate(shape.slab_depth_m) && shape.slab_depth_m > 0;
  }
  return shape.kind === ShapeKind.Space
    && isCoordinate(shape.floor_height_m) && shape.floor_height_m > 0;
}

function isScene(value: unknown): value is BuildingScene {
  if (!isObject(value) || !isId(value.building_id) || !isHash(value.building_hash)
      || typeof value.design_revision !== "number" || !Number.isSafeInteger(value.design_revision)
      || value.design_revision < 1 || !isObject(value.map_ref)
      || value.map_ref.map_id !== value.building_id || !isHash(value.map_ref.value)
      || value.map_ref.map_revision !== String(value.design_revision)
      || value.map_ref.hash_algorithm !== "sha-256" || value.map_ref.json_format !== "rfc8785"
      || value.map_ref.hash_fields !== "building_map"
      || !isObject(value.axes) || !Array.isArray(value.axes.horizontal_axes)
      || value.axes.horizontal_axes.length !== 2 || value.axes.horizontal_axes[0] !== "x"
      || value.axes.horizontal_axes[1] !== "z" || value.axes.vertical_axis !== "y"
      || !isPoint(value.axes.origin_m, 3)
      || !Array.isArray(value.objects) || !value.objects.every(isSceneObject)) {
    return false;
  }

  const objects: SceneObject[] = value.objects;
  const byId = new Map(objects.map((item) => [item.entity_id, item]));
  if (byId.size !== objects.length || byId.has(value.building_id)) {
    return false;
  }
  return objects.length > 0 && objects.every((item) => {
    if (byId.get(item.floor_id)?.shape.kind !== ShapeKind.Floor) return false;
    if (item.shape.kind !== ShapeKind.Object) return true;
    const { support_id, air_handler_id } = item.shape;
    if (support_id !== null) {
      const support = byId.get(support_id);
      if (support?.floor_id !== item.floor_id || support.entity_id === item.entity_id
          || support.shape.kind !== ShapeKind.Object) return false;
    }
    if (air_handler_id === null) return true;
    const handler = byId.get(air_handler_id);
    return handler?.object_kind === "air_handler" && handler.floor_id === item.floor_id
      && handler.entity_id !== item.entity_id && handler.shape.kind === ShapeKind.Object;
  });
}

export function readScene(text: string): BuildingScene {
  const value: unknown = JSON.parse(text);
  if (!isScene(value)) {
    throw new Error("Choose a building scene exported by SIMS.");
  }
  return value;
}

export function showName(id: string): string {
  const words = id.replace(/[_-]+/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}
