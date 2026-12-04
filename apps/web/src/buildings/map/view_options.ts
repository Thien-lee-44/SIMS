import { ShapeKind, type SceneObject } from "./scene_file";

export const WHOLE_BUILDING = "*";
export const TOP_CORNER = "top";

export const CORNERS = {
  front_left: "Front left",
  front_right: "Front right",
  back_left: "Back left",
  back_right: "Back right",
  [TOP_CORNER]: "Top view",
} as const;

export const Wall = {
  Cutaway: "cutaway",
  Glass: "glass",
  Solid: "solid",
} as const;

export const WALL_STYLES = {
  [Wall.Cutaway]: "Cutaway",
  [Wall.Glass]: "Glass",
  [Wall.Solid]: "Solid walls",
} as const;

export type Corner = keyof typeof CORNERS;
export type WallStyle = keyof typeof WALL_STYLES;
export type MapPoint = [number, number];

export const LOW_WALL_HEIGHT = 0.32;

export const CORNER_DIRECTION: Record<Exclude<Corner, typeof TOP_CORNER>, MapPoint> = {
  front_left: [-1, -1],
  front_right: [1, -1],
  back_left: [-1, 1],
  back_right: [1, 1],
};

export function outlineWinding(outline: MapPoint[]) {
  return Math.sign(outline.reduce((area, [x, z], index) => {
    const [nextX, nextZ] = outline[(index + 1) % outline.length];
    return area + x * nextZ - nextX * z;
  }, 0));
}

export function wallFacesViewer([x, z]: MapPoint, [nextX, nextZ]: MapPoint, winding: number, [viewX, viewZ]: MapPoint) {
  return winding * ((nextZ - z) * viewX - (nextX - x) * viewZ) > 0.001;
}

export function lowerNearWall(style: WallStyle, whole: boolean) {
  return style === Wall.Cutaway || (style === Wall.Solid && !whole);
}

export function wallColor([x, z]: MapPoint, [nextX, nextZ]: MapPoint) {
  return Math.abs(nextX - x) > Math.abs(nextZ - z) ? "#b0c2d8" : "#8a9fb9";
}

export function objectInSpace(item: SceneObject, room: SceneObject, includeWallEdge = false): boolean {
  if (item.floor_id !== room.floor_id || item.shape.kind !== ShapeKind.Object || room.shape.kind !== ShapeKind.Space) {
    return false;
  }
  const [x, , z] = item.shape.position_m;
  const outline = room.shape.outline_xz_m;
  let inside = false;
  // A wall-mounted device can sit just outside the room's floor outline.
  const wallDistance = 0.14;
  for (let index = 0; index < outline.length; index += 1) {
    const [a, b] = outline[index];
    const [c, d] = outline[(index + 1) % outline.length];
    const length = Math.hypot(c - a, d - b);
    if (includeWallEdge && length > 0 && Math.abs((x - a) * (d - b) - (z - b) * (c - a)) < wallDistance * length
      && x >= Math.min(a, c) - wallDistance && x <= Math.max(a, c) + wallDistance
      && z >= Math.min(b, d) - wallDistance && z <= Math.max(b, d) + wallDistance) return true;
    if ((b > z) !== (d > z) && x < a + (c - a) * (z - b) / (d - b)) inside = !inside;
  }
  return inside;
}
