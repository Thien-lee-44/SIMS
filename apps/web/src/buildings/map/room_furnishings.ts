import { SceneMount, ShapeKind, type PlacedShape, type Point3, type SceneObject, type SpaceShape } from "./scene_file";

type FloorArea = { left: number; right: number; back: number; front: number };
type PlacedItem = SceneObject & { shape: PlacedShape };
type Side = "left" | "right";

type Furnishing = {
  name: string;
  kind: "desk" | "chair" | "cabinet" | "side_table" | "visitor_chair";
  x: number;
  z: number;
  size: Point3;
  heading?: PlacedShape["heading_degrees"];
};

const wallSpace = 0.2;
const furnitureGap = 0.14;

function rectangularArea(outline: SpaceShape["outline_xz_m"]): FloorArea | undefined {
  if (outline.length !== 4) return;
  const left = Math.min(...outline.map(([x]) => x));
  const right = Math.max(...outline.map(([x]) => x));
  const back = Math.min(...outline.map(([, z]) => z));
  const front = Math.max(...outline.map(([, z]) => z));
  const corners = new Set(outline.map(([x, z]) => `${x} ${z}`));
  if (corners.size !== 4 || right === left || front === back) return;
  if (!outline.every(([x, z], index) => {
    const [nextX, nextZ] = outline[(index + 1) % outline.length];
    return (x === left || x === right) && (z === back || z === front)
      && (x === nextX || z === nextZ);
  })) return;
  return { left, right, back, front };
}

function footprint(shape: PlacedShape): FloorArea {
  const [x, , z] = shape.position_m;
  const [width, , depth] = shape.size_m;
  const across = shape.heading_degrees === 90 || shape.heading_degrees === 270;
  const halfX = (across ? depth : width) / 2;
  const halfZ = (across ? width : depth) / 2;
  return { left: x - halfX, right: x + halfX, back: z - halfZ, front: z + halfZ };
}

function areasOverlap(a: FloorArea, b: FloorArea, gap = 0): boolean {
  return a.left < b.right + gap && a.right > b.left - gap
    && a.back < b.front + gap && a.front > b.back - gap;
}

function itemsOverlap(a: PlacedShape, b: PlacedShape): boolean {
  const aBase = a.position_m[1];
  const bBase = b.position_m[1];
  return aBase < bBase + b.size_m[1] && bBase < aBase + a.size_m[1]
    && areasOverlap(footprint(a), footprint(b), furnitureGap);
}

function pathStrip(x: number, z: number, endX: number, endZ: number, half: number): FloorArea {
  return {
    left: Math.min(x, endX) - half, right: Math.max(x, endX) + half,
    back: Math.min(z, endZ) - half, front: Math.max(z, endZ) + half,
  };
}

function pathsFromDoors(area: FloorArea, items: PlacedItem[]): FloorArea[] {
  const centerX = (area.left + area.right) / 2;
  const centerZ = (area.back + area.front) / 2;
  return items.flatMap(({ object_kind: kind, shape }) => {
    if (kind !== "door" && kind !== "emergency_exit") return [];
    if (!areasOverlap(footprint(shape), area, wallSpace)) return [];
    const [x, , z] = shape.position_m;
    const half = Math.max(0.54, shape.size_m[0] / 2 + furnitureGap);
    const across = shape.heading_degrees === 90 || shape.heading_degrees === 270;
    const turnX = across ? centerX : x;
    const turnZ = across ? z : centerZ;
    return [
      pathStrip(x, z, turnX, turnZ, half),
      pathStrip(turnX, turnZ, centerX, centerZ, half),
    ];
  });
}

function atSide(area: FloorArea, side: Side, distance: number): number {
  return side === "left" ? area.left + distance : area.right - distance;
}

function workArea(x: number, z: number): Furnishing[] {
  return [
    { name: "window_work_desk", kind: "desk", x, z, size: [1.26, 0.96, 0.67] },
    { name: "window_work_chair", kind: "chair", x, z: z + 0.84, size: [0.54, 0.92, 0.54], heading: 180 },
  ];
}

function visitorArea(x: number, z: number, twoSeats: boolean, side: Side): Furnishing[] {
  const inner = side === "left" ? 1 : -1;
  const outerSeat: Furnishing = {
    name: "visitor_chair_by_wall", kind: "visitor_chair", x: x - inner * 0.88, z,
    size: [0.56, 0.85, 0.54], heading: side === "left" ? 270 : 90,
  };
  const innerSeat: Furnishing = {
    name: "visitor_chair_by_room", kind: "visitor_chair", x: x + inner * 0.88, z,
    size: [0.56, 0.85, 0.54], heading: side === "left" ? 90 : 270,
  };
  return [
    { name: "visitor_table", kind: "side_table", x, z, size: [0.62, 0.48, 0.55] },
    outerSeat, ...(twoSeats ? [innerSeat] : []),
  ];
}

export function furnishRoom(room: SceneObject, occupied: SceneObject[]): SceneObject[] {
  const words = room.entity_id.toLowerCase().split(/[._:-]+/);
  if (room.shape.kind !== ShapeKind.Space || room.object_kind !== "room" || !words.includes("office")) {
    return [];
  }
  const rectangle = rectangularArea(room.shape.outline_xz_m);
  if (!rectangle || rectangle.right - rectangle.left < 4 || rectangle.front - rectangle.back < 3.8) return [];
  const area: FloorArea = rectangle;
  const y = room.shape.elevation_m;
  const ceiling = y + room.shape.floor_height_m;
  const roomItems = occupied.filter(
    (item): item is PlacedItem => item.floor_id === room.floor_id && item.shape.kind === ShapeKind.Object,
  );
  const blockedAreas = pathsFromDoors(area, roomItems);
  const accepted: PlacedItem[] = [];

  function addGroup(group: Furnishing[]): boolean {
    const items = group.map(({ name, kind, x, z, size, heading = 0 }): PlacedItem => ({
      entity_id: `${room.entity_id}_${name}`,
      floor_id: room.floor_id,
      object_kind: kind,
      shape: {
        kind: ShapeKind.Object, position_m: [x, y, z], size_m: size, heading_degrees: heading,
        mount: SceneMount.Floor, support_id: null, air_handler_id: null,
      },
    }));
    for (const [index, item] of items.entries()) {
      const { shape } = item;
      const space = footprint(shape);
      if (space.left < area.left + wallSpace || space.right > area.right - wallSpace
        || space.back < area.back + wallSpace || space.front > area.front - wallSpace
        || y + shape.size_m[1] > ceiling
        || blockedAreas.some((blocked) => areasOverlap(blocked, space))
        || [...roomItems, ...accepted, ...items.slice(0, index)].some(
          (other) => other.entity_id === item.entity_id || itemsOverlap(shape, other.shape),
        )) return false;
    }
    accepted.push(...items);
    return true;
  }

  const nearRight = words.includes("west");
  const sides: Side[] = nearRight ? ["right", "left"] : ["left", "right"];
  const visitorSides = [...sides].reverse();
  const wantTwoSeats = words.includes("center") && area.right - area.left >= 7;

  for (const side of sides) {
    if (addGroup(workArea(atSide(area, side, 1.35), area.back + 0.82))) break;
  }
  for (const side of visitorSides) {
    if (addGroup(visitorArea(atSide(area, side, 1.57), area.front - 1.58, wantTwoSeats, side))) break;
  }
  for (const side of sides) {
    if (addGroup([{
      name: "office_storage", kind: "cabinet",
      x: atSide(area, side, 0.49), z: (area.back + area.front) / 2 - 0.48,
      size: [0.88, 1.43, 0.43], heading: side === "left" ? 270 : 90,
    }])) break;
  }
  return accepted;
}
