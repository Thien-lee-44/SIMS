import {
  Box3, BoxGeometry, BufferGeometry, DoubleSide, EdgesGeometry, Float32BufferAttribute, InstancedMesh, LineBasicMaterial,
  LineSegments, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, Quaternion, Scene,
  ShapeUtils, Vector2, Vector3, type Camera, type Object3D, type Raycaster,
} from "three";

import { drawObject, type Drawing } from "./floor_objects";
import { furnishRoom } from "./room_furnishings";
import { ShapeKind, type Point3, type SceneObject, type SpaceShape } from "./scene_file";
import {
  LOW_WALL_HEIGHT, Wall, lowerNearWall, outlineWinding, wallColor, wallFacesViewer, type MapPoint, type WallStyle,
} from "./view_options";

type Floor = SceneObject & { shape: Extract<SceneObject["shape"], { kind: typeof ShapeKind.Floor }> };
type Space = SceneObject & { shape: SpaceShape };
type Anchor = { item: SceneObject; position: Vector3 };
type Point = [number, number];

export type BuildingModel = {
  anchors: Anchor[];
  sceneBox: Box3;
  showWalls(style: WallStyle, direction: MapPoint): void;
  wallCovers(ray: Raycaster, position: Vector3): boolean;
  findObject(ray: Raycaster, camera: Camera): string | undefined;
  showSelection(id: string | null): void;
  setSelectionColor(color: string): void;
  dispose(): void;
};

const floorColor = ["#7c91aa", "#274461", "#a7bbd3"];
const glassColor = "#9fb9cd";

function createDrawing(scene: Scene) {
  const materials = new Map<string, MeshStandardMaterial>();
  const boxGroups = new Map<string, {
    colors: string[]; matrices: Matrix4[]; ids: (string | undefined)[];
  }>();
  const lineGroups = new Map<string, Vector3[]>();
  const surfaces = new Map<string, { positions: number[]; ids: (string | undefined)[] }>();
  const solidMeshes: Mesh[] = [];
  const walls: Mesh[] = [];
  const objectIds = new Map<Object3D, (string | undefined)[]>();
  const unitBox = new BoxGeometry();
  const geometries: BufferGeometry[] = [unitBox];
  const instances: InstancedMesh[] = [];
  const temporaryMaterials: (MeshBasicMaterial | LineBasicMaterial)[] = [];

  function material(color: string) {
    let value = materials.get(color);
    if (!value) {
      value = new MeshStandardMaterial({ color, roughness: 0.82, side: DoubleSide });
      materials.set(color, value);
    }
    return value;
  }

  function drawing(origin: Point3 = [0, 0, 0], heading = 0, id?: string): Drawing {
    const rotation = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), -heading * Math.PI / 180);
    const start = new Vector3(...origin);
    const at = (point: Point3) => new Vector3(...point).applyQuaternion(rotation).add(start);

    function line(points: Point3[], color: string) {
      const ends = lineGroups.get(color) ?? [];
      for (let index = 1; index < points.length; index += 1) ends.push(at(points[index - 1]), at(points[index]));
      lineGroups.set(color, ends);
    }

    return {
      box([x, y, z], size, colors) {
        const key = colors.join(" ");
        const group = boxGroups.get(key) ?? { colors, matrices: [], ids: [] };
        group.matrices.push(new Matrix4().compose(at([x, y + size[1] / 2, z]), rotation, new Vector3(...size)));
        group.ids.push(id);
        boxGroups.set(key, group);
      },
      line,
      polygon(points, fill, stroke) {
        const vertices = points.map(at);
        const normal = new Vector3();
        for (let index = 0; index < vertices.length; index += 1) {
          normal.add(new Vector3().crossVectors(vertices[index], vertices[(index + 1) % vertices.length]));
        }
        const [x, y, z] = normal.toArray().map(Math.abs);
        const flat = vertices.map((vertex) => (
          y >= x && y >= z ? new Vector2(vertex.x, vertex.z)
            : x >= z ? new Vector2(vertex.y, vertex.z) : new Vector2(vertex.x, vertex.y)
        ));
        const surface = surfaces.get(fill) ?? { positions: [], ids: [] };
        for (const triangle of ShapeUtils.triangulateShape(flat, [])) {
          for (const index of triangle) surface.positions.push(...vertices[index].toArray());
          surface.ids.push(id);
        }
        surfaces.set(fill, surface);
        if (stroke) line([...points, points[0]], stroke);
      },
    };
  }

  function finish() {
    for (const { colors: [top, end, side], matrices, ids } of boxGroups.values()) {
      const box = new InstancedMesh(unitBox,
        [material(end), material(end), material(top), material(end), material(side), material(side)], matrices.length);
      matrices.forEach((matrix, index) => box.setMatrixAt(index, matrix));
      box.castShadow = true;
      box.receiveShadow = true;
      instances.push(box);
      solidMeshes.push(box);
      objectIds.set(box, ids);
      scene.add(box);
    }
    for (const [color, points] of lineGroups) {
      const geometry = new BufferGeometry().setFromPoints(points);
      const paint = new LineBasicMaterial({ color });
      geometries.push(geometry);
      temporaryMaterials.push(paint);
      scene.add(new LineSegments(geometry, paint));
    }
    for (const [color, { positions, ids }] of surfaces) {
      const geometry = new BufferGeometry();
      geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
      geometry.computeVertexNormals();
      geometries.push(geometry);
      const face = new Mesh(geometry, material(color));
      face.receiveShadow = true;
      solidMeshes.push(face);
      objectIds.set(face, ids);
      scene.add(face);
    }
  }

  function panel(position: Point3, size: Point3, heading: number, paint: MeshBasicMaterial) {
    const mesh = new Mesh(unitBox, paint);
    mesh.position.set(position[0], position[1] + size[1] / 2, position[2]);
    mesh.scale.set(...size);
    mesh.rotation.y = -heading * Math.PI / 180;
    scene.add(mesh);
    return mesh;
  }

  function wallFrame([x, z]: Point, [endX, endZ]: Point, y: number, height: number) {
    const distance = Math.hypot(endX - x, endZ - z);
    const count = Math.ceil(distance / 2.25);
    const points = [new Vector3(x, y + height, z), new Vector3(endX, y + height, endZ)];
    for (let pane = 0; pane <= count; pane += 1) {
      const at = pane / count;
      const px = x + (endX - x) * at, pz = z + (endZ - z) * at;
      points.push(new Vector3(px, y, pz), new Vector3(px, y + height, pz));
    }
    const geometry = new BufferGeometry().setFromPoints(points);
    const paint = new LineBasicMaterial({ color: "#e1edff", transparent: true, opacity: 0.9 });
    const frame = new LineSegments(geometry, paint);
    geometries.push(geometry);
    temporaryMaterials.push(paint);
    scene.add(frame);
    return frame;
  }

  function findObject(ray: Raycaster, camera: Camera): string | undefined {
    // Glass lets clicks through. A solid surface in front stops the click.
    const point = new Vector3();
    const hit = ray.intersectObjects([...solidMeshes, ...walls.filter((wall) => wall.visible)], false).find(({ point: at }) => {
      const depth = point.copy(at).project(camera).z;
      return depth >= -1 && depth <= 1;
    });
    return hit ? objectIds.get(hit.object)?.[hit.instanceId ?? hit.faceIndex ?? -1] : undefined;
  }

  function wallCovers(ray: Raycaster, position: Vector3) {
    const nearest = ray.intersectObjects(walls.filter((wall) => wall.visible), false)[0];
    return Boolean(nearest && nearest.distance + 0.06 < position.distanceTo(ray.ray.origin));
  }

  function dispose() {
    instances.forEach((box) => box.dispose());
    geometries.forEach((geometry) => geometry.dispose());
    materials.forEach((paint) => paint.dispose());
    temporaryMaterials.forEach((paint) => paint.dispose());
  }

  return { drawing, finish, panel, wallFrame, walls, wallCovers, findObject, temporaryMaterials, dispose };
}

function center(outline: Point[]): Point {
  const xs = outline.map(([x]) => x);
  const zs = outline.map(([, z]) => z);
  return [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...zs) + Math.max(...zs)) / 2];
}

function floorSurface(draw: Drawing, outline: Point[], y: number, depth: number) {
  const top = outline.map(([x, z]): Point3 => [x, y, z]);
  const bottom = outline.map(([x, z]): Point3 => [x, y - depth, z]);
  draw.polygon(top, floorColor[0], "#a2b7c6");
  draw.polygon(bottom, floorColor[1]);
  for (let index = 0; index < outline.length; index += 1) {
    const next = (index + 1) % outline.length;
    draw.polygon([bottom[index], bottom[next], top[next], top[index]], floorColor[2], "#86a4ba");
  }
}

export function makeBuildingModel(scene: Scene, objects: SceneObject[], focusId: string | null): BuildingModel {
  const floors = objects.filter((item): item is Floor => item.shape.kind === ShapeKind.Floor)
    .sort((first, second) => first.shape.elevation_m - second.shape.elevation_m);
  const spaces = objects.filter((item): item is Space => item.shape.kind === ShapeKind.Space);
  const focus = spaces.find((item) => item.entity_id === focusId);
  const whole = floors.length > 1 && !focus;
  const placed = objects.filter((item) => item.shape.kind === ShapeKind.Object);
  const display = createDrawing(scene);
  const draw = display.drawing();
  const sceneBox = new Box3();
  const anchors: Anchor[] = [];
  const glass = new MeshBasicMaterial({
    color: glassColor, transparent: true, opacity: 0.102, depthWrite: false, side: DoubleSide,
  });
  const wallPaints = new Map<string, MeshBasicMaterial>();
  display.temporaryMaterials.push(glass);
  const sides: {
    start: Point; end: Point; winding: number; glass: Mesh; solid: Mesh; low: Mesh;
    fullFrame: LineSegments; lowFrame: LineSegments;
  }[] = [];

  function shell(outline: Point[], y: number, height: number) {
    const winding = outlineWinding(outline);
    for (let index = 0; index < outline.length; index += 1) {
      const start = outline[index];
      const end = outline[(index + 1) % outline.length];
      const [x, z] = start, [endX, endZ] = end;
      const distance = Math.hypot(endX - x, endZ - z);
      if (distance < 0.1) continue;
      const heading = Math.atan2(endZ - z, endX - x) * 180 / Math.PI;
      const position: Point3 = [(x + endX) / 2, y + 0.025, (z + endZ) / 2];
      const color = wallColor(start, end);
      let paint = wallPaints.get(color);
      if (!paint) {
        paint = new MeshBasicMaterial({ color });
        wallPaints.set(color, paint);
        display.temporaryMaterials.push(paint);
      }
      const solid = display.panel(position, [distance, height - 0.025, 0.055], heading, paint);
      const low = display.panel(position, [distance, 0.29, 0.055], heading, paint);
      display.walls.push(solid, low);
      sides.push({
        start, end, winding, solid, low,
        glass: display.panel(position, [distance, height - 0.025, 0.008], heading, glass),
        fullFrame: display.wallFrame(start, end, y, height),
        lowFrame: display.wallFrame(start, end, y, LOW_WALL_HEIGHT),
      });
    }
  }

  function showWalls(style: WallStyle, direction: MapPoint) {
    for (const side of sides) {
      const near = wallFacesViewer(side.start, side.end, side.winding, direction);
      const lowered = near && lowerNearWall(style, whole);
      side.solid.visible = style === Wall.Solid && !lowered;
      side.low.visible = style === Wall.Solid && lowered;
      side.glass.visible = style !== Wall.Solid && !lowered;
      side.fullFrame.visible = !lowered;
      side.lowFrame.visible = lowered;
    }
  }

  for (const [index, floor] of floors.entries()) {
    if (focus && focus.floor_id !== floor.floor_id) continue;
    // Extra space between floors keeps the cutaway readable. Saved coordinates stay in metres.
    const gap = floors.length > 1 && !focus ? 0.42 * index : 0;
    const y = floor.shape.elevation_m + gap;
    const outline = focus?.shape.outline_xz_m ?? floor.shape.outline_xz_m;
    const floorSpaces = spaces.filter((item) => item.floor_id === floor.floor_id && (!focus || item === focus));
    const height = Math.max(2.5, ...floorSpaces.map((item) => item.shape.floor_height_m));
    floorSurface(draw, outline, y, floor.shape.slab_depth_m);
    shell(outline, y, height);
    const rightEdge = Math.max(...outline.map(([x]) => x));
    outline.forEach(([x, z]) => {
      sceneBox.expandByPoint(new Vector3(x, y - floor.shape.slab_depth_m, z));
      sceneBox.expandByPoint(new Vector3(x, y + height, z));
    });
    const installed = placed.filter((item) => item.floor_id === floor.floor_id);
    for (const room of floorSpaces) {
      const roomOutline = room.shape.outline_xz_m;
      const [x, z] = center(roomOutline);
      const top = roomOutline.map(([u, v]): Point3 => [u, y + 0.013, v]);
      const roomColor = room.object_kind === "room" ? "#d5deea" : "#697e98";
      const roomDraw = room.object_kind === "room" ? display.drawing(undefined, 0, room.entity_id) : draw;
      roomDraw.polygon(top, roomColor, "#233c5a");
      if (room.object_kind === "room") {
        const maxZ = Math.max(...roomOutline.map(([, v]) => v));
        const minZ = Math.min(...roomOutline.map(([, v]) => v));
        const breadth = Math.max(...roomOutline.map(([u]) => u)) - Math.min(...roomOutline.map(([u]) => u));
        for (const u of [x - breadth / 4, x + breadth / 4]) {
          draw.box([u, y + height - 0.19, z], [Math.min(1.45, breadth / 3), 0.045, 0.13], ["#eef9fb", "#a2bac4", "#cadde5"]);
          draw.line([[u, y + height - 0.15, z], [u, y + height - 0.015, z]], "#9eb5c4");
        }
        const divider = x + breadth / 2;
        if (!focus && divider < rightEdge && roomOutline.some(([u, v]) => u === divider && v === minZ)
            && roomOutline.some(([u, v]) => u === divider && v === maxZ)) {
          const [a, b] = [minZ + 0.25, maxZ - 0.25];
          if (b > a) {
            const trim: Parameters<Drawing["box"]>[2] = ["#9bb1bf", "#7c94a2", "#8aa2b1"];
            draw.box([divider, y, (a + b) / 2], [0.11, 0.52, b - a], trim);
            draw.box([divider, y + 1.28, (a + b) / 2], [0.075, 0.07, b - a], trim);
            for (const p of [a, b]) draw.box([divider, y + 0.46, p], [0.09, 0.88, 0.07], trim);
            display.panel([divider, y + 0.53, (a + b) / 2], [0.009, 0.74, b - a], 0, glass);
          }
        }
      }
      anchors.push({ item: room, position: new Vector3(x, y + 0.38, z) });
    }
    const context = floorSpaces.flatMap((room) => furnishRoom(room, placed));
    for (const item of context) {
      if (item.shape.kind !== ShapeKind.Object) continue;
      const [x, y, z] = item.shape.position_m;
      drawObject(display.drawing([x, y + gap, z], item.shape.heading_degrees), item);
    }
    for (const item of installed) {
      if (item.shape.kind !== ShapeKind.Object) continue;
      const { position_m: [x, y, z], size_m, heading_degrees } = item.shape;
      drawObject(display.drawing([x, y + gap, z], heading_degrees, item.entity_id), item);
      anchors.push({ item, position: new Vector3(x, y + gap + Math.max(size_m[1], 0.22) / 2, z) });
    }
  }
  display.finish();
  const selectionBox = new BoxGeometry();
  const selectionGeometry = new EdgesGeometry(selectionBox);
  selectionBox.dispose();
  const selectionMaterial = new LineBasicMaterial({ color: "#0062c4", depthTest: false, depthWrite: false });
  const selection = new LineSegments(selectionGeometry, selectionMaterial);
  selection.visible = false;
  selection.renderOrder = 10;
  scene.add(selection);

  function showSelection(id: string | null) {
    const item = objects.find((object) => object.entity_id === id);
    selection.visible = Boolean(item);
    if (!item) return;
    const floorIndex = floors.findIndex((floor) => floor.floor_id === item.floor_id);
    const gap = floors.length > 1 && !focus ? 0.42 * floorIndex : 0;
    const { shape } = item;
    selection.rotation.set(0, 0, 0);
    if (shape.kind === ShapeKind.Object) {
      const [x, y, z] = shape.position_m;
      const [width, height, depth] = shape.size_m;
      selection.position.set(x, y + gap + height / 2, z);
      selection.scale.set(Math.max(width, 0.7) + 0.08, Math.max(height, 0.7) + 0.08, Math.max(depth, 0.7) + 0.08);
      selection.rotation.y = -shape.heading_degrees * Math.PI / 180;
    } else {
      const xs = shape.outline_xz_m.map(([x]) => x);
      const zs = shape.outline_xz_m.map(([, z]) => z);
      const left = Math.min(...xs), right = Math.max(...xs);
      const near = Math.min(...zs), far = Math.max(...zs);
      const height = shape.kind === ShapeKind.Space ? shape.floor_height_m : shape.slab_depth_m;
      const base = shape.elevation_m + gap - (shape.kind === ShapeKind.Floor ? height : 0);
      selection.position.set((left + right) / 2, base + height / 2, (near + far) / 2);
      selection.scale.set(right - left + 0.04, height + 0.04, far - near + 0.04);
    }
  }

  scene.updateMatrixWorld(true);
  return {
    anchors, sceneBox, showWalls, showSelection,
    setSelectionColor(color) { selectionMaterial.color.set(color); },
    wallCovers: display.wallCovers, findObject: display.findObject,
    dispose() {
      scene.remove(selection);
      selectionGeometry.dispose();
      selectionMaterial.dispose();
      display.dispose();
    },
  };
}
