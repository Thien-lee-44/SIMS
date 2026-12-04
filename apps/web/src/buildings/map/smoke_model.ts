import { ConeGeometry, ExtrudeGeometry, Group, Mesh, MeshBasicMaterial, Scene, Shape, ShapeUtils, SphereGeometry, Vector2 } from "three";
import { ShapeKind, type SceneObject } from "./scene_file";

export type SmokeState = {
  second: number; origin_room_id: string;
  layers: { room_id: string; floor_id: string; depth_m: number; ceiling_m: number }[];
};

// Draw only model state. Opening the report panel cannot start or move smoke.
export function makeSmokeModel(scene: Scene, objects: SceneObject[]) {
  const group = new Group();
  scene.add(group);
  function clear() {
    for (const item of [...group.children]) {
      if (item instanceof Mesh) { item.geometry.dispose(); item.material.dispose(); }
      group.remove(item);
    }
  }
  function update(state?: SmokeState) {
    clear();
    if (!state) return;
    for (const layer of state.layers) {
      const room = objects.find((item) => item.entity_id === layer.room_id);
      if (!room || room.shape.kind !== ShapeKind.Space || layer.depth_m <= 0) continue;
      const shape = new Shape(room.shape.outline_xz_m.map(([x, z]) => new Vector2(x, -z)));
      const geometry = new ExtrudeGeometry(shape, { depth: layer.depth_m, bevelEnabled: false });
      geometry.rotateX(-Math.PI / 2);
      const mesh = new Mesh(geometry, new MeshBasicMaterial({
        color: "#68707b", transparent: true, opacity: 0.24, depthWrite: false,
      }));
      mesh.position.y = layer.ceiling_m - layer.depth_m;
      group.add(mesh);
    }
    const origin = objects.find((item) => item.entity_id === state.origin_room_id);
    if (!origin || origin.shape.kind !== ShapeKind.Space || state.second === 0) return;
    const shape = origin.shape;
    const outline = shape.outline_xz_m.map(([x, z]) => new Vector2(x, z));
    const triangle = ShapeUtils.triangulateShape(outline, [])[0];
    if (!triangle) return;
    const center = triangle.reduce((sum, index) => sum.add(outline[index]), new Vector2()).divideScalar(3);
    const distance = Math.min(...outline.map((a, i) => {
      const b = outline[(i + 1) % outline.length], edge = b.clone().sub(a);
      const t = Math.max(0, Math.min(1, center.clone().sub(a).dot(edge) / edge.lengthSq()));
      return center.distanceTo(a.clone().addScaledVector(edge, t));
    }));
    const radius = Math.min(0.35, distance * 0.4);
    const flame = new Mesh(new ConeGeometry(radius, Math.min(0.8, shape.floor_height_m / 3), 12),
      new MeshBasicMaterial({ color: state.second % 2 ? "#ff8a20" : "#ffc33d" }));
    flame.position.set(center.x, shape.elevation_m + 0.4, center.y);
    group.add(flame);
    for (let i = 0; i < 9; i += 1) {
      const rise = (state.second * 0.2 + i / 9) % 1;
      const height = rise * Math.min(shape.floor_height_m, state.second);
      const size = radius * (0.35 + 0.65 * rise);
      const puff = new Mesh(new SphereGeometry(size, 8, 6), new MeshBasicMaterial({
        color: "#7a7c81", transparent: true, opacity: 0.35 + rise * 0.2, depthWrite: false,
      }));
      puff.position.set(center.x, shape.elevation_m + Math.min(shape.floor_height_m - size, height + size), center.y);
      group.add(puff);
    }
  }
  return { update, dispose() { clear(); scene.remove(group); } };
}
