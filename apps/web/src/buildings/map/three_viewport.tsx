import { useEffect, useRef, useState } from "react";
import {
  Box3, DirectionalLight, HemisphereLight, OrthographicCamera, PCFShadowMap,
  PerspectiveCamera, Raycaster, Scene, Vector2, Vector3, WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

import { makeSmokeModel, type SmokeState } from "./smoke_model";
import { ReportedSmoke } from "./effect_marks";
import { MapIcon } from "./map_icon";
import { MapHover, type MapHoverPosition } from "./map_hover";
import { separateMarkers } from "./marker_layout";
import { MapSymbolIcon } from "./map_symbol";
import type { ViewEffects } from "./scene_effects";
import { ShapeKind, showName, type SceneObject } from "./scene_file";
import { makeBuildingModel } from "./three_scene";
import { CORNER_DIRECTION, TOP_CORNER, Wall, objectInSpace, type Corner, type MapPoint, type WallStyle } from "./view_options";

type Props = {
  objects: SceneObject[];
  focusId: string | null;
  corner: Corner;
  walls: WallStyle;
  alwaysShowIcons: boolean;
  selectedId: string | null;
  marked: ReadonlySet<string>;
  alarms: ReadonlySet<string>;
  signals: ReadonlySet<string>;
  effects: ViewEffects;
  fitRequest: number;
  smoke?: SmokeState;
  onSelect: (id: string) => void;
};

type MapLabel = {
  item: SceneObject;
  x: number;
  y: number;
  onScreen: boolean;
  inView: boolean;
  smokeOutline?: MapPoint[];
};

export default function ThreeViewport({ objects, focusId, corner, walls, alwaysShowIcons, selectedId, marked, alarms, signals, effects, fitRequest, onSelect, smoke }: Props) {
  const stage = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const view = useRef<{ fit: () => void; draw: () => void; select: (id: string | null) => void }>(null);
  const selection = useRef(selectedId);
  const smokeView = useRef<ReturnType<typeof makeSmokeModel> | null>(null);
  const smokeState = useRef(smoke);
  smokeState.current = smoke;
  const options = useRef<{ corner: Corner; walls: WallStyle }>({ corner, walls });
  const choose = useRef(onSelect);
  const [labels, setLabels] = useState<{
    objects: SceneObject[]; corner: Corner; walls: WallStyle; items: MapLabel[]; width: number; height: number;
  }>();
  const [hovered, setHovered] = useState<MapHoverPosition | null>(null);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    choose.current = onSelect;
  }, [onSelect]);

  useEffect(() => {
    selection.current = selectedId;
    view.current?.select(selectedId);
  }, [selectedId]);

  useEffect(() => {
    if (!stage.current || !canvas.current || objects.length === 0) return;
    const container = stage.current;
    const node = canvas.current;
    if (!node.getContext("webgl2", { alpha: true, antialias: true })) {
      setUnavailable(true);
      return;
    }
    const renderer = new WebGLRenderer({ canvas: node, alpha: true, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFShadowMap;
    renderer.shadowMap.autoUpdate = false;
    const scene = new Scene();
    scene.add(new HemisphereLight("#f1f5ff", "#526681", 1));
    const key = new DirectionalLight("#fff7ed", 1.5);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.normalBias = 0.025;
    const fill = new DirectionalLight("#95bad3", 0.45);
    fill.position.set(12, 4, 10);
    scene.add(key, key.target, fill);
    const model = makeBuildingModel(scene, objects, focusId);
    const smokeModel = makeSmokeModel(scene, objects);
    smokeView.current = smokeModel;
    smokeModel.update(smokeState.current);
    model.showSelection(selection.current);
    const whole = objects.filter((item) => item.shape.kind === ShapeKind.Floor).length > 1 && !focusId;
    const center = model.sceneBox.getCenter(new Vector3());
    const distance = Math.max(1, model.sceneBox.getSize(new Vector3()).length());
    key.target.position.copy(center);
    key.position.copy(center).addScaledVector(new Vector3(-0.4, 0.92, -0.56), distance);
    key.shadow.camera.left = key.shadow.camera.bottom = -distance * 0.55;
    key.shadow.camera.right = key.shadow.camera.top = distance * 0.55;
    key.shadow.camera.far = distance * 3;
    key.shadow.camera.updateProjectionMatrix();
    renderer.shadowMap.needsUpdate = true;
    const camera = whole ? new PerspectiveCamera(36) : new OrthographicCamera();
    const controls = new OrbitControls(camera, node);
    const wheelMode = (event: WheelEvent) => { controls.enableZoom = event.ctrlKey || event.metaKey; };
    const pointerMode = () => { controls.enableZoom = true; };
    node.addEventListener("wheel", wheelMode, { capture: true, passive: true });
    node.addEventListener("pointerdown", pointerMode, { capture: true });
    controls.maxPolarAngle = Math.PI / 2 - 0.055;
    controls.minZoom = 0.65;
    controls.maxZoom = 5;
    controls.minDistance = distance * 0.45;
    controls.maxDistance = distance * 4;
    let width = 0;
    let height = 0;
    let frame: number | undefined;
    const ray = new Raycaster();
    const cursor = new Vector2();
    let pointerStart: { x: number; y: number; id: number } | undefined;

    function render() {
      frame = undefined;
      if (width <= 0 || height <= 0) return;
      const current = options.current;
      model.showWalls(current.walls, [camera.position.x - center.x, camera.position.z - center.z]);
      renderer.render(scene, camera);
      const items = model.anchors.map(({ item, position }) => {
        const point = position.clone().project(camera);
        const x = (point.x + 1) * width / 2;
        const y = (1 - point.y) * height / 2;
        const inView = Math.abs(point.x) < 0.96 && Math.abs(point.y) < 0.94 && Math.abs(point.z) <= 1;
        let onScreen = inView;
        if (onScreen && current.walls === Wall.Solid && item.entity_id !== selection.current) {
          ray.setFromCamera(cursor.set(point.x, point.y), camera);
          onScreen = !model.wallCovers(ray, position);
        }
        const shape = item.shape;
        const smokeOutline = shape.kind === ShapeKind.Space ? shape.outline_xz_m.map(([x, z]): MapPoint => {
          const p = new Vector3(x, position.y + shape.floor_height_m * 0.23, z).project(camera);
          return [(p.x + 1) * width / 2, (1 - p.y) * height / 2];
        }) : undefined;
        return {
          item, x, y,
          onScreen, inView,
          smokeOutline,
        };
      });
      setLabels({ objects, ...current, items, width, height });
    }

    function draw() {
      if (frame === undefined) frame = window.requestAnimationFrame(render);
    }

    function updatePalette() {
      model.setSelectionColor(getComputedStyle(container).getPropertyValue("--map-selection").trim());
      draw();
    }
    const theme = container.closest(".sims-app");
    const paletteObserver = new MutationObserver(updatePalette);
    if (theme) paletteObserver.observe(theme, { attributes: true, attributeFilter: ["data-theme"] });
    updatePalette();

    function fit() {
      if (model.sceneBox.isEmpty() || width <= 0 || height <= 0) return;
      const preset = options.current.corner;
      const [xSide, zSide] = preset === TOP_CORNER ? [0, 0] : CORNER_DIRECTION[preset];
      // The small z offset keeps the same screen orientation as the floor plan.
      const direction = (preset === TOP_CORNER ? new Vector3(0, 1, 0.000001)
        : whole ? new Vector3(xSide * 1.72, 0.29, zSide)
          : focusId ? new Vector3(xSide * 0.72, 0.84, zSide * 1.15)
            : new Vector3(xSide * 0.7, 1.03, zSide * 1.1)).normalize();
      controls.minPolarAngle = preset === TOP_CORNER ? 0 : 0.24;
      camera.position.copy(center).addScaledVector(direction, distance);
      camera.lookAt(center);
      camera.updateMatrixWorld();
      const { min, max } = model.sceneBox;
      const corners = [min.x, max.x].flatMap((x) => [min.y, max.y].flatMap((y) => (
        [min.z, max.z].map((z) => new Vector3(x, y, z).applyMatrix4(camera.matrixWorldInverse))
      )));
      const aspect = width / height;
      if (camera instanceof PerspectiveCamera) {
        camera.aspect = aspect;
        const tangent = Math.tan(camera.fov * Math.PI / 360);
        const limit = 0.91;
        function rangeAt(length: number) {
          const points = corners.map(({ x, y, z }) => {
            const depth = (length - distance - z) * tangent;
            return new Vector3(x / (aspect * depth), y / depth, 0);
          });
          return new Box3().setFromPoints(points);
        }
        let nearest = Math.max(...corners.map(({ z }) => z + distance)) + 0.1;
        let farthest = Math.max(...corners.map(({ x, y, z }) => (
          z + distance + Math.max(Math.abs(x) / aspect, Math.abs(y)) / (tangent * limit)
        )));
        for (let attempt = 0; attempt < 18; attempt += 1) {
          const middle = (nearest + farthest) / 2;
          const size = rangeAt(middle).getSize(new Vector3());
          if (Math.max(size.x, size.y) > 2 * limit) nearest = middle;
          else farthest = middle;
        }
        const shift = rangeAt(farthest).getCenter(new Vector3());
        camera.position.copy(center).addScaledVector(direction, farthest);
        camera.setViewOffset(width, height, shift.x * width / 2, -shift.y * height / 2, width, height);
      } else {
        const projected = new Box3().setFromPoints(corners).getSize(new Vector3());
        const halfHeight = Math.max(projected.y, projected.x / aspect) * (focusId ? 0.57 : 0.55);
        camera.top = halfHeight;
        camera.bottom = -halfHeight;
        camera.left = -halfHeight * aspect;
        camera.right = halfHeight * aspect;
      }
      camera.near = 0.1;
      camera.far = distance * 6;
      camera.zoom = 1;
      camera.updateProjectionMatrix();
      controls.target.copy(center);
      controls.update();
      draw();
    }

    function resize() {
      const nextWidth = container.clientWidth;
      const nextHeight = container.clientHeight;
      if (nextWidth <= 0 || nextHeight <= 0 || (nextWidth === width && nextHeight === height)) return;
      width = nextWidth;
      height = nextHeight;
      if (width > 0 && height > 0) {
        renderer.setSize(width, height, false);
        fit();
      }
    }

    function start(event: PointerEvent) {
      setHovered(null);
      if (event.isPrimary && event.button === 0) pointerStart = { x: event.clientX, y: event.clientY, id: event.pointerId };
    }

    function cancel() { pointerStart = undefined; setHovered(null); }
    function cameraChanged() { setHovered(null); draw(); }

    function pick(event: PointerEvent) {
      const start = pointerStart;
      pointerStart = undefined;
      if (!start || start.id !== event.pointerId || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5) return;
      const rect = node.getBoundingClientRect();
      cursor.set((event.clientX - rect.left) * 2 / rect.width - 1, 1 - (event.clientY - rect.top) * 2 / rect.height);
      ray.setFromCamera(cursor, camera);
      const id = model.findObject(ray, camera);
      if (id) choose.current(id);
    }

    function hover(event: PointerEvent) {
      if (pointerStart) { setHovered(null); return; }
      const bounds = node.getBoundingClientRect();
      cursor.set((event.clientX - bounds.left) * 2 / bounds.width - 1, 1 - (event.clientY - bounds.top) * 2 / bounds.height);
      ray.setFromCamera(cursor, camera);
      const id = model.findObject(ray, camera);
      setHovered(id ? { id, x: event.clientX - bounds.left, y: event.clientY - bounds.top, width, height } : null);
    }

    const observer = new ResizeObserver(resize);
    observer.observe(container);
    controls.addEventListener("change", cameraChanged);
    node.addEventListener("pointerdown", start);
    node.addEventListener("pointerup", pick);
    node.addEventListener("pointermove", hover);
    node.addEventListener("pointercancel", cancel);
    view.current = { fit, draw, select(id) { model.showSelection(id); draw(); } };
    resize();

    return () => {
      if (frame !== undefined) window.cancelAnimationFrame(frame);
      observer.disconnect();
      paletteObserver.disconnect();
      node.removeEventListener("pointerdown", start);
      node.removeEventListener("pointerup", pick);
      node.removeEventListener("pointermove", hover);
      node.removeEventListener("pointercancel", cancel);
      controls.removeEventListener("change", cameraChanged);
      node.removeEventListener("wheel", wheelMode, true);
      node.removeEventListener("pointerdown", pointerMode, true);
      controls.dispose();
      key.shadow.dispose();
      smokeModel.dispose();
      smokeView.current = null;
      model.dispose();
      renderer.dispose();
      view.current = null;
    };
  }, [focusId, objects]);

  useEffect(() => {
    const turned = options.current.corner !== corner;
    options.current = { corner, walls };
    if (turned) view.current?.fit();
    else view.current?.draw();
  }, [corner, walls]);

  useEffect(() => { view.current?.fit(); }, [fitRequest]);
  useEffect(() => { smokeView.current?.update(smoke); view.current?.draw(); }, [smoke]);

  const visibleLabels = labels?.objects === objects && labels.corner === corner && labels.walls === walls ? labels.items : [];
  const markerLabels = visibleLabels.filter(({ item, onScreen, inView }) =>
    alwaysShowIcons ? inView : onScreen && (item.entity_id === selectedId || item.entity_id === hovered?.id));
  const positions = new Map(separateMarkers(markerLabels.map(({ item, x, y }) => ({ id: item.entity_id, x, y })),
    labels?.width ?? 0, labels?.height ?? 0, 32).map((marker) => [marker.id, marker]));
  const hoveredItem = objects.find((item) => item.entity_id === hovered?.id);
  const hoveredRoom = hoveredItem?.shape.kind === ShapeKind.Object
    ? objects.find((room) => room.object_kind === "room" && objectInSpace(hoveredItem, room)) : undefined;
  function hoverMarker(id: string, clientX: number, clientY: number) {
    const bounds = stage.current?.getBoundingClientRect();
    if (bounds) setHovered({ id, x: clientX - bounds.left, y: clientY - bounds.top, width: bounds.width, height: bounds.height });
  }
  const floors = objects.flatMap((item) => item.shape.kind === ShapeKind.Floor
    ? [{ id: item.entity_id, elevation: item.shape.elevation_m }] : [])
    .sort((a, b) => a.elevation - b.elevation);

  return (
    <div className="three-building-view">
      <div className="three-floor-key" aria-label="Floors shown in the 3D view">
        <MapIcon name="floors" /><span>{floors.length > 1 ? "Bottom to top" : "Floor"}</span>
        <ol>{floors.map((floor) => <li key={floor.id}>{showName(floor.id)}</li>)}</ol>
      </div>
      <div ref={stage} className="building-stage" data-selection-id={selectedId ?? undefined}
        onPointerLeave={() => setHovered(null)} onKeyDown={(event) => { if (event.key === "Escape") setHovered(null); }}>
        {unavailable
          ? <p className="view-message">3D unavailable. Choose Floor plan to inspect the building.</p>
          : <canvas ref={canvas} className="building-three" aria-label="3D building view" aria-description="Drag to rotate. Hold Ctrl or Command while scrolling to zoom." />}
        {!unavailable && <ReportedSmoke reports={effects.smoke} shapes={visibleLabels.flatMap(({ item, onScreen, smokeOutline }) =>
          onScreen && smokeOutline ? [{ id: item.entity_id, outline: smokeOutline }] : [])} />}
        {!unavailable && <svg className="map-marker-links" aria-hidden="true">
          {[...positions.values()].filter((marker) => Math.hypot(marker.x - marker.anchorX, marker.y - marker.anchorY) > 1)
            .map((marker) => <line key={marker.id} className="map-marker-link" data-selected={marker.id === selectedId}
              x1={marker.anchorX} y1={marker.anchorY} x2={marker.x} y2={marker.y} />)}
        </svg>}
        {!unavailable && markerLabels.map(({ item, x, y }) => {
          const active = item.entity_id === selectedId;
          const alarm = alarms.has(item.entity_id);
          const issue = effects.issues.get(item.entity_id);
          const fan = effects.fans.get(item.entity_id);
          const marker = positions.get(item.entity_id);
          return (
            <div className="building-marker"
              key={item.entity_id} style={{ left: marker?.x ?? x, top: marker?.y ?? y }}>
              <button type="button" className={`building-pin${item.object_kind === "supply_fan" ? " fan-pin" : ""}${alarm ? " alarm" : ""}${issue ? " fault" : ""}`} aria-label={showName(item.entity_id)}
                aria-pressed={active} onClick={() => onSelect(item.entity_id)}
                onPointerMove={(event) => hoverMarker(item.entity_id, event.clientX, event.clientY)}
                onFocus={(event) => { const bounds = event.currentTarget.getBoundingClientRect(); hoverMarker(item.entity_id, bounds.x + bounds.width / 2, bounds.y + bounds.height / 2); }}
                onBlur={() => setHovered(null)}>
                <MapSymbolIcon item={item} selected={active} highlighted={hovered?.id === item.entity_id}
                  status={alarm || issue ? "alarm" : marked.has(item.entity_id) ? "changed" : signals.has(item.entity_id) ? "reading" : undefined}
                  rotationSeconds={fan && fan.rate > 0 ? 1 / fan.rate : undefined} />
              </button>

            </div>
          );
        })}
        {hovered && hoveredItem && <MapHover item={hoveredItem} position={hovered} room={hoveredRoom} />}
      </div>
    </div>
  );
}
