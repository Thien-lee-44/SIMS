import { useEffect, useId, useRef, useState, type ReactNode } from "react";

import type { SmokeState } from "./smoke_model";
import { objectIcon } from "./map_icon";
import { MapHover, type MapHoverPosition } from "./map_hover";
import { separateMarkers } from "./marker_layout";
import { deviceCategory, MapSymbol, MapSymbolIcon } from "./map_symbol";
import { ShapeKind, SceneMount, showName, type FloorShape, type SceneObject } from "./scene_file";
import { objectInSpace } from "./view_options";



type FloorPlanProps = {
  objects: SceneObject[];
  fitRequest?: number;
  smoke?: SmokeState;
  focusId: string | null;
  selectedId: string | null;
  marked: ReadonlySet<string>;
  alarms: ReadonlySet<string>;
  readingIds: ReadonlySet<string>;
  onSelect: (id: string) => void;
  onFloor: (id: string) => void;
};

type PlanBounds = { left: number; top: number; width: number; height: number };

function outlineBounds(points: FloorShape["outline_xz_m"]): PlanBounds {
  const xs = points.map(([x]) => x);
  const zs = points.map(([, z]) => z);
  const left = Math.min(...xs);
  const top = Math.min(...zs);
  return { left, top, width: Math.max(...xs) - left, height: Math.max(...zs) - top };
}

const metres = new Intl.NumberFormat("en", { maximumSignificantDigits: 5, useGrouping: false });

function dimensions(item: SceneObject) {
  const { shape } = item;
  if (shape.kind === ShapeKind.Object) {
    return { label: "Width × height × depth", value: `${shape.size_m.map(metres.format).join(" × ")} m` };
  }
  const { width, height } = outlineBounds(shape.outline_xz_m);
  return {
    label: "Plan extents (X × Z)",
    value: `${metres.format(width)} × ${metres.format(height)} m`,
  };
}

type PlanCategory = "room" | "circulation" | "door" | "sensor" | "equipment" | "floor";

function PlanTarget({ item, selected, category, onSelect, children }: {
  item: SceneObject;
  selected: boolean;
  category: PlanCategory;
  onSelect: (id: string) => void;
  children: ReactNode;
}) {
  const label = `${showName(item.entity_id)} · ${showName(item.object_kind)}`;
  return <g className="floor-plan-target" data-category={category} role="button" tabIndex={0}
    data-entity-id={item.entity_id}
    data-room-id={item.shape.kind === ShapeKind.Space ? item.entity_id : undefined}
    aria-pressed={selected} aria-label={`Select ${label}`}
    onClick={() => onSelect(item.entity_id)} onKeyDown={(event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      onSelect(item.entity_id);
    }}>
    {children}
  </g>;
}

function polygon(points: [number, number][]) {
  return points.map(([x, z]) => `${x},${z}`).join(" ");
}

function MapKey({ objects }: { objects: SceneObject[] }) {
  const headingId = useId();
  const devices = objects.filter((item) => item.shape.kind === ShapeKind.Object);
  const doors = devices.filter((item) => deviceCategory(item) === "door" || ["door", "emergency_exit"].includes(item.object_kind));
  const doorSymbols = [doors.find((item) => deviceCategory(item) === "door"),
    doors.find((item) => deviceCategory(item) !== "door")].filter((item): item is SceneObject => item !== undefined);
  const sensor = devices.find((item) => deviceCategory(item) === "sensor");
  const other = devices.filter((item) => deviceCategory(item) === "equipment" && !doors.includes(item));
  // One real object for each marker treatment keeps the grouped key compact.
  const groups = [
    other.find((item) => ["fan", "coil", "equipment", "air"].includes(objectIcon(item)))
      ?? other.find((item) => !["furniture", "chair", "camera", "power", "light", "alarm"].includes(objectIcon(item))),
    other.find((item) => ["furniture", "chair", "camera"].includes(objectIcon(item))),
    other.find((item) => ["power", "light"].includes(objectIcon(item))),
    other.find((item) => objectIcon(item) === "alarm"),
  ].filter((item): item is SceneObject => item !== undefined);
  const selected = sensor ?? other[0] ?? doors[0];
  const keys = [
    { category: "room", label: "Rooms", symbols: [] },
    { category: "circulation", label: "Circulation", symbols: [] },
    { category: "door", label: "Doors / exits", symbols: doorSymbols },
    { category: "sensor", label: "Sensors", symbols: sensor ? [sensor] : [] },
    { category: "equipment", label: "Other objects", symbols: groups },
    { category: "selected", label: "Selected", symbols: selected ? [selected] : [] },
  ];
  return <section className="floor-plan-key" aria-labelledby={headingId}>
      <h3 id={headingId}>Map key</h3>
      <ul aria-label="Map symbols">
        {keys.filter(({ category, symbols }) => symbols.length > 0 || ["room", "circulation", "selected"].includes(category))
          .map(({ category, label, symbols }) => <li key={category} data-key={category}>
          <span className="plan-key-symbols" aria-hidden="true">
            {(symbols.length === 0 || category === "selected") && <span className="plan-key-swatch" data-category={category} />}
            {symbols.map((item) => <span key={item.entity_id} title={showName(item.object_kind)}>
              <MapSymbolIcon item={item} selected={category === "selected"} />
            </span>)}
          </span>{label}
        </li>)}
      </ul>
  </section>;
}

function doorOpening(item: SceneObject, spaces: SceneObject[]) {
  if (item.shape.kind !== ShapeKind.Object || item.shape.mount !== SceneMount.Doorway) return null;
  const [x, , z] = item.shape.position_m;
  let nearest: { x: number; z: number; dx: number; dz: number; distance: number } | null = null;
  for (const room of spaces) {
    if (room.shape.kind !== ShapeKind.Space) continue;
    const outline = room.shape.outline_xz_m;
    for (let index = 0; index < outline.length; index += 1) {
      const [startX, startZ] = outline[index];
      const [endX, endZ] = outline[(index + 1) % outline.length];
      const dx = endX - startX, dz = endZ - startZ;
      const lengthSquared = dx * dx + dz * dz;
      if (lengthSquared === 0) continue;
      const part = Math.max(0, Math.min(1, ((x - startX) * dx + (z - startZ) * dz) / lengthSquared));
      const wallX = startX + part * dx, wallZ = startZ + part * dz;
      const distance = Math.hypot(x - wallX, z - wallZ);
      if (!nearest || distance < nearest.distance) nearest = { x: wallX, z: wallZ, dx, dz, distance };
    }
  }
  if (!nearest || nearest.distance > 0.5) return null;
  const length = Math.hypot(nearest.dx, nearest.dz);
  const halfWidth = Math.min(0.45, item.shape.size_m[0] / 2);
  const offsetX = nearest.dx / length * halfWidth, offsetZ = nearest.dz / length * halfWidth;
  return <line key={`opening-${item.entity_id}`}
    x1={nearest.x - offsetX} y1={nearest.z - offsetZ}
    x2={nearest.x + offsetX} y2={nearest.z + offsetZ}
    className="plan-door-opening" strokeWidth="0.16" />;
}

function ObjectFootprint({ item, selected, highlighted }: { item: SceneObject; selected: boolean; highlighted: boolean }) {
  if (item.shape.kind !== ShapeKind.Object) return null;
  const [x, , z] = item.shape.position_m;
  const [width, , depth] = item.shape.size_m;
  return <rect className="plan-object-footprint" data-entity-id={item.entity_id}
    data-icon={objectIcon(item)} data-category={deviceCategory(item)} data-selected={selected} data-hovered={highlighted || undefined}
    x={-width / 2} y={-depth / 2} width={width} height={depth}
    transform={`translate(${x} ${z}) rotate(${item.shape.heading_degrees})`}
    pointerEvents="none" vectorEffect="non-scaling-stroke" />;
}

function FloorDrawing({ floor, objects, focusId, selectedId, marked, alarms, readingIds, onSelect, onOpen, requireFocus, smoke }: {
  floor: SceneObject;
  objects: SceneObject[];
  focusId: string | null;
  selectedId: string | null;
  marked: ReadonlySet<string>;
  alarms: ReadonlySet<string>;
  readingIds: ReadonlySet<string>;
  onSelect: (id: string) => void;
  onOpen?: () => void;
  requireFocus: boolean;
  smoke?: SmokeState;
}) {
  const gridId = useId();
  const card = useRef<HTMLElement>(null);
  const [hovered, setHovered] = useState<MapHoverPosition | null>(null);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const drawing = useRef<SVGSVGElement>(null);
  const [camera, setCamera] = useState({ zoom: 1, x: 0, z: 0 });
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  function showHover(target: EventTarget | null, clientX: number, clientY: number, includeFootprint = true) {
    const entity = target instanceof Element ? target.closest<SVGElement>("[data-entity-id]") : null;
    let id = entity?.dataset.entityId;
    // A footprint shows object information without becoming a click target.
    if (includeFootprint && (entity?.dataset.category === "room" || entity?.dataset.category === "circulation")) {
      const matrix = drawing.current?.getScreenCTM();
      if (matrix) {
        const point = new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse());
        const item = [...objects].reverse().find(({ shape }) => {
          if (shape.kind !== ShapeKind.Object) return false;
          const dx = point.x - shape.position_m[0], dz = point.y - shape.position_m[2];
          const angle = -shape.heading_degrees * Math.PI / 180;
          return Math.abs(dx * Math.cos(angle) - dz * Math.sin(angle)) <= shape.size_m[0] / 2
            && Math.abs(dx * Math.sin(angle) + dz * Math.cos(angle)) <= shape.size_m[2] / 2;
        });
        if (item) id = item.entity_id;
      }
    }
    const bounds = card.current?.getBoundingClientRect();
    setHovered(id && bounds ? { id, x: clientX - bounds.left, y: clientY - bounds.top,
      width: bounds.width, height: bounds.height } : null);
  }
  useEffect(() => {
    const node = drawing.current;
    if (!node) return;
    const observer = new ResizeObserver(() => setViewport({ width: node.clientWidth, height: node.clientHeight }));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const node = drawing.current;
    if (!node) return;
    function zoom(event: WheelEvent) {
      // Ordinary wheel input scrolls the workspace, even when this plan has focus.
      if (!event.ctrlKey && !event.metaKey) return;
      if (requireFocus && !node?.contains(document.activeElement)) return;
      const matrix = node?.getScreenCTM();
      if (!node || !matrix) return;
      event.preventDefault();
      setHovered(null);
      const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
      const frame = node.viewBox.baseVal;
      const centerX = frame.x + frame.width / 2;
      const centerZ = frame.y + frame.height / 2;
      const unit = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16
        : event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? node.clientHeight : 1;
      setCamera((value) => {
        const next = Math.max(1, Math.min(8, value.zoom * Math.exp(-event.deltaY * unit * 0.002)));
        if (next === 1) return { zoom: 1, x: 0, z: 0 };
        const shift = 1 - value.zoom / next;
        return { zoom: next, x: value.x + (point.x - centerX) * shift, z: value.z + (point.y - centerZ) * shift };
      });
    }
    node.addEventListener("wheel", zoom, { passive: false });
    return () => node.removeEventListener("wheel", zoom);
  }, [requireFocus]);
  if (floor.shape.kind !== ShapeKind.Floor) return null;
  const spaces = objects.filter((item) => item.shape.kind === ShapeKind.Space);
  const devices = objects.filter((item) => item.shape.kind === ShapeKind.Object);
  const focused = spaces.find((item) => item.entity_id === focusId);
  const bounds = outlineBounds(focused?.shape.kind === ShapeKind.Space ? focused.shape.outline_xz_m : floor.shape.outline_xz_m);
  const padding = Math.max(0.9, Math.min(bounds.width, bounds.height) * 0.04);
  const width = (bounds.width + 2 * padding) / camera.zoom;
  const height = (bounds.height + 2 * padding) / camera.zoom;
  const viewBox = [bounds.left + bounds.width / 2 - width / 2 + camera.x,
    bounds.top + bounds.height / 2 - height / 2 + camera.z, width, height].join(" ");
  const scale = viewport.width && viewport.height ? Math.min(viewport.width / width, viewport.height / height) : 1;
  const left = bounds.left + bounds.width / 2 - width / 2 + camera.x;
  const top = bounds.top + bounds.height / 2 - height / 2 + camera.z;
  const offsetX = (viewport.width - width * scale) / 2, offsetY = (viewport.height - height * scale) / 2;
  const anchors = devices.flatMap((item) => {
    if (item.shape.kind !== ShapeKind.Object) return [];
    const x = (item.shape.position_m[0] - left) * scale + offsetX;
    const y = (item.shape.position_m[2] - top) * scale + offsetY;
    return x >= 0 && x <= viewport.width && y >= 0 && y <= viewport.height ? [{ id: item.entity_id, x, y }] : [];
  });
  const markers = new Map(separateMarkers(anchors, viewport.width, viewport.height, 28).map((marker) => [marker.id, marker]));
  const hoveredItem = objects.find((item) => item.entity_id === hovered?.id);
  const hoveredRoom = hoveredItem?.shape.kind === ShapeKind.Object
    ? spaces.find((room) => room.object_kind === "room" && objectInSpace(hoveredItem, room)) : undefined;
  return <article ref={card} className="floor-plan-card" data-floor-id={floor.floor_id}>
    <div className="floor-plan-heading"><h3>{showName(floor.floor_id)}</h3>
      <div className="plan-zoom" aria-label={`${showName(floor.floor_id)} zoom`}>
        <output>{Math.round(camera.zoom * 100)}%</output>
        <button type="button" onClick={() => setCamera({ zoom: 1, x: 0, z: 0 })}>Fit</button>
        {onOpen && <button type="button" aria-label={`Open ${showName(floor.floor_id)} only`} onClick={onOpen}>Open floor</button>}
      </div>
    </div>
    <svg ref={drawing} className="floor-plan-drawing" viewBox={viewBox} role="group" tabIndex={0}
      data-hover-object={hoveredItem?.shape.kind === ShapeKind.Object || undefined}
      aria-label={`${showName(floor.floor_id)} floor plan`} data-zoomed={camera.zoom > 1}
      aria-description="Hover over a room or object to see its details. Hold Ctrl or Command while scrolling to zoom. Drag to pan after zooming in."
      onPointerDown={(event) => {
        setHovered(null);
        if (requireFocus) event.currentTarget.focus({ preventScroll: true });
        if (camera.zoom <= 1 || event.button !== 0) return;
        drag.current = { x: event.clientX, y: event.clientY, moved: false };
      }}
      onPointerMove={(event) => {
        const start = drag.current;
        if (!start) { showHover(event.target, event.clientX, event.clientY); return; }
        setHovered(null);
        const dx = event.clientX - start.x, dy = event.clientY - start.y;
        if (!start.moved && Math.hypot(dx, dy) < 5) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        const scale = event.currentTarget.getScreenCTM()?.a ?? 1;
        setCamera((value) => ({ ...value, x: value.x - dx / scale, z: value.z - dy / scale }));
        drag.current = { x: event.clientX, y: event.clientY, moved: true };
      }}
      onPointerUp={(event) => {
        if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
      }}
      onPointerCancel={() => { drag.current = null; }}
      onPointerLeave={() => setHovered(null)}
      onFocus={(event) => {
        const bounds = event.target.getBoundingClientRect();
        showHover(event.target, bounds.x + bounds.width / 2, bounds.y + bounds.height / 2, false);
      }}
      onBlur={() => setHovered(null)}
      onClickCapture={(event) => {
        if (drag.current?.moved) { event.preventDefault(); event.stopPropagation(); }
        drag.current = null;
      }}
      onKeyDown={(event) => {
        if (event.key === "Escape") setHovered(null);
        if (requireFocus && event.key === "Escape") {
          const active = document.activeElement;
          if (active instanceof SVGElement && event.currentTarget.contains(active)) active.blur();
          return;
        }
        if (event.target !== event.currentTarget) return;
        const steps: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        const step = steps[event.key];
        if (!step) return;
        event.preventDefault();
        setCamera((value) => ({ ...value, x: value.x + step[0] * width / 10, z: value.z + step[1] * height / 10 }));
      }}>
      <defs><pattern id={gridId} width="1" height="1" patternUnits="userSpaceOnUse">
        <path d="M 1 0 L 0 0 0 1" className="plan-grid" fill="none" vectorEffect="non-scaling-stroke" />
      </pattern></defs>
      <rect x={bounds.left - padding} y={bounds.top - padding} width={bounds.width + 2 * padding}
        height={bounds.height + 2 * padding} fill={`url(#${gridId})`} />
      <PlanTarget item={floor} category="floor" selected={selectedId === floor.entity_id} onSelect={onSelect}>
        <polygon className="plan-outline" points={polygon(floor.shape.outline_xz_m)} vectorEffect="non-scaling-stroke" />
      </PlanTarget>
      {spaces.map((item) => {
        if (item.shape.kind !== ShapeKind.Space) return null;
        return <PlanTarget key={item.entity_id} item={item} category={item.object_kind === "room" ? "room" : "circulation"}
          selected={selectedId === item.entity_id} onSelect={onSelect}>
          <polygon className="plan-outline" data-status={alarms.has(item.entity_id) ? "alarm" : undefined}
            points={polygon(item.shape.outline_xz_m)} vectorEffect="non-scaling-stroke" />
        </PlanTarget>;
      })}
      <g pointerEvents="none" aria-label="Illustrated ceiling smoke">{smoke?.layers.map((layer) => {
        const room = spaces.find((item) => item.entity_id === layer.room_id);
        return room?.shape.kind === ShapeKind.Space ? <polygon key={room.entity_id}
          points={polygon(room.shape.outline_xz_m)} fill="#666b73"
          fillOpacity={Math.min(0.65, 0.18 + layer.depth_m / room.shape.floor_height_m)} /> : null;
      })}</g>
      <g pointerEvents="none">{devices.map((item) => doorOpening(item, spaces))}</g>
      <g className="plan-object-footprints" pointerEvents="none" aria-hidden="true">
        {devices.map((item) => <ObjectFootprint key={item.entity_id} item={item} selected={item.entity_id === selectedId} highlighted={hovered?.id === item.entity_id} />)}
      </g>
      <g pointerEvents="none" aria-hidden="true">{[...markers.values()].filter((marker) =>
        Math.hypot(marker.x - marker.anchorX, marker.y - marker.anchorY) > 1).map((marker) =>
        <line key={marker.id} className="map-marker-link" data-selected={selectedId === marker.id}
          x1={(marker.anchorX - offsetX) / scale + left} y1={(marker.anchorY - offsetY) / scale + top}
          x2={(marker.x - offsetX) / scale + left} y2={(marker.y - offsetY) / scale + top} />)}</g>
      {devices.map((item) => {
        const marker = markers.get(item.entity_id);
        if (!marker) return null;
        return <PlanTarget key={item.entity_id} item={item} category={deviceCategory(item)}
          selected={selectedId === item.entity_id} onSelect={onSelect}>
          <g transform={`translate(${(marker.x - offsetX) / scale + left} ${(marker.y - offsetY) / scale + top}) scale(${24 / (1.04 * scale)})`}>
            <MapSymbol item={item} selected={item.entity_id === selectedId} highlighted={hovered?.id === item.entity_id}
              status={alarms.has(item.entity_id) ? "alarm" : marked.has(item.entity_id) ? "changed" : readingIds.has(item.entity_id) ? "reading" : undefined} />
          </g>
        </PlanTarget>;
      })}
    </svg>
    {hovered && hoveredItem && <MapHover item={hoveredItem} position={hovered} room={hoveredRoom} />}
    {spaces.length === 0 && <p className="floor-plan-empty">No room shapes are available on this floor.</p>}
  </article>;
}

export default function FloorPlan({ objects, focusId, selectedId, marked, alarms, readingIds, onSelect, onFloor, fitRequest = 0, smoke }: FloorPlanProps) {
  const drawings = useRef<HTMLDivElement>(null);
  const floors = objects.filter((item) => item.shape.kind === ShapeKind.Floor).sort((a, b) => {
    if (a.shape.kind !== ShapeKind.Floor || b.shape.kind !== ShapeKind.Floor) return 0;
    return a.shape.elevation_m - b.shape.elevation_m;
  });
  if (floors.length === 0) return <p className="floor-plan-empty">This building has no floor shapes to show.</p>;
  const selected = objects.find((item) => item.entity_id === selectedId);
  const size = selected && dimensions(selected);
  return <div className={floors.length > 1 ? "floor-plan floor-plan-overview" : "floor-plan"}>
    <div className="floor-plan-selection" aria-live="polite">
      {selected && size ? <>
        <div><strong title={showName(selected.entity_id)}>{showName(selected.entity_id)}</strong><span>Type: {showName(selected.object_kind)}</span></div>
        <div><strong title={size.value}>{size.value}</strong><span title={size.label}>{size.label}</span></div>
      </> : <p>Select a space or object to see its type and dimensions.</p>}
    </div>
    {floors.length > 1 && <nav className="floor-plan-quick-floors" aria-label="Jump to floor">
      {floors.map((floor) => <button type="button" key={floor.floor_id} onClick={() => {
        const container = drawings.current;
        const card = Array.from(container?.children ?? []).find((child) => child instanceof HTMLElement && child.dataset.floorId === floor.floor_id);
        if (container && card instanceof HTMLElement) container.scrollTo({ top: card.offsetTop - 6,
          behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
      }}>{showName(floor.floor_id)}</button>)}
    </nav>}
    <div ref={drawings} className={floors.length === 1 ? "floor-plan-drawings floor-plan-single" : "floor-plan-drawings"}>
      {floors.map((floor) => <FloorDrawing key={`${floor.entity_id}:${focusId ?? "floor"}:${fitRequest}`} floor={floor} focusId={focusId}
        objects={objects.filter((item) => item.floor_id === floor.floor_id)}
        selectedId={selectedId} marked={marked} alarms={alarms} readingIds={readingIds} onSelect={onSelect}
        onOpen={floors.length > 1 ? () => onFloor(floor.floor_id) : undefined} requireFocus={floors.length > 1} smoke={smoke} />)}
    </div>
    <MapKey objects={objects} />
  </div>;
}
