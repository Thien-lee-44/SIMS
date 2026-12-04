import { MapGlyph, objectIcon } from "./map_icon";
import { SceneMount, ShapeKind, type SceneObject } from "./scene_file";

import "./map_symbol.css";

type SymbolProps = {
  item: SceneObject;
  selected: boolean;
  highlighted?: boolean;
  status?: "alarm" | "changed" | "reading";
  rotationSeconds?: number;
};

export function deviceCategory(item: SceneObject) {
  if (item.shape.kind === ShapeKind.Object && item.shape.mount === SceneMount.Doorway) return "door";
  if (item.object_kind.includes("sensor") || item.object_kind.endsWith("_detector")) return "sensor";
  return "equipment";
}

export function MapSymbol({ item, selected, highlighted, status, rotationSeconds }: SymbolProps) {
  const category = deviceCategory(item);
  const icon = objectIcon(item);
  return <g className="map-symbol" data-entity-id={item.entity_id} data-category={category}
    data-icon={icon} data-selected={selected} data-hovered={highlighted || undefined} data-status={status}>
    {category === "door" ? <>
      <path className="map-symbol-body map-symbol-door" d="M -.28 .28 V -.28 H .28 V .28 Z" />
      <path className="map-symbol-swing" d="M -.15 .15 A .24 .24 0 0 1 .15 -.15" fill="none" strokeWidth=".055" />
    </> : <>
      {category === "sensor" ? <circle className="map-symbol-body" r=".29" />
        : icon === "alarm" ? <path className="map-symbol-body" d="M0 -.35 .34 .29 H-.34Z" />
        : icon === "power" || icon === "light" ? <path className="map-symbol-body" d="M0 -.37 .37 0 0 .37 -.37 0Z" />
        : <rect className="map-symbol-body" x="-.29" y="-.29" width=".58" height=".58" rx=".04" />}
      <g transform="translate(-.21 -.21) scale(.0175)" fill="none" stroke="currentColor"
        strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
        <g className={rotationSeconds ? "map-symbol-turning" : undefined}
          style={rotationSeconds ? { animationDuration: `${rotationSeconds}s` } : undefined}><MapGlyph name={icon} /></g>
      </g>
    </>}
    {status && <circle className="map-symbol-status" cx=".27" cy="-.27" r=".105" />}
    <circle r=".44" className="map-symbol-ring" />
    <circle r=".46" fill="transparent" />
  </g>;
}

export function MapSymbolIcon(props: SymbolProps) {
  return <svg className="map-symbol-icon" viewBox="-.52 -.52 1.04 1.04" aria-hidden="true" focusable="false">
    <MapSymbol {...props} />
  </svg>;
}
