import { ShapeKind, showName, type SceneObject } from "./scene_file";

export type MapHoverPosition = { id: string; x: number; y: number; width: number; height: number };

export function MapHover({ item, position, room }: { item: SceneObject; position: MapHoverPosition; room?: SceneObject }) {
  return <div className="map-hover" role="tooltip" style={{
    ...(position.x > position.width / 2 ? { right: position.width - position.x + 12 } : { left: position.x + 12 }),
    ...(position.y > position.height / 2 ? { bottom: position.height - position.y + 12 } : { top: position.y + 12 }),
  }}>
    <strong>{showName(item.entity_id)}</strong>
    {item.shape.kind === ShapeKind.Object && <span>{showName(item.object_kind)}</span>}
    {room && <span>Room: {showName(room.entity_id)}</span>}
  </div>;
}
