import { showName, type BuildingScene } from "./scene_file";

/** Labels are bound to an exact registered entity and its own floor. */
export function reportLocationLabels(scene: BuildingScene): Record<string, string> {
  const result: Record<string, string> = { [scene.building_id]: showName(scene.building_id) };
  for (const item of scene.objects) {
    if (scene.objects.filter((other) => other.entity_id === item.entity_id).length !== 1) continue;
    result[item.entity_id] = showName(item.entity_id)
      + (item.entity_id !== item.floor_id ? " · " + showName(item.floor_id) : "");
  }
  return result;
}
