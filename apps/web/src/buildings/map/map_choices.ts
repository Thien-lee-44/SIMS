import { readScene } from "./scene_file";

export const mapChoices = [
  { id: "ho_chi_minh_city_public_office", name: "Ho Chi Minh City public office" },
  { id: "da_nang_training_centre", name: "Da Nang training centre" },
  { id: "simulation_office", name: "Office building (practice)" },
] as const;

export type MapChoice = typeof mapChoices[number];

export async function openBuiltInMap(choice: MapChoice) {
  const response = await fetch(`/buildings/${choice.id}.json`);
  if (!response.ok) throw new Error("Could not load the building map.");
  const scene = readScene(await response.text());
  if (scene.building_id !== choice.id) throw new Error("The map does not match the selected building.");
  return scene;
}
