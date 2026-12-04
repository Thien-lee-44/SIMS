import { displayReading } from "../pages/display_reading";
import { useState, type ReactNode } from "react";
import { RoomDetails } from "./room_details";

import { MapIcon, objectIcon, type MapIconName } from "./map/map_icon";
import { ShapeKind, showName, type BuildingScene, type SceneObject } from "./map/scene_file";
import type { EquipmentIssue } from "./map/scene_effects";
import { WHOLE_BUILDING, objectInSpace } from "./map/view_options";
import { PracticeDetails } from "./reports/practice_panel";
import type { RecordedRun } from "./runs/recorded_runs";
import { TEMPERATURE_READING, type TelemetryFrame } from "./runs/replay_file";
import type { SimulationView, SimulationRun } from "./runs/simulation";
import { SimulationControls } from "./runs/simulation_controls";

const metreText = new Intl.NumberFormat("en", { maximumSignificantDigits: 12, useGrouping: false });

function isSensor(item: SceneObject): boolean {
  return item.object_kind.endsWith("_sensor") || item.object_kind === "smoke_detector"
    || item.object_kind === "heat_detector";
}

function objectName(item: SceneObject, withinFloor: boolean) {
  const words = item.entity_id.split("_");
  const floor = item.floor_id.replace(/_floor$/, "") + "_";
  return withinFloor && words.length > 1 && item.entity_id.startsWith(floor)
    ? showName(item.entity_id.slice(floor.length)) : showName(item.entity_id);
}

export function ObjectList({ scene, floorId, selectedId, marked, alarms, onFloor, onSelect }: {
  scene: BuildingScene;
  floorId: string;
  selectedId: string | null;
  marked: ReadonlySet<string>;
  alarms: ReadonlySet<string>;
  onFloor: (id: string) => void;
  onSelect: (item: SceneObject) => void;
}) {
  const [search, setSearch] = useState("");
  const [kind, setKind] = useState("");
  const query = search.trim().toLowerCase();
  const floors = scene.objects.filter((item) => item.shape.kind === ShapeKind.Floor);
  const kinds = [...new Set(scene.objects.map((item) => item.object_kind))].sort();
  const showMatches = Boolean(query || kind);
  const matches = showMatches ? scene.objects.filter((item) => (
    (!kind || item.object_kind === kind) && (
      showName(item.entity_id).toLowerCase().includes(query)
      || showName(item.object_kind).toLowerCase().includes(query)
      || item.entity_id.toLowerCase().includes(query)
    )
  )) : [];
  const listButton = (item: SceneObject, withinFloor = true) => (
    <button type="button" key={item.entity_id} className="object-button"
      aria-pressed={selectedId === item.entity_id} onClick={() => onSelect(item)}
    >
      <MapIcon name={objectIcon(item)} className={alarms.has(item.entity_id) ? "alarm-icon" : marked.has(item.entity_id) ? "marked-icon" : undefined} />
      <span>{objectName(item, withinFloor)}</span>
    </button>
  );

  return (
    <section id="building-objects" className="map-panel object-list" aria-label="Floors and objects">
      <div className="explorer-heading">
        <div><MapIcon name="building" /><h2>Explorer</h2></div>
        <span>{scene.objects.length} objects</span>
      </div>
      <div className="panel-heading tree-tools">
        <label className="object-search">
          <span className="screen-reader">Search objects</span>
          <MapIcon name="search" />
          <input type="search" placeholder="Search" value={search}
            onChange={(event) => setSearch(event.currentTarget.value)} />
        </label>
        <details className={kind ? "object-filter has-filter" : "object-filter"}>
          <summary aria-label="Filter objects" title="Filter objects"><MapIcon name="filter" /></summary>
          <label className="filter-options">Object type
            <select value={kind} onChange={(event) => setKind(event.currentTarget.value)}>
              <option value="">All types</option>
              {kinds.map((name) => <option key={name} value={name}>{showName(name)}</option>)}
            </select>
          </label>
        </details>
      </div>
      <div className="tree">
        {showMatches ? (
          matches.length > 0 ? matches.map((item) => listButton(item, false))
            : <p className="quiet">No matching objects.</p>
        ) : (
          <>
            <button className="floor-button" type="button" aria-pressed={floorId === WHOLE_BUILDING}
              onClick={() => onFloor(WHOLE_BUILDING)}>
              <MapIcon name="building" /><span>Whole building</span>
            </button>
            {floors.map((floor) => {
              const objects = scene.objects.filter((item) => item.floor_id === floor.floor_id && item !== floor);
              const spaces = objects.filter((item) => item.shape.kind === ShapeKind.Space);
              const placed = objects.filter((item) => item.shape.kind === ShapeKind.Object);
              const belongsTo = new Map(placed.flatMap((item) => {
                const matches = spaces.filter((room) => objectInSpace(item, room));
                return matches.length === 1 ? [[item.entity_id, matches[0].entity_id] as const] : [];
              }));
              const open = floorId === floor.floor_id;
              const showObjects = open || (floorId === WHOLE_BUILDING && objects.some((item) => item.entity_id === selectedId));
              const floorAlarms = objects.filter((item) => alarms.has(item.entity_id));
              const floorLabel = floorAlarms.some((item) => item.object_kind !== "fire_alarm_panel")
                ? "Smoke report"
                : floorAlarms.length > 0 ? "Panel active" : `${spaces.filter((space) => space.object_kind === "room").length} rooms`;
              return (
                <div className="floor-group" key={floor.floor_id}>
                  <button className="floor-button" type="button" aria-pressed={open}
                    onClick={() => onFloor(floor.floor_id)}>
                    <MapIcon name="chevron" className={showObjects ? "tree-arrow expanded" : "tree-arrow"} />
                    <MapIcon name="floors" />
                    <span>{showName(floor.floor_id)}</span>
                    <small>{floorLabel}</small>
                  </button>
                  {floorId === WHOLE_BUILDING && !showObjects && (
                    <div className="overview-rooms">
                      {spaces.filter((space) => space.object_kind === "room").map((space) => listButton(space))}
                    </div>
                  )}
                  {showObjects && <>
                    {spaces.map((space) => {
                      const children = placed.filter((item) => belongsTo.get(item.entity_id) === space.entity_id);
                      return (
                        <details className="room-group" key={space.entity_id}
                          open={selectedId === space.entity_id || children.some((item) => item.entity_id === selectedId) || undefined}>
                          <summary>
                            <MapIcon name="chevron" className="tree-arrow" />
                            <MapIcon name={objectIcon(space)} />
                            <span>{objectName(space, true)}</span>
                            {children.length > 0 && <small>{children.length}</small>}
                          </summary>
                          {listButton(space)}
                          {children.map((item) => listButton(item))}
                        </details>
                      );
                    })}
                    {placed.filter((item) => !belongsTo.has(item.entity_id)).map((item) => listButton(item))}
                  </>}
                </div>
              );
            })}
          </>
        )}
      </div>
    </section>
  );
}

function displayValue(value: number, unit: string) {
  return displayReading(value, unit);
}

function ObjectProperty({ label, icon, children, title }: {
  label: string;
  icon: MapIconName;
  children: ReactNode;
  title?: string;
}) {
  return (
    <div className="object-property">
      <dt>{label}</dt>
      <dd title={title}>{children}<MapIcon name={icon} className="property-icon" /></dd>
    </div>
  );
}

function ObjectId({ id }: { id: string }) {
  const [result, setResult] = useState<"copied" | "unavailable">();
  async function copy() {
    try {
      await navigator.clipboard.writeText(id);
      setResult("copied");
    } catch {
      setResult("unavailable");
    }
  }

  return (
    <div className="object-property id-property">
      <dt>Object ID</dt>
      <dd>
        <span className="id-value">
          <code>{id}</code>
          <button type="button" aria-label="Copy object ID" title={result === "copied" ? "ID copied" : "Copy object ID"}
            onClick={() => void copy()}>
            <MapIcon name={result === "copied" ? "check" : "copy"} />
          </button>
        </span>
        <span role="status" className={result === "unavailable" ? "copy-message" : "screen-reader"}>
          {result === "copied" ? "Object ID copied." : result === "unavailable" ? "Select the ID to copy it." : ""}
        </span>
      </dd>
    </div>
  );
}

export function Inspector({ item, replay, index, scene, onSelect, onSeek, simulation, busy, onSwitch, allowManualControls, practice, equipment, run }: {
  item: SceneObject | undefined;
  replay: RecordedRun | undefined;
  index: number;
  scene: BuildingScene;
  onSelect: (item: SceneObject) => void;
  onSeek: (index: number) => void;
  simulation?: SimulationView;
  run?: SimulationRun;
  busy: boolean;
  equipment?: EquipmentIssue;
  onSwitch: (running: boolean) => void;
  allowManualControls: boolean;
  practice?: Omit<Parameters<typeof PracticeDetails>[0], "item" | "frame" | "recorded">;
}) {
  if (!item) return null;

  const { shape } = item;
  const frame: TelemetryFrame | undefined = simulation?.readings.frame ?? replay?.readings.frames[index];
  const readings = frame?.readings.filter((reading) => reading.entity_id === item.entity_id) ?? [];
  const controls = replay?.controls.filter((control) => control.entityId === item.entity_id) ?? [];
  const sensor = isSensor(item);
  const space = sensor ? scene.objects.find((object) => objectInSpace(item, object)) : item;
  const related = scene.objects.filter((object) => object !== item && (
    (object.shape.kind === ShapeKind.Object && object.shape.air_handler_id === item.entity_id)
    || (space && isSensor(object) && objectInSpace(object, space))
  ));
  const relatedTitle = item.object_kind === "air_handler" ? "Equipment in this unit"
    : sensor ? "Other sensors in this space" : "Sensors in this space";
  return (
    <>
      <div className="selected-object">
        <span className="selected-icon"><MapIcon name={objectIcon(item)} /></span>
        <div>
          <h3>{showName(item.entity_id)}</h3>
          <small>{showName(item.object_kind)}</small>
        </div>
      </div>
      <div className="inspector-body">
        {sensor && space?.shape.kind === ShapeKind.Space && <button type="button" onClick={() => onSelect(space)}>
          View {showName(space.entity_id)} details
        </button>}
        {shape.kind === ShapeKind.Space && <RoomDetails room={item} scene={scene} frame={frame} run={run} onLocate={onSelect} />}
        <section className="coordinates" aria-label="Object information">
          <dl className="object-details">
            <ObjectId key={item.entity_id} id={item.entity_id} />
            <ObjectProperty label="Type" icon="type">{showName(item.object_kind)}</ObjectProperty>
            <ObjectProperty label="Floor" icon="floors">{showName(item.floor_id)}</ObjectProperty>
            {shape.kind === ShapeKind.Object ? (
              <>
                <ObjectProperty label="Base position (x, y, z)" icon="position" title={shape.position_m.join(", ")}>
                  {shape.position_m.map(metreText.format).join(", ")} m
                </ObjectProperty>
                <ObjectProperty label="Width × height × depth" icon="size" title={shape.size_m.join(" × ")}>
                  {shape.size_m.map(metreText.format).join(" × ")} m
                </ObjectProperty>
                <ObjectProperty label="Heading" icon="heading">{shape.heading_degrees}°</ObjectProperty>
                <ObjectProperty label="Mount" icon="mount">{showName(shape.mount)}</ObjectProperty>
                {shape.support_id && <ObjectProperty label="Mounted under" icon="link">{showName(shape.support_id)}</ObjectProperty>}
                {shape.air_handler_id && <ObjectProperty label="Part of" icon="link">{showName(shape.air_handler_id)}</ObjectProperty>}
              </>
            ) : (
              <>
                <ObjectProperty label="Floor elevation" icon="position">{shape.elevation_m} m</ObjectProperty>
                {shape.kind === ShapeKind.Space ? (
                  <ObjectProperty label="Floor height" icon="height">{shape.floor_height_m} m</ObjectProperty>
                ) : (
                  <ObjectProperty label="Slab depth" icon="size">{shape.slab_depth_m} m</ObjectProperty>
                )}
              </>
            )}
          </dl>
        </section>

        {readings.length > 0 && (
          <section aria-label="Observed readings" className="object-readings">
            <h3 className="readings-heading"><MapIcon name="readings" /> Readings </h3>
            {readings.map((reading) => (
              <div key={reading.point} className="reading measured-reading">
                <span className="reading-icon"><MapIcon name={reading.quantity === TEMPERATURE_READING ? "temperature" : "air"} /></span>
                <div>
                  <span>{showName(reading.quantity)}</span>
                  <strong title={String(reading.value)}>{displayValue(reading.value, reading.unit)}</strong>
                  <span>{simulation ? "Measured by BOPTEST" : "Saved sensor reading"}</span>
                  <code>{reading.point}</code>
                </div>
              </div>
            ))}
            {replay && (
              <div className="reading-history" aria-label="Reading times">
                {replay.readings.frames.map((sample, sampleIndex) => (
                  <button type="button" key={sample.time_seconds} aria-pressed={sampleIndex === index}
                    onClick={() => onSeek(sampleIndex)}>Reading {sampleIndex + 1}</button>
                ))}
              </div>
            )}
          </section>
        )}
        {sensor && readings.length === 0 && !practice?.scene.devices.has(item.entity_id) && (
          <section aria-label="Observed readings" className="object-readings">
            <h3 className="readings-heading"><MapIcon name="readings" /> Readings</h3>
            <div className="empty-readings">
              <MapIcon name="noReading" />
              <p>{frame ? "No readings for this object." : "No run selected."}</p>
            </div>
          </section>
        )}
        {controls.length > 0 && (
          <section aria-label="Recorded simulator controls" className="control-readings">
            <h3>Simulator controls </h3>
            {controls.map((control) => {
              const sample = control.samples[index];
              return (
                <div key={control.point} className="reading">
                  <span>{showName(control.quantity)}</span>
                  {sample ? (
                    <>
                      <strong>{displayValue(sample.value, control.unit)}</strong>
                      <span>Recorded input · {sample.enabled ? "Override on" : "Override off"}</span>
                      {sample.applied !== undefined ? (
                        <span title={control.appliedPoint}>Applied value {displayValue(sample.applied, control.unit)}</span>
                      ) : <span>Applied value unavailable.</span>}
                    </>
                  ) : <p className="quiet">No value at this time.</p>}
                  <code>{control.point}</code>
                </div>
              );
            })}
          </section>
        )}
        {practice && <PracticeDetails {...practice} item={item} frame={frame} recorded={!simulation} />}
        {equipment && <section className="object-readings equipment-status" aria-label="Equipment status">
          <strong>{equipment.status}</strong><span>{equipment.source}</span>
        </section>}
        {simulation && allowManualControls
          && <SimulationControls item={item} view={simulation} busy={busy} onSwitch={onSwitch} />}
        {related.length > 0 && (
          <section className="related-objects">
            <h3>{relatedTitle}</h3>
            {related.map((object) => (
              <button className="object-button" key={object.entity_id} type="button" onClick={() => onSelect(object)}>
                <MapIcon name={objectIcon(object)} />
                <span>{objectName(object, true)}</span>
              </button>
            ))}
          </section>
        )}
      </div>
    </>
  );
}
