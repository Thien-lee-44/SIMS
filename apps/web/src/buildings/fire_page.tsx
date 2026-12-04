import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { vietnamTime } from "../pages/display_time";
import { RecordDetails } from "../pages/record_details";
import { ModelResponse } from "./runs/run_controls";
import type { AnalysisAttempt } from "./runs/simulation";
import { FireClock } from "./fire_clock";
import { IncidentReportChat } from "./reports/incident_report_chat";
import { RoomDetails } from "./room_details";
import { ShapeKind, readScene, showName, type BuildingScene, type SceneObject } from "./map/scene_file";
import type { SmokeState } from "./map/smoke_model";
import { Wall, WHOLE_BUILDING } from "./map/view_options";
import { readSimulationOptions, type SimulationRun } from "./runs/simulation";
import "./styles/fire_page.css";

const FloorPlan = lazy(() => import("./map/floor_plan"));
const ThreeViewport = lazy(() => import("./map/three_viewport"));
const empty = new Set<string>();
const effects = { smoke: new Map(), issues: new Map(), fans: new Map() };
type SmokeAirflow = { opening_id: string; from_space_id: string; to_space_id: string };
type Building = { scene: BuildingScene; openings: { id: string; rooms: string[]; floors: string[]; vertical: boolean }[] };
type CoReading = { point_id: string; room_id: string; value: number; unit: "ppm"; observed_at: string };
type FireView = SmokeState & { co_readings?: CoReading[]; scene: BuildingScene; run: SimulationRun; max_seconds: number; max_step_seconds: number; airflow: SmokeAirflow[]; description: string; open_ids: string[] };

async function request<T>(key: string, path: string, body?: unknown, requestId?: string): Promise<T> {
  const response = await fetch("/simulation/fire" + path, {
    method: body === undefined ? "GET" : "POST", cache: "no-store",
    signal: AbortSignal.timeout(15000),
    headers: { Authorization: "Bearer " + key, ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      ...(requestId ? { "Idempotency-Key": requestId } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw new Error(response.status === 403 ? "Sign in to continue this illustration."
    : "The illustration could not be updated. Check the saved reports before retrying.");
  return await response.json() as T;
}

export function FirePage({ accessKey, onClose }: { accessKey: string; onClose: () => void }) {
  const [profiles, setProfiles] = useState<{ id: string; name: string }[]>([]);
  const [profile, setProfile] = useState("");
  const [building, setBuilding] = useState<Building>();
  const [room, setRoom] = useState("");
  const [opened, setOpened] = useState<string[]>([]);
  const [airflow, setAirflow] = useState<SmokeAirflow[]>([]);
  const [view, setView] = useState<FireView>();
  const [attempts, setAttempts] = useState<AnalysisAttempt[]>([]);
  const [analysisError, setAnalysisError] = useState("");
  const [playing, setPlaying] = useState(false);
  const [setupOpen, setSetupOpen] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [floor, setFloor] = useState(WHOLE_BUILDING);
  const [selected, setSelected] = useState<string>();
  const [fit, setFit] = useState(0);
  const [three, setThree] = useState(true);
  const startId = useRef(crypto.randomUUID());
  const map = useRef<HTMLElement>(null);
  const operation = useRef<Promise<void> | null>(null);
  const clock = useRef(new FireClock());
  useEffect(() => () => clock.current.pause(), []);
  useEffect(() => {
    let mounted = true;
    void readSimulationOptions(accessKey).then((result) => {
      if (mounted) { setProfiles(result.profiles); setProfile(result.profiles[0]?.id ?? ""); }
    }).catch((cause: Error) => { if (mounted) setError(cause.message); });
    void request<FireView | null>(accessKey, "").then((value) => {
      if (mounted && value) { setView({ ...value, scene: readScene(JSON.stringify(value.scene)) }); setSetupOpen(false); }
    }).catch((cause: Error) => { if (mounted) setError(cause.message); });
    return () => { mounted = false; };
  }, [accessKey]);
  useEffect(() => {
    if (!profile) return;
    let mounted = true;
    setBuilding(undefined);
    void request<Building>(accessKey, "/building/" + encodeURIComponent(profile)).then((value) => {
      if (!mounted) return;
      const scene = readScene(JSON.stringify(value.scene));
      setBuilding({ ...value, scene }); setRoom(scene.objects.find((item) => item.object_kind === "room")?.entity_id ?? "");
      setOpened([]); setAirflow([]); startId.current = crypto.randomUUID();
    }).catch((cause: Error) => { if (mounted) setError(cause.message); });
    return () => { mounted = false; };
  }, [accessKey, profile]);
  useEffect(() => {
    if (!view?.run.run_id) { setAttempts([]); return; }
    let live = true; let timer: ReturnType<typeof setTimeout>;
    setAttempts([]); setAnalysisError("");
    async function read() {
      try {
        const result = await request<{ attempts: AnalysisAttempt[] }>(accessKey, "/analysis/" + encodeURIComponent(view!.run.run_id!));
        if (!live) return;
        setAttempts(result.attempts); setAnalysisError("");
      } catch { if (live) setAnalysisError("The saved analysis is temporarily unavailable."); }
      if (live) timer = setTimeout(read, 2500);
    }
    void read();
    return () => { live = false; clearTimeout(timer); };
  }, [accessKey, view?.run.run_id]);
  const scene = view?.scene ?? building?.scene;
  const objects = useMemo(() => scene?.objects.filter((item) =>
    floor === WHOLE_BUILDING || item.floor_id === floor) ?? [], [scene, floor]);
  const item = scene?.objects.find((object) => object.entity_id === selected);
  const rooms = building?.scene.objects.filter((object) => object.object_kind === "room") ?? [];
  async function update(path: string, body: unknown, id?: string) {
    const previous = operation.current;
    let complete!: () => void;
    const current = new Promise<void>((resolve) => { complete = resolve; });
    operation.current = current;
    await previous;
    setBusy(true); setError("");
    try {
      const result = await request<FireView>(accessKey, path, body, id);
      setView((current) => ({ ...result, scene: current?.scene.building_hash === result.scene.building_hash
        ? current.scene : readScene(JSON.stringify(result.scene)) }));
    } catch (cause) { clock.current.pause(); setPlaying(false); setError(cause instanceof Error ? cause.message : "Update failed."); throw cause; }
    finally { complete(); if (operation.current === current) { operation.current = null; setBusy(false); } }
  }
  useEffect(() => {
    if (!playing || busy || !view) return;
    if (view.second >= view.max_seconds) { clock.current.pause(); setPlaying(false); return; }
    let timer: ReturnType<typeof setTimeout>;
    let cancelled = false;
    function tick() {
      if (cancelled || !view) return;
      const target = clock.current.target(view.second, view.max_seconds, view.max_step_seconds);
      if (target <= view.second) { timer = setTimeout(tick, clock.current.delay(view.second)); return; }
      void update("/advance", { run_id: view.run.run_id, through_second: target }).catch(() => {});
    }
    timer = setTimeout(tick, clock.current.delay(view.second));
    return () => { cancelled = true; clearTimeout(timer); };
  }, [playing, busy, view]);
  function locate(object: SceneObject) {
    setSelected(object.entity_id); setFloor(object.floor_id); setFit((value) => value + 1);
    requestAnimationFrame(() => { map.current?.scrollIntoView({ block: "start", behavior: "instant" }); map.current?.focus({ preventScroll: true }); });
  }
  return <main className="site-page fire-page">
    <header className="fire-heading"><div><button className="text-button" type="button" onClick={() => { clock.current.pause(); setPlaying(false); onClose(); }}>← Building workspace</button>
      <h1>Fire and smoke</h1></div><span className="simulation-badge">Training exercise · simulated smoke and CO</span>
    </header>
    <details className="fire-setup" open={setupOpen} onToggle={(event) => { if (event.target === event.currentTarget) setSetupOpen(event.currentTarget.open); }}>
      <summary>Scenario setup{view ? " · " + showName(view.origin_room_id) : ""}</summary>
    <section className="filter-panel" aria-label="Fire scenario">
      <label>Building<select value={profile} disabled={busy || playing} onChange={(event) => setProfile(event.target.value)}>
        {profiles.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
      <label>Fire origin room<select value={room} disabled={busy || playing} onChange={(event) => {
        setRoom(event.target.value); startId.current = crypto.randomUUID();
      }}>{rooms.map((item) => <option key={item.entity_id} value={item.entity_id}>{showName(item.entity_id)}</option>)}</select></label>
      <details><summary>Open access links · {opened.length} selected</summary>

        {building?.openings.map((link) => <label key={link.id}><input type="checkbox" checked={opened.includes(link.id)}
          disabled={busy || playing} onChange={(event) => {
            setOpened((items) => event.target.checked ? [...items, link.id] : items.filter((id) => id !== link.id));
            if (!event.target.checked) setAirflow((items) => items.filter((flow) => flow.opening_id !== link.id));
            startId.current = crypto.randomUUID();
          }} />{showName(link.id)} · {link.rooms.map(showName).join(" ↔ ")}</label>)}
      </details>
      {building?.openings.filter((link) => link.vertical && opened.includes(link.id)).map((link) =>
        <label key={link.id}>Smoke flow through {showName(link.id)}
          <select disabled={busy || playing}
            value={airflow.find((flow) => flow.opening_id === link.id)?.from_space_id ?? ""}
            onChange={(event) => {
              const source = event.target.value;
              setAirflow((items) => [...items.filter((flow) => flow.opening_id !== link.id),
                ...(source ? [{ opening_id: link.id, from_space_id: source,
                  to_space_id: link.rooms.find((id) => id !== source)! }] : [])]);
              startId.current = crypto.randomUUID();
            }}>
            <option value="">Natural rise to the upper floor</option>
            {link.rooms.map((source, index) => <option key={source} value={source}>
              Simulated airflow: {showName(source)} ({showName(link.floors[index])}) → {showName(link.rooms[1 - index])}
            </option>)}
          </select>
        </label>)}
      <button type="button" disabled={busy || playing || !room || !building} onClick={() => {
        void update("", { building_id: profile, room_id: room, open_ids: opened, airflow }, startId.current)
          .then(() => { startId.current = crypto.randomUUID(); setSetupOpen(false); setSelected(room); setFloor(WHOLE_BUILDING); setFit((value) => value + 1); })
          .catch(() => {});
      }}>Start new illustration</button>
    </section>
      <details className="fire-model-scope"><summary>Illustration limits</summary><p>Uncalibrated smoke illustration, not a fire-safety prediction. Smoke crosses floors only through selected open links; downward movement requires the configured simulated airflow.</p></details>
    </details>
    {error && <p role="alert">{error}</p>}
    {scene && <section ref={map} tabIndex={-1} className="fire-workspace" aria-label="Fire map">
      <div className="fire-workspace-tools">
    {view && <div className="fire-clock" aria-label="Simulation clock">
      <output aria-label="Playback speed">1×</output>
      <button type="button" disabled={(!playing && busy) || view.second >= view.max_seconds} onClick={() => {
        if (playing) clock.current.pause(); else clock.current.play(view.second);
        setPlaying(!playing);
      }}>{playing ? "Pause" : "Play"}</button>
      <button type="button" disabled={busy || playing || view.second >= view.max_seconds} onClick={() => {
        void update("/advance", { run_id: view.run.run_id, through_second: Math.min(view.max_seconds, view.second + view.max_step_seconds) }).catch(() => {});
      }}>Advance 10 s</button>
    </div>}
      <div className="fire-map-tools"><label>Show floor<select value={floor} onChange={(event) => setFloor(event.target.value)}>
        <option value={WHOLE_BUILDING}>Whole building</option>
        {scene.objects.filter((item) => item.shape.kind === ShapeKind.Floor).map((item) =>
          <option key={item.entity_id} value={item.floor_id}>{showName(item.floor_id)}</option>)}
      </select></label>
      <button type="button" aria-pressed={!three} onClick={() => setThree(false)}>Floor plan</button>
      <button type="button" aria-pressed={three} onClick={() => setThree(true)}>3D view</button>
      {item && <p role="status">Highlighted: {showName(item.entity_id)} · {showName(item.floor_id)}</p>}</div>
      </div>
      <div className="fire-map"><Suspense fallback={<p>Loading map…</p>}>
        {three ? <ThreeViewport objects={objects} focusId={null} corner="front_left" walls={Wall.Cutaway}
          alwaysShowIcons selectedId={selected ?? null} marked={empty} alarms={new Set(view?.layers.map((layer) => layer.room_id))}
          signals={empty} effects={effects} fitRequest={fit} smoke={view} onSelect={setSelected} />
        : <FloorPlan objects={objects} focusId={null} selectedId={selected ?? null} marked={empty}
          alarms={new Set(view?.layers.map((layer) => layer.room_id))} readingIds={empty}
          fitRequest={fit} smoke={view} onSelect={setSelected} onFloor={setFloor} />}
      </Suspense></div>
      {three && <ul className="fire-map-key" aria-label="Map key"><li><i className="key-room" />Room</li><li><i className="key-smoke" />Smoke layer</li><li><i className="key-selected" />Selected</li></ul>}
      {view && <details className="fire-state"><summary>Smoke state · {view.layers.length} rooms</summary>
        <ul className="compact-rows">{view.layers.map((layer) => <li key={layer.room_id}><span>{showName(layer.room_id)}</span><span>Ceiling layer present</span></li>)}</ul>
      </details>}
      {item?.shape.kind === ShapeKind.Space && <RecordDetails title={"Room · " + showName(item.entity_id)}>
        <RoomDetails room={item} scene={scene} run={view?.run} onLocate={locate} />
      </RecordDetails>}
    </section>}
    {view?.co_readings && view.co_readings.length > 0 && <section className="run-model-response" aria-label="Latest CO estimates">
      <h3>Latest CO estimates</h3>
      <p>Current estimate; the report uses readings available when the alert was raised.</p>
      <ul className="compact-rows">{view.co_readings.map((reading) => {
        const location = view.scene.objects.find((object) => object.entity_id === reading.room_id);
        return <li key={reading.point_id}><span>{showName(reading.room_id)}{location ? " · " + showName(location.floor_id) : ""}</span>
          <strong>{reading.value.toFixed(2)} ppm</strong><span>Collected {vietnamTime(reading.observed_at)}</span></li>;
      })}</ul>
      <details><summary>CO model basis</summary><p>Well-mixed zone mass balance using design volume and declared synthetic air exchange. It is not BOPTEST CO, a physical detector reading or an exposure assessment.</p></details>
    </section>}
    {view && attempts.map((attempt) => <ModelResponse key={attempt.execution_id} attempt={attempt} />)}
    {analysisError && <p role="status">{analysisError}</p>}
    {view && <RecordDetails className="fire-reports" title={"Incident reports · " + (view.run.reports?.length ?? 0)}>
      <IncidentReportChat run={view.run} objects={view.scene.objects} visible compactHeading
        onLocate={locate}
        onSendReport={async (report, requestId) => {
          await update("/reports", { run_id: view.run.run_id, room_id: report.room_id, text: report.text }, requestId);
        }} />
    </RecordDetails>}
  </main>;
}
