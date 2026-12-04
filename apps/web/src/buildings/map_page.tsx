import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";

import { readRecordLocation } from "../pages/navigation";
import { FirePage } from "./fire_page";
import { SavedIncidentReports } from "./reports/saved_incident_reports";
import { SavedReportMap } from "./reports/saved_report_map";
import { IncidentReportChat } from "./reports/incident_report_chat";
import { mapChoices, openBuiltInMap, type MapChoice } from "./map/map_choices";
import { MapIcon } from "./map/map_icon";
import { alarmObjects, openPractice, readPracticePlan, showPracticeReports, type PracticePlan, type PracticeState } from "./reports/practice_model";
import { PracticeControls, type LightSetting } from "./reports/practice_panel";
import { changedControls, readRunFolder, type RecordedRun } from "./runs/recorded_runs";
import { readTelemetry, ReplayFileError } from "./runs/replay_file";
import { fanEffects, practiceEffects } from "./map/scene_effects";
import { ModelResponse, RunControls } from "./runs/run_controls";
import { ShapeKind, readScene, showName, type BuildingScene, type FloorShape, type SceneObject, type SpaceShape } from "./map/scene_file";
import {
  COLLECTION_COMPLETED, COLLECTION_FAILED, COLLECTION_WAITING, REPORT_WAITING, SimulationRequestError,
  analyzeIncident, openSimulation, readAnalysisAttempt, readAnalysisAttempts, readSimulationOptions,
  readSimulationReadings, readSimulationRun, sendPeopleReport, startSimulationRun, prepareSimulationRun, stopSimulationRun,
  switchFan, type AnalysisAttempt, type AnalysisResponse, type SimulationOptions, type SimulationRun, type SimulationView,
} from "./runs/simulation";
import { CORNERS, TOP_CORNER, Wall, WALL_STYLES, WHOLE_BUILDING, objectInSpace, type Corner, type WallStyle } from "./map/view_options";
import { ViewChoice } from "./map/view_choice";

import "./workspace.css";
import { Inspector, ObjectList } from "./object_panels";
import { PanelResize } from "./panel_resize";
import type { CSSProperties } from "react";
import { clearSimulationSession, readSimulationSession } from "./runs/simulation_session";

const FloorPlan = lazy(() => import("./map/floor_plan"));
const ThreeViewport = lazy(() => import("./map/three_viewport"));
const directoryInput = { webkitdirectory: "" };
const noPractice: PracticeState = { caseId: "", reportCount: 0 };

function ReplayTimeline({ runs, run, index, onRun, onSeek, targets, onSelect }: {
  runs: RecordedRun[];
  run: RecordedRun;
  index: number;
  onRun: (id: string) => void;
  onSeek: (index: number) => void;
  targets: SceneObject[];
  onSelect: (item: SceneObject) => void;
}) {
  const { readings } = run;
  return (
    <section className="replay" aria-label="Saved readings">
      <div className="replay-heading">
        {runs.length > 1 ? (
          <label className="run-choice">Recorded run
            <select value={readings.run_id} onChange={(event) => onRun(event.currentTarget.value)}>
              {runs.map((item) => <option key={item.readings.run_id} value={item.readings.run_id}>{item.name}</option>)}
            </select>
          </label>
        ) : <h2>{run.name}</h2>}
        <div className="replay-time">
          <label htmlFor="reading-time">Reading</label>
          <output htmlFor="reading-time">{index + 1} of {readings.frames.length}</output>
        </div>
      </div>
      <input id="reading-time" type="range" min={0} max={readings.frames.length - 1} step={1} value={index}
        aria-valuetext={"Reading " + (index + 1) + " of " + readings.frames.length} disabled={readings.frames.length < 2}
        onChange={(event) => onSeek(event.currentTarget.valueAsNumber)} />
      {targets.length > 0 && (
        <div className="run-targets"><span>Changed controls</span>
          {targets.map((item) => (
            <button key={item.entity_id} type="button" onClick={() => onSelect(item)}>
              {showName(item.entity_id)}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

export function MapPage({ locationSearch = window.location.search, active = true }: { locationSearch?: string; active?: boolean }) {
  const linked = readRecordLocation(locationSearch);
  const requestedIncidentId = linked.incident ?? null;
  const linkedAnalysis = useRef<HTMLElement>(null);
  const [showFire, setShowFire] = useState(false);
  const [previewScene, setPreviewScene] = useState<BuildingScene | null>(null);
  const [savedAnalysisError, setSavedAnalysisError] = useState("");
  const [savedScene, setSavedScene] = useState<BuildingScene | null>(null);
  const [savedMapChoice, setSavedMapChoice] = useState<MapChoice>();
  const [loadingMap, setLoadingMap] = useState<MapChoice>();
  const [simulationKey] = useState(readSimulationSession);
  const [workspaceTab, setWorkspaceTab] = useState<"map" | "reports">("map");
  const [explorerOpen, setExplorerOpen] = useState(true);
  const [selectionOpen, setSelectionOpen] = useState(true);
  const [explorerWidth, setExplorerWidth] = useState(220);
  const [selectionWidth, setSelectionWidth] = useState(300);
  const [splitPercent, setSplitPercent] = useState(50);
  const [stackViews, setStackViews] = useState(() => matchMedia("(max-width: 650px)").matches);
  useEffect(() => {
    const query = matchMedia("(max-width: 650px)");
    const resize = () => setStackViews(query.matches);
    query.addEventListener("change", resize);
    return () => query.removeEventListener("change", resize);
  }, []);
  const [simulation, setSimulation] = useState<SimulationView>();
  const [runOptions, setRunOptions] = useState<SimulationOptions>();
  const [connectionMode, setConnectionMode] = useState<"checking" | "scheduled" | "manual">("checking");
  const [operatorRun, setOperatorRun] = useState<SimulationRun>();
  const [profileId, setProfileId] = useState("");
  const [scenarioId, setScenarioId] = useState("");
  const [runBusy, setRunBusy] = useState(false);
  const [analysisChoice, setAnalysisChoice] = useState("");
  const [analysisReportId, setAnalysisReportId] = useState("");
  const [analyzing, setAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState<AnalysisResponse>();
  const [savedAnalysis, setSavedAnalysis] = useState<{ incidentId: string; attempts: AnalysisAttempt[] }>();
  const incidentId = requestedIncidentId || operatorRun?.incident_id;
  const sceneRunId = useRef<string | null>(null);
  const selectionRunId = useRef<string | null>(null);
  const [showSimulation, setShowSimulation] = useState(Boolean(simulationKey));
  const [sending, setSending] = useState(false);
  const [showDetails, setShowDetails] = useState(true);
  const [showPractice, setShowPractice] = useState(false);
  const [practicePlan, setPracticePlan] = useState<PracticePlan>();
  const [practiceState, setPracticeState] = useState(noPractice);
  const [lights, setLights] = useState<ReadonlyMap<string, LightSetting>>(() => new Map());
  const [mobilePanel, setMobilePanel] = useState<"objects" | "details" | null>(null);
  const [runs, setRuns] = useState<RecordedRun[]>([]);
  const [runId, setRunId] = useState("");
  const [frameIndex, setFrameIndex] = useState(0);
  const [error, setError] = useState("");
  const [floorId, setFloorId] = useState(WHOLE_BUILDING);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [viewStyle, setViewStyle] = useState<"2d" | "3d" | "combined">("2d");
  const [expandedMap, setExpandedMap] = useState(false);
  const useThree = viewStyle === "3d";
  const showThree = viewStyle !== "2d";
  const [corner, setCorner] = useState<Corner>("front_left");
  const [walls, setWalls] = useState<WallStyle>(Wall.Cutaway);
  const [alwaysShowIcons, setAlwaysShowIcons] = useState(false);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [viewChange, setViewChange] = useState(0);
  const uploadNumber = useRef(0);
  const readingsUploadNumber = useRef(0);
  const showIncidentChat = showSimulation && connectionMode === "scheduled";
  const scene = showSimulation ? (simulation?.scene.building_id === profileId ? simulation.scene : previewScene) : savedScene ?? simulation?.scene ?? null;
  const peopleReportRunId = operatorRun?.status === "running" && operatorRun.run_id === sceneRunId.current
    && simulation?.readings.confirmed && !runBusy ? operatorRun.run_id : null;

  const practice = useMemo(() => !showSimulation && savedScene && practicePlan
    ? openPractice(savedScene, practicePlan) : undefined,
    [savedScene, showSimulation, practicePlan]);
  const practiceCase = practice?.cases.find(({ id }) => id === practiceState.caseId) ?? practice?.cases[0];
  const practiceReports = useMemo(
    () => practiceCase ? showPracticeReports(practiceCase, practiceState.reportCount) : [],
    [practiceCase, practiceState.reportCount],
  );
  const alarms = useMemo(() => alarmObjects(practiceReports, practice?.alarmPanel ?? ""), [practice, practiceReports]);
  const mapScene = useMemo(() => scene && practice ? { ...scene, objects: [...scene.objects, ...practice.objects] } : scene,
    [scene, practice]);

  const floors = useMemo(
    () => mapScene?.objects.filter((item): item is SceneObject & { shape: FloorShape } => item.shape.kind === ShapeKind.Floor) ?? [],
    [mapScene],
  );
  const visibleObjects = useMemo(() => (
    mapScene?.objects.filter((item) => floorId === WHOLE_BUILDING || item.floor_id === floorId) ?? []
  ), [mapScene, floorId]);
  const focused = visibleObjects.find((item): item is SceneObject & { shape: SpaceShape } =>
    item.entity_id === focusId && item.shape.kind === ShapeKind.Space);
  const topFloor = useThree && corner === TOP_CORNER && floorId === WHOLE_BUILDING && floors.length > 1
    ? floors.reduce((highest, floor) => floor.shape.elevation_m > highest.shape.elevation_m ? floor : highest)
    : undefined;
  const viewObjects = useMemo(() => {
    if (topFloor) return visibleObjects.filter((item) => item.floor_id === topFloor.floor_id);
    if (focused) {
      return visibleObjects.filter((item) => item === focused || item.shape.kind === ShapeKind.Floor
        || objectInSpace(item, focused, true));
    }
    return visibleObjects;
  }, [focused, topFloor, visibleObjects]);
  const selected = viewObjects.find((item) => item.entity_id === selectedId);
  const replay = showSimulation ? undefined : runs.find((item) => item.readings.run_id === runId);
  const fans = showSimulation ? simulation?.readings.fans : undefined;
  const marked = useMemo(
    () => new Set(fans?.map((fan) => fan.entity_id)
      ?? (replay ? changedControls(replay).map((control) => control.entityId) : [])),
    [fans, replay],
  );
  const frame = showSimulation ? simulation?.readings.frame : replay?.readings.frames[frameIndex];
  const effects = useMemo(() => {
    const reported = practiceEffects(practiceReports);
    const equipment = fanEffects(showSimulation ? simulation?.readings : undefined, replay, frameIndex);
    return { smoke: reported.smoke, fans: equipment.fans, issues: new Map([...reported.issues, ...equipment.issues]) };
  }, [practiceReports, showSimulation, simulation, replay, frameIndex]);
  const equipment = selected && (effects.issues.get(selected.entity_id)
    ?? (showSimulation ? undefined : effects.fans.get(selected.entity_id)));
  const readingIds = useMemo(() => new Set(frame?.readings.map((reading) => reading.entity_id)), [frame]);
  const targets = scene?.objects.filter((item) => marked.has(item.entity_id)) ?? [];
  const roomCount = visibleObjects.filter((item) => item.object_kind === "room").length;
  const viewMode = viewStyle === "combined" ? "Split view" : useThree ? "3D view" : "Floor plan";
  const viewName = focused ? showName(focused.entity_id) : floorId === WHOLE_BUILDING ? "Whole building" : showName(floorId);

  const showScene = useCallback((parsed: BuildingScene, choice?: MapChoice) => {
    readingsUploadNumber.current += 1;
    setSavedScene(parsed);
    setSavedMapChoice(choice);
    setRuns([]);
    setPracticeState(noPractice);
    setShowPractice(false);
    setLights(new Map());
    setRunId("");
    setFrameIndex(0);
    setError("");
    setViewStyle("2d");
    setFocusId(null);
    setMobilePanel(null);
    const firstFloor = parsed.objects.find((item) => item.shape.kind === ShapeKind.Floor)?.floor_id;
    setFloorId(firstFloor ?? WHOLE_BUILDING);
    setSelectedId(parsed.objects.find((item) => item.floor_id === firstFloor && item.object_kind === "room")?.entity_id ?? null);
    setShowDetails(true);
    setViewChange((value) => value + 1);
  }, []);

  const chooseMap = useCallback(async (choice: MapChoice) => {
    const request = ++uploadNumber.current;
    setLoadingMap(choice);
    setError("");
    try {
      const parsed = await openBuiltInMap(choice);
      if (request === uploadNumber.current) showScene(parsed, choice);
    } catch {
      if (request === uploadNumber.current) setError(`Could not open ${choice.name}. Choose a map to retry.`);
    } finally {
      if (request === uploadNumber.current) setLoadingMap(undefined);
    }
  }, [showScene]);

  useEffect(() => {
    if (simulationKey) return;
    void chooseMap(mapChoices[0]);
    return () => { uploadNumber.current += 1; };
  }, [chooseMap, simulationKey]);

  useEffect(() => {
    if (!active) { setExpandedMap(false); return; }
  }, [active]);

  useEffect(() => {
    if (!showSimulation || !simulationKey || simulation?.scene.building_id === profileId) return;
    const choice = mapChoices.find((item) => item.id === profileId);
    if (!choice) return;
    let cancelled = false;
    setPreviewScene(null);
    void openBuiltInMap(choice).then((value) => { if (!cancelled) setPreviewScene(value); })
      .catch(() => { if (!cancelled) setError("Could not load this building map. Select another building or reopen Building."); });
    return () => { cancelled = true; };
  }, [simulationKey, simulation?.scene.building_id, profileId, showSimulation]);

  useEffect(() => {
    if (!expandedMap) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setExpandedMap(false); };
    window.addEventListener("keydown", close);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", close);
    };
  }, [expandedMap]);

  useEffect(() => {
    const cancel = new AbortController();
    void fetch("/buildings/office_practice.json", { signal: cancel.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("Could not load building practice data.");
        return readPracticePlan(await response.text());
      })
      .then((plan) => { if (!cancel.signal.aborted) setPracticePlan(plan); })
      .catch((problem: unknown) => {
        if (!cancel.signal.aborted && !simulationKey) {
          setError(problem instanceof Error ? problem.message : "Could not load building practice data.");
        }
      });
    return () => cancel.abort();
  }, [simulationKey]);

  useEffect(() => {
    if (!simulationKey) return;
    history.replaceState(null, "", location.pathname + location.search);
    const cancel = new AbortController();
    void readSimulationOptions(simulationKey, cancel.signal)
      .then((options) => {
        if (cancel.signal.aborted) return;
        setRunOptions(options);
        setConnectionMode("scheduled");
        setProfileId(options.profiles[0]?.id ?? "");
        setScenarioId(options.profiles[0]?.scenarios[0]?.id ?? "");
      })
      .catch(async (problem: unknown) => {
        if (cancel.signal.aborted) return;
        if (problem instanceof SimulationRequestError && problem.status === 404) {
          try {
            const view = await openSimulation(simulationKey, cancel.signal);
            if (cancel.signal.aborted) return;
            setConnectionMode("manual");
            setSimulation(view);
            setFloorId(view.scene.objects.find((item) => item.shape.kind === ShapeKind.Floor)?.floor_id ?? WHOLE_BUILDING);
          } catch (openError) {
            if (openError instanceof SimulationRequestError && openError.status === 403) clearSimulationSession();
            if (!cancel.signal.aborted) setError(openError instanceof Error ? openError.message : "Could not open the simulation.");
          }
          return;
        }
        setError(problem instanceof Error ? problem.message : "Could not load building options.");
        if (problem instanceof SimulationRequestError && problem.status === 403) {
          clearSimulationSession();
        }
      });
    return () => cancel.abort();
  }, [simulationKey]);

  useEffect(() => {
    if (!active || !simulationKey || connectionMode !== "scheduled") return;
    const cancel = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      try {
        const run = await readSimulationRun(simulationKey, cancel.signal);
        if (cancel.signal.aborted) return;
        setOperatorRun(run);
        if (run.run_id && run.run_id !== sceneRunId.current
            && (run.status === "running" || run.status === "completed" || run.status === "stopped")) {
          try {
            const view = await openSimulation(simulationKey, cancel.signal);
            if (cancel.signal.aborted) return;
            sceneRunId.current = run.run_id;
            setSimulation(view);
            setFloorId(view.scene.objects.find((item) => item.shape.kind === ShapeKind.Floor)?.floor_id ?? WHOLE_BUILDING);
            setSelectedId(null);
          } catch (problem) {
            if (!cancel.signal.aborted) setError(problem instanceof Error ? problem.message : "Live readings are unavailable. The building map remains available.");
          }
        }
      } catch (problem) {
        if (!cancel.signal.aborted) setError(problem instanceof Error ? problem.message : "Could not read the building run.");
      }
      if (!cancel.signal.aborted) timer = setTimeout(() => void refresh(), 2000);
    };
    void refresh();
    return () => { cancel.abort(); clearTimeout(timer); };
  }, [simulationKey, connectionMode, active]);

  useEffect(() => {
    if (!simulationKey || !incidentId || analyzing) return;
    const cancel = new AbortController();
    setSavedAnalysis(undefined); setSavedAnalysisError("");
    const reading = linked.execution && requestedIncidentId
      ? readAnalysisAttempt(simulationKey, incidentId, linked.execution, cancel.signal).then((attempt) => ({ attempts: [attempt] }))
      : readAnalysisAttempts(simulationKey, incidentId, cancel.signal);
    void reading.then(({ attempts }) => {
        if (!cancel.signal.aborted) setSavedAnalysis({ incidentId, attempts });
      })
      .catch((problem: unknown) => {
        if (!cancel.signal.aborted) setSavedAnalysisError(problem instanceof Error ? problem.message : "Could not read saved analyses.");
      });
    return () => cancel.abort();
  }, [simulationKey, incidentId, analyzing, linked.execution, requestedIncidentId]);

  useEffect(() => {
    if (!active || !simulationKey || !incidentId || !runOptions?.automatic_analysis || requestedIncidentId) return;
    const cancel = new AbortController();
    const timer = setInterval(() => {
      void readAnalysisAttempts(simulationKey, incidentId, cancel.signal)
        .then(({ attempts }) => { if (!cancel.signal.aborted) setSavedAnalysis({ incidentId, attempts }); })
        .catch((problem: unknown) => { if (!cancel.signal.aborted) setSavedAnalysisError(
          problem instanceof Error ? problem.message : "Could not read the automatic analysis."); });
    }, 2000);
    return () => { cancel.abort(); clearInterval(timer); };
  }, [active, simulationKey, incidentId, runOptions?.automatic_analysis, requestedIncidentId]);

  useEffect(() => {
    if (active && linked.execution && !linked.target && !linked.report && savedAnalysis?.attempts.some((item) => item.execution_id === linked.execution)) {
      linkedAnalysis.current?.scrollIntoView({ block: "start", behavior: "instant" });
      linkedAnalysis.current?.focus({ preventScroll: true });
    }
  }, [active, linked.execution, linked.target, linked.report, savedAnalysis]);

  useEffect(() => {
    const run = operatorRun;
    if (!run?.run_id || !run.profile_id || !run.scenario_id || selectionRunId.current === run.run_id) return;
    const profile = runOptions?.profiles.find((item) => item.id === run.profile_id);
    if (!profile?.scenarios.some((item) => item.id === run.scenario_id)) return;
    setProfileId(run.profile_id);
    setScenarioId(run.scenario_id);
    selectionRunId.current = run.run_id;
  }, [operatorRun, runOptions]);

  const collectEvery = simulation?.collect_every_seconds;
  useEffect(() => {
    const key = simulationKey;
    if (!showSimulation || !key || !collectEvery || sending) return;
    const cancel = new AbortController();
    const readingRunId = sceneRunId.current;
    const delay = Math.min(2000, collectEvery * 1000);
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      try {
        const readings = await readSimulationReadings(key, cancel.signal);
        if (!cancel.signal.aborted && readingRunId === sceneRunId.current) {
          setSimulation((view) => view && { ...view, readings });
        }
      } catch {
        if (!cancel.signal.aborted && readingRunId === sceneRunId.current) {
          setSimulation((view) => view && { ...view, readings: { ...view.readings, confirmed: false } });
        }
      }
      if (!cancel.signal.aborted) timer = setTimeout(() => void refresh(), delay);
    };
    timer = setTimeout(() => void refresh(), delay);
    return () => { cancel.abort(); clearTimeout(timer); };
  }, [showSimulation, simulationKey, collectEvery, sending, operatorRun?.run_id]);

  async function openFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (!file) return;
    const request = ++uploadNumber.current;
    setLoadingMap(undefined);
    try {
      const parsed = readScene(await file.text());
      if (request !== uploadNumber.current) return;
      showScene(parsed);
    } catch {
      if (request === uploadNumber.current) setError("Choose a JSON building scene exported by SIMS.");
    }
  }

  async function openReadings(event: ChangeEvent<HTMLInputElement>, folder: boolean) {
    const files = Array.from(event.currentTarget.files ?? []);
    event.currentTarget.value = "";
    if (files.length === 0 || !scene) return;
    const request = ++readingsUploadNumber.current;
    try {
      const loaded = folder ? await readRunFolder(files, scene) : [{
        name: "Recorded readings", readings: readTelemetry(await files[0].text(), scene), controls: [],
      }];
      if (request !== readingsUploadNumber.current) return;
      setRuns(loaded);
      setRunId(loaded[0].readings.run_id);
      setFrameIndex(0);
      setError("");
    } catch (problem) {
      if (request === readingsUploadNumber.current) {
        setError(problem instanceof ReplayFileError ? problem.message : "Choose a valid recorded run.");
      }
    }
  }

  function showFloor(next: string) {
    setFloorId(next);
    setFocusId(null);
    if (next !== WHOLE_BUILDING && selected?.floor_id !== next) setSelectedId(null);
  }

  function selectObject(item: SceneObject) {
    setFloorId(item.floor_id);
    setViewChange((value) => value + 1);
    setSelectionOpen(true);
    if (focused && item !== focused && !objectInSpace(item, focused, true)) setFocusId(null);
    setSelectedId(item.entity_id);
    setShowDetails(true);
  }

  function seek(index: number) {
    if (replay && Number.isInteger(index) && index >= 0 && index < replay.readings.frames.length) setFrameIndex(index);
  }

  function selectRun(id: string) {
    const currentTime = replay?.readings.frames[frameIndex].time_seconds;
    const frameAtTime = runs.find((item) => item.readings.run_id === id)?.readings.frames
      .findIndex((frame) => frame.time_seconds === currentTime);
    setRunId(id);
    setFrameIndex(Math.max(0, frameAtTime ?? 0));
  }

  function changeMode(operator: boolean) {
    if (operator === showSimulation) return;
    readingsUploadNumber.current += 1;
    uploadNumber.current += 1;
    setLoadingMap(undefined);
    setPracticeState(noPractice);
    setShowPractice(false);
    setShowSimulation(operator);
    setError("");
    if (savedScene && savedScene.building_hash !== simulation?.scene.building_hash) {
      setViewStyle("2d");
      setFocusId(null);
      setFloorId(WHOLE_BUILDING);
      setSelectedId(null);
    }
  }

  function choosePracticeCase(caseId: string) {
    setPracticeState({ caseId, reportCount: 0 });
    setLights(new Map());
  }

  function nextPracticeReport() {
    if (!practiceCase || practiceState.reportCount >= practiceCase.reports.length) return;
    setPracticeState({ caseId: practiceCase.id, reportCount: practiceState.reportCount + 1 });
  }

  function switchRoomLight(space: string) {
    setLights((values) => {
      const current = values.get(space) ?? { on: true, second: 0 };
      return new Map(values).set(space, { on: !current.on, second: current.second + 1 });
    });
  }

  function chooseProfile(id: string) {
    setProfileId(id);
    setScenarioId(runOptions?.profiles.find((item) => item.id === id)?.scenarios[0]?.id ?? "");
  }

  async function prepareRun() {
    if (!simulationKey || !profileId || !scenarioId || runBusy || analyzing) return;
    setRunBusy(true); setError("");
    try { setOperatorRun(await prepareSimulationRun(simulationKey, profileId, scenarioId)); }
    catch (problem) { setError(problem instanceof Error ? problem.message : "Could not prepare this run."); }
    finally { setRunBusy(false); }
  }

  async function startRun() {
    if (!simulationKey || !profileId || !scenarioId || runBusy || analyzing) return;
    setRunBusy(true);
    setError("");
    setAnalysis(undefined);
    try {
      const run = await startSimulationRun(simulationKey, profileId, scenarioId);
      sceneRunId.current = null;
      setSimulation(undefined);
      setOperatorRun(run);
      setFloorId(WHOLE_BUILDING);
      setSelectedId(null);
      setShowSimulation(true);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not start this run.");
    } finally {
      setRunBusy(false);
    }
  }

  async function stopRun() {
    if (!simulationKey || runBusy) return;
    setRunBusy(true);
    setError("");
    try {
      setOperatorRun(await stopSimulationRun(simulationKey));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not stop this run.");
    } finally {
      setRunBusy(false);
    }
  }

  async function analyzeRun() {
    if (!simulationKey || !operatorRun?.incident_id || analyzing
        || !runOptions?.analysis_configurations.includes(analysisChoice)) return;
    setAnalyzing(true);
    setError("");
    setAnalysis(undefined);
    try {
      setAnalysis(await analyzeIncident(simulationKey, operatorRun.incident_id, analysisChoice, analysisReportId));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Could not analyze this incident.");
      try {
        const saved = await readAnalysisAttempts(simulationKey, operatorRun.incident_id, new AbortController().signal);
        setSavedAnalysis({ incidentId: operatorRun.incident_id, attempts: saved.attempts });
      } catch { /* Keep the original error if the saved result cannot be read. */ }
    } finally {
      setAnalyzing(false);
    }
  }

  async function sendFanCommand(running: boolean) {
    if (!simulationKey || !simulation || !selected || sending || !simulation.readings.confirmed
        || simulation.readings.collection_status === COLLECTION_FAILED || runOptions) return;
    const { entity_id } = selected;
    const time = simulation.readings.frame.time_seconds;
    setSending(true);
    setError("");
    try {
      const readings = await switchFan(simulationKey, entity_id, running, time);
      setSimulation({ ...simulation, readings });
    } catch (problem) {
      try {
        setSimulation(await openSimulation(simulationKey));
      } catch {
        setSimulation({ ...simulation, readings: { ...simulation.readings, confirmed: false } });
      }
      setError(problem instanceof Error ? problem.message : "BOPTEST did not confirm the command.");
    } finally {
      setSending(false);
    }
  }

  if (showFire && simulationKey && !requestedIncidentId) return <FirePage accessKey={simulationKey} onClose={() => setShowFire(false)} />;

  if (requestedIncidentId) {
    const attempts = savedAnalysis?.incidentId === requestedIncidentId
      ? savedAnalysis.attempts.filter((item) => !linked.execution || item.execution_id === linked.execution) : [];
    return <main className="saved-building-analysis">
      <h1>Saved building analysis</h1>
      {savedAnalysisError && <p role="alert">{savedAnalysisError}</p>}
      {!simulationKey && <p>Sign in to read this saved analysis.</p>}
      {simulationKey && !attempts.length && !savedAnalysisError && <p role="status">{savedAnalysis?.incidentId === requestedIncidentId ? "No analysis response has been saved for this incident." : "Loading the selected saved response…"}</p>}
      {simulationKey && <SavedReportMap key={requestedIncidentId} incidentId={requestedIncidentId} targetId={linked.target} reportId={linked.report} active={active} />}
      {attempts.map((attempt) => <section key={attempt.execution_id} ref={attempt.execution_id === linked.execution ? linkedAnalysis : undefined}
        tabIndex={-1} className={attempt.execution_id === linked.execution ? "selected-record" : undefined} aria-label="Saved analysis" data-execution-id={attempt.execution_id}>
        <ModelResponse attempt={attempt} showSavedLink={false} />

      </section>)}
      <a href="?page=building" data-page="building">Back to building workspace</a>
    </main>;
  }

  const files = (
    <div className="file-actions">
      <p>Start a simulation or replay a saved run.</p>
          {simulationKey && (
            <div className="view-buttons mode-buttons" aria-label="Data source">
              <button type="button" aria-pressed={showSimulation} disabled={sending}
                onClick={() => changeMode(true)}>Simulation</button>
              <button type="button" aria-pressed={!showSimulation} disabled={sending}
                onClick={() => changeMode(false)}>Replay saved data</button>
            </div>
          )}
          {!showSimulation && <label className="open-scene">Open scene file
            <input type="file" accept=".json,application/json" onChange={openFile} />
          </label>}
          {scene && !showSimulation && <>
            <label className="open-scene readings-file">Open readings file
              <input type="file" accept=".json,application/json" onChange={(event) => void openReadings(event, false)} />
            </label>
            <label className="open-scene run-files">Open run folder
              <input type="file" {...directoryInput} onChange={(event) => void openReadings(event, true)} />
            </label>
          </>}
        </div>
  );

  return (
    <main className={scene ? "map-page has-scene" : "map-page"} data-mobile-panel={mobilePanel ?? "map"}
      data-explorer={explorerOpen} data-selection={selectionOpen}>
      <header className="map-header">
        <div className="header-name">
          <p className="app-name">SIMS</p>
          <div>
            <h1>{scene ? (!showSimulation && savedMapChoice ? savedMapChoice.name : showName(scene.building_id)) : "Building map"}</h1>
          </div>
        </div>
        <div className="workspace-summary">
          {!showSimulation ? <label className="building-map-choice">Building map
            <select value={loadingMap?.id ?? savedMapChoice?.id ?? ""} onChange={(event) => {
              const choice = mapChoices.find(({ id }) => id === event.currentTarget.value);
              if (choice) void chooseMap(choice);
            }}>
              <option value="" disabled>{savedScene ? "Imported scene" : "Choose a building"}</option>
              {mapChoices.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
            </select>
          </label> : <div><span>Data source</span><strong>{simulation ? "BOPTEST simulation" : "Building map"}</strong></div>}
          {scene && <div><span>Building scope</span><strong>{floors.length} floors <span aria-hidden="true">·</span> {mapScene?.objects.filter((item) => item.object_kind === "room").length} rooms</strong></div>}
          <details className="workspace-files">
            <summary><MapIcon name="settings" />Data &amp; files</summary>
            {files}
          </details>
        </div>
      </header>

      {simulationKey && showIncidentChat && <RunControls options={runOptions} run={operatorRun}
        profileId={profileId} scenarioId={scenarioId} busy={runBusy} analyzing={analyzing}
        analysis={analysis?.result.incident_id === incidentId ? analysis : undefined}
        analysisChoice={analysisChoice} onAnalysisChoice={setAnalysisChoice}
        reportId={analysisReportId} onReport={setAnalysisReportId}
        savedAttempts={savedAnalysis && savedAnalysis.incidentId === incidentId ? savedAnalysis.attempts : []}
        onProfile={chooseProfile} onScenario={setScenarioId} onStart={() => void startRun()} onPrepare={() => void prepareRun()}
        onStop={() => void stopRun()} onAnalyze={() => void analyzeRun()} />}

      {simulationKey && runOptions?.fire_illustration_available && <button type="button" onClick={() => setShowFire(true)}>Fire and smoke illustration</button>}
      {error && <p className="file-error" role="alert">{error}</p>}
      {loadingMap && <p className="map-loading" role="status">Opening {loadingMap.name}…</p>}
      <div className="workspace-switcher" aria-label="Workspace controls">
        <button type="button" className="desktop-panel-toggle" aria-expanded={explorerOpen}
          aria-controls="building-objects" onClick={() => setExplorerOpen(!explorerOpen)}>Explorer</button>
        <button type="button" className="compact-panel-toggle" aria-expanded={mobilePanel === "objects"}
          onClick={() => setMobilePanel(mobilePanel === "objects" ? null : "objects")}>Explorer</button>
        <div className="workspace-tabs" role="tablist" aria-label="Building workspace">
          <button type="button" id="workspace-map-tab" role="tab" aria-selected={!showIncidentChat || workspaceTab === "map"}
            tabIndex={!showIncidentChat || workspaceTab === "map" ? 0 : -1}
            aria-controls="workspace-map" onClick={() => { setWorkspaceTab("map"); setMobilePanel(null); }}
            onKeyDown={(event) => { if (showIncidentChat && event.key === "ArrowRight") {
              setWorkspaceTab("reports"); document.getElementById("workspace-reports-tab")?.focus();
            } }}>Building map</button>
          {showIncidentChat && <button type="button" id="workspace-reports-tab" role="tab"
            tabIndex={workspaceTab === "reports" ? 0 : -1}
            aria-selected={workspaceTab === "reports"} aria-controls="workspace-reports"
            onClick={() => { setWorkspaceTab("reports"); setMobilePanel(null); }}
            onKeyDown={(event) => { if (event.key === "ArrowLeft") {
              setWorkspaceTab("map"); document.getElementById("workspace-map-tab")?.focus();
            } }}>Incident chat <span>{operatorRun?.reports?.length ?? 0}</span></button>}
        </div>
        <button type="button" className="desktop-panel-toggle" aria-expanded={selectionOpen}
          aria-controls="building-details" onClick={() => setSelectionOpen(!selectionOpen)}>Selection</button>
        <button type="button" className="compact-panel-toggle" aria-expanded={mobilePanel === "details"}
          onClick={() => setMobilePanel(mobilePanel === "details" ? null : "details")}>Selection</button>
      </div>
      <div className="map-layout" data-expanded={expandedMap} style={{
        "--explorer-width": `${explorerOpen && mapScene ? explorerWidth : 0}px`,
        "--selection-width": `${selectionOpen && mapScene ? selectionWidth : 0}px`,
      } as CSSProperties}>
        {mapScene && <ObjectList key={mapScene.building_hash} scene={mapScene} floorId={floorId} selectedId={selected?.entity_id ?? null}
          marked={marked} alarms={alarms} onFloor={showFloor} onSelect={selectObject} />}
        <PanelResize label="Resize Explorer" value={explorerWidth} minimum={180} maximum={360} onChange={setExplorerWidth} />
        <div className="workspace-center">
        <section id="workspace-map" role="tabpanel" aria-labelledby="workspace-map-tab"
          className="map-panel map-view" hidden={showIncidentChat && workspaceTab !== "map"}>
          {scene && <div className="viewport-heading">
            <div><MapIcon name={useThree ? "cube" : "floors"} /><h2>{viewName}</h2></div>
            <span>{viewMode}</span>
          </div>}
          {scene && (
            <div className="view-actions" aria-label="View options">
              <div className="map-toolbar-top">
                <div className="view-buttons view-mode-group" role="group" aria-label="View mode">
                <button type="button" aria-pressed={viewStyle === "2d"} onClick={() => setViewStyle("2d")}><MapIcon name="floors" />Floor plan</button>
                <button type="button" aria-pressed={useThree} onClick={() => setViewStyle("3d")}><MapIcon name="cube" />3D view</button>
                <button type="button" aria-pressed={viewStyle === "combined"} onClick={() => setViewStyle("combined")}>Split view</button>
                </div>
                <button type="button" aria-pressed={expandedMap} onClick={() => setExpandedMap(!expandedMap)}>
                  <MapIcon name="fit" />{expandedMap ? "Restore workspace" : "Expand map"}
                </button>
              </div>
              <div className="view-context-controls">
                <ViewChoice label="Show floors" value={floorId} onChange={showFloor} options={[
                  { value: WHOLE_BUILDING, label: "Whole building" },
                  ...floors.map((floor) => ({ value: floor.floor_id, label: showName(floor.floor_id) })),
                ]} />
                  <button className="room-focus-action" type="button" disabled={!focused && selected?.object_kind !== "room"} onClick={() => {
                    if (focused) setFocusId(null);
                    else if (selected) { setFloorId(selected.floor_id); setFocusId(selected.entity_id); }
                  }}>{focused ? "Show floor" : "Focus room"}</button>
                {practiceCase && <button type="button" aria-pressed={showPractice}
                  onClick={() => setShowPractice(!showPractice)}>Practice</button>}
              </div>
            </div>
          )}
          <div className="map-canvas" data-view={viewStyle} style={{ "--split-percent": `${splitPercent}%` } as CSSProperties}>
            {scene ? (
              <>
                <Suspense fallback={<p className="view-message">Loading the map.</p>}>
                  {!useThree && <div className="map-pane map-pane-plan" aria-label="2D view">
                    <FloorPlan key={scene.building_hash} objects={viewObjects} focusId={focusId} fitRequest={viewChange}
                      selectedId={selectedId} marked={marked} alarms={alarms} readingIds={readingIds} onFloor={showFloor}
                      onSelect={(id) => { setSelectedId(id); setShowDetails(true); }} />
                  </div>}
                  {viewStyle === "combined" && <PanelResize label="Resize map views" value={splitPercent}
                    minimum={25} maximum={75} proportional axis={stackViews ? "y" : "x"} onChange={setSplitPercent} />}
                  {showThree && <div className="map-pane map-pane-three" aria-label="3D view">
                    <div className="three-map-tools">
                      <ViewChoice label="Walls" value={walls} onChange={(value) => setWalls(value as WallStyle)}
                        options={Object.entries(WALL_STYLES).map(([value, label]) => ({ value, label }))} />
                      <ViewChoice label="Corner" value={corner} onChange={(value) => setCorner(value as Corner)}
                        options={Object.entries(CORNERS).map(([value, label]) => ({ value, label }))} />
                      <ViewChoice label="Icons" value={alwaysShowIcons ? "always" : "focus"}
                        onChange={(value) => setAlwaysShowIcons(value === "always")}
                        options={[{ value: "always", label: "Always show" }, { value: "focus", label: "On focus" }]} />
                      <button type="button" onClick={() => setViewChange((value) => value + 1)}><MapIcon name="fit" />Fit 3D</button>
                    </div>
                    <div className="three-map-stage">
                    <ThreeViewport key={scene.building_hash} objects={viewObjects} focusId={focusId} corner={corner} walls={walls}
                      alwaysShowIcons={alwaysShowIcons}
                      selectedId={selectedId} marked={marked} alarms={alarms} signals={readingIds} fitRequest={viewChange} effects={effects}
                      onSelect={(id) => { setSelectedId(id); setShowDetails(true); }} />
                    </div>
                  </div>}
                </Suspense>
              </>
            ) : (
              <div className="view-message">
                <h2>{showSimulation ? error ? "Simulation unavailable" : operatorRun?.status === "idle" ? "Choose a building" : "Opening the simulation" : "Choose a building map"}</h2>
              </div>
            )}
          </div>
          {scene && <div className="view-footer">
            <p className="view-status" role="status" aria-live="polite">
                  <strong>{viewName}</strong>
                  <span>{viewMode}{useThree && corner === TOP_CORNER ? " · Top view" : ""}
                    {topFloor ? ` · ${showName(topFloor.floor_id)} shown`
                      : ` · ${focused ? "1 room" : roomCount + " rooms"}${floorId === WHOLE_BUILDING ? ` · ${floors.length} floors` : ""}`}
                  </span>
                  {showSimulation && simulation && (
                    <span>{!simulation.readings.confirmed ? "Last confirmed reading"
                      : simulation.readings.collection_status === COLLECTION_FAILED ? "Could not save readings"
                      : simulation.readings.collection_status === COLLECTION_WAITING ? "Waiting to save readings"
                      : simulation.readings.collection_status === REPORT_WAITING ? "Waiting for report"
                      : simulation.readings.collection_status === COLLECTION_COMPLETED ? "Readings saved"
                      : "Simulation"}
</span>
                  )}
                </p>
          </div>}
          {practice && practiceCase && showPractice && (
            <PracticeControls scene={practice} state={{ ...practiceState, caseId: practiceCase.id }}
              reports={practiceReports}
              onChoose={choosePracticeCase} onNext={nextPracticeReport}
              onReset={() => choosePracticeCase(practiceCase.id)}
              onLocate={(id) => {
                const item = mapScene?.objects.find((entry) => entry.entity_id === id);
                if (item) selectObject(item);
              }} />
          )}
          {replay && <ReplayTimeline runs={runs} run={replay} index={frameIndex} onSeek={seek}
            targets={targets} onSelect={selectObject} onRun={selectRun} />}
        </section>
        {showIncidentChat && <section id="workspace-reports" className="map-panel reports-view" role="tabpanel"
          aria-labelledby="workspace-reports-tab" hidden={workspaceTab !== "reports"}>
          {workspaceTab === "reports" && <SavedIncidentReports key={profileId + ":" + (operatorRun?.run_id ?? "")} buildingId={profileId}
            activeIncidentId={operatorRun?.profile_id === profileId ? operatorRun.incident_id : null}>
          <IncidentReportChat key={operatorRun?.run_id} run={operatorRun} visible={workspaceTab === "reports"}
            objects={operatorRun?.run_id === sceneRunId.current ? mapScene?.objects ?? [] : []}
            onSendReport={simulationKey && peopleReportRunId ? async (report, requestId) => {
              try {
                await sendPeopleReport(simulationKey, { run_id: peopleReportRunId, ...report }, requestId);
              } catch (problem) {
                if (problem instanceof SimulationRequestError && problem.status === 403) clearSimulationSession();
                throw problem;
              }
            } : undefined}
            onLocate={(item) => {
              selectObject(item);
              setFloorId(item.floor_id);
              setFocusId(null);
              setWorkspaceTab("map");
              setMobilePanel(null);
              setSelectionOpen(true);
            }} />
          </SavedIncidentReports>}
        </section>}
        </div>
        <PanelResize label="Resize Selection" value={selectionWidth} minimum={260} maximum={440}
          direction={-1} onChange={setSelectionWidth} />
        {mapScene && (
          <aside id="building-details" className="map-panel inspector" aria-label="Object details">
            <div className="inspector-top">
              <div className="panel-heading inspector-heading">
                <div><p className="workspace-eyebrow">Selection</p><h2>Object details</h2></div>
                <button type="button" className="details-button"
                  aria-expanded={showDetails} aria-label={showDetails ? "Close object details" : "Open object details"}
                  onClick={() => setShowDetails(!showDetails)}>
                  <MapIcon name={showDetails ? "close" : "plus"} />
                </button>
              </div>
            </div>
            {showDetails && <Inspector item={selected} replay={replay} index={frameIndex} scene={mapScene} equipment={equipment} run={showSimulation ? operatorRun : undefined}
              practice={practice ? { scene: practice, lights, alarms, reports: practiceReports, onLight: switchRoomLight } : undefined}
              onSelect={selectObject} onSeek={seek} simulation={showSimulation ? simulation : undefined}
              onSwitch={(running) => void sendFanCommand(running)} busy={sending}
              allowManualControls={connectionMode === "manual"} />}
            {showDetails && !selected && <p className="inspector-empty">Select a room or device on the map to inspect its details.</p>}
          </aside>
        )}
      </div>
      {showSimulation && !simulation && !error && operatorRun?.status === "starting" &&
        <p className="workspace-status" role="status">Connecting simulation…</p>}

    </main>
  );
}
