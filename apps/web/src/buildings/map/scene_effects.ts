import { SMOKE_DETECTED, type ShownPracticeReport, type SmokeTone } from "../reports/practice_model";
import type { RecordedRun } from "../runs/recorded_runs";
import { AIRFLOW_READING } from "../runs/replay_file";
import type { SimulationReadings } from "../runs/simulation";

export type SmokeReport = { eventId: string; tone: SmokeTone };
export type FanMotion = { rate: number; status: string; source: string };
export type EquipmentIssue = { status: string; source: string };
export type ViewEffects = {
  smoke: ReadonlyMap<string, SmokeReport>;
  issues: ReadonlyMap<string, EquipmentIssue>;
  fans: ReadonlyMap<string, FanMotion>;
};

const FAN_HEALTH = "fan_health";

export function practiceEffects(reports: ShownPracticeReport[]) {
  const smoke = new Map<string, SmokeReport>();
  const issues = new Map<string, EquipmentIssue>();
  for (const { event, objectId, smokeTone, sourceName } of reports) {
    const { payload, entity_refs } = event.evidence_input;
    if (payload.signal === SMOKE_DETECTED || payload.state === "smoke_at_door" || payload.state === "smoke_outside_office") {
      smoke.set(entity_refs[0], { eventId: event.event_id, tone: smokeTone ?? "gray" });
    }
    if (payload.state === "panel_fault_reported" || payload.state === "backup_fault_reported"
      || payload.state === "weak_cooling_reported") {
      const status = payload.state === "weak_cooling_reported" ? "Weak cooling reported" : "Fault reported";
      issues.set(objectId, { status, source: sourceName ?? "Practice report" });
    }
    if (payload.state === "panel_reported_normal" && issues.has(objectId)) {
      issues.set(objectId, { status: "Reports disagree", source: sourceName ?? "Practice report" });
    }
  }
  return { smoke, issues };
}

export function fanEffects(simulation: SimulationReadings | undefined, replay: RecordedRun | undefined, frame: number) {
  const fans = new Map<string, FanMotion>();
  const issues = new Map<string, EquipmentIssue>();
  if (simulation?.confirmed) {
    const airflow = new Map(simulation.frame.readings.filter((reading) => reading.quantity === AIRFLOW_READING)
      .map((reading) => [reading.entity_id, reading.value]));
    for (const fan of simulation.fans) {
      const values = fan.airflow_ids.flatMap((id) => {
        const value = airflow.get(id);
        return value === undefined ? [] : [value];
      });
      if (!values.length) continue;
      const rate = values.reduce((total, value) => total + value, 0) / values.length;
      fans.set(fan.entity_id, {
        rate: fan.running ? rate : 0,
        status: fan.running ? (rate > 0 ? "Running" : "No airflow") : "Off",
        source: fan.running ? "BOPTEST airflow" : "BOPTEST fan input",
      });
    }
  }
  for (const control of replay?.controls ?? []) {
    if (control.quantity !== FAN_HEALTH || control.normal <= 0) continue;
    const sample = control.samples[frame];
    if (!sample) continue;
    const value = sample.applied ?? (sample.enabled ? sample.value : control.normal);
    const rate = value / control.normal;
    const source = sample.applied === undefined ? "Recorded fan setting" : "Recorded fan feedback";
    const status = rate === 0 ? "Off" : rate < 1 ? "Reduced fan setting" : "Running";
    fans.set(control.entityId, { rate, status, source });
    if (rate > 0 && rate < 1) issues.set(control.entityId, { status, source });
  }
  return { fans, issues };
}
