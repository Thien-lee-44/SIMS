import { showName, type SceneObject } from "../map/scene_file";
import { COLLECTION_FAILED, type SimulationView } from "./simulation";

const numbers = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });

export function SimulationControls({ item, view, busy, onSwitch }: {
  item: SceneObject;
  view: SimulationView;
  busy: boolean;
  onSwitch: (running: boolean) => void;
}) {
  const { readings } = view;
  const fan = readings.fans.find((entry) => entry.entity_id === item.entity_id);
  if (!fan) return null;

  const airflow = readings.frame.readings.filter((reading) => fan.airflow_ids.includes(reading.entity_id));
  const previous = readings.previous_frame?.readings;
  return (
    <section className="fan-controls" aria-label="Fan simulation controls">
      <h3>Fan input <small>{readings.confirmed ? "BOPTEST" : "Last confirmed reply"}</small></h3>
      <div className="reading" role="status" aria-live="polite">
        <strong>{fan.running ? "On" : "Off"}</strong>
        <span>{fan.override_enabled ? "Override on" : "Model default"} · {numbers.format(fan.input_value)}</span>
        <code>{fan.input_point}</code>
      </div>
      <div className="fan-actions">
        <button type="button" disabled={busy || !readings.confirmed || readings.collection_status === COLLECTION_FAILED || fan.running}
          onClick={() => onSwitch(true)}>Turn fan on</button>
        <button type="button" disabled={busy || !readings.confirmed || readings.collection_status === COLLECTION_FAILED || !fan.running}
          onClick={() => onSwitch(false)}>Turn fan off</button>
      </div>
      {busy && <p className="quiet" role="status">Waiting for BOPTEST.</p>}
      <h3>Airflow </h3>
      {airflow.map((reading) => {
        const before = previous?.find((entry) => entry.point === reading.point);
        return (
          <div key={reading.point} className="reading">
            <span>{showName(reading.entity_id)}</span>
            <strong>{numbers.format(reading.value)} {reading.unit}</strong>
            {before && <span>Before {numbers.format(before.value)} {before.unit}</span>}
            <code>{reading.point}</code>
          </div>
        );
      })}
    </section>
  );
}
