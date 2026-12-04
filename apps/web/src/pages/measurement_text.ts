import type { EvidenceTime, MeasurementGroup } from "../buildings/runs/simulation";
import { showName } from "../buildings/map/scene_file";
import { vietnamTime } from "./display_time";
import { displayReading } from "./display_reading";

/** Resolve display tokens only against this statement's cited, checked samples. */
export function measurementText(value: string, references: unknown, groups: readonly MeasurementGroup[], labels: Readonly<Record<string, string>> = {}, evidenceTimes: readonly EvidenceTime[] = []): string {
  const ids = new Set(Array.isArray(references) ? references.flatMap((ref) =>
    typeof ref === "string" ? [ref] : ref && typeof ref === "object" && "evidence_id" in ref && typeof ref.evidence_id === "string" ? [ref.evidence_id] : []) : []);
  const scope = groups.map((group) => ({ ...group, samples: group.samples.filter((sample) => ids.has(sample.evidence_id)) }))
    .filter((group) => group.samples.length > 0);
  const clock = (second: number) => {
    const samples = scope.flatMap((group) => group.samples.filter((sample) => sample.simulation_second === second));
    const times = new Set(samples.map((sample) => vietnamTime(sample.collected_at)));
    return times.size === 1 && !times.has("Time unavailable") ? [...times][0] : "Collection time unavailable";
  };
  // The syntax says these are observation offsets. Durations and unrelated numbers are not changed.
  let shown = value.replace(/\s*\(scenario clock [^()]*\)/gi, "");
  shown = shown.replace(/\b(?:at\s+)?simulation\s+(?:second|time)\s+(\d+(?:\.\d+)?)(?:\s*s\b)?/gi,
    (_whole, second: string) => "for the measurement collected " + clock(Number(second)));
  shown = shown.replace(/Simulation\s*\+\s*(\d+(?:\.\d+)?)\s*min\s+(\d+(?:\.\d+)?)\s*s\b/gi,
    (_whole, minutes: string, seconds: string) => clock(Number(minutes) * 60 + Number(seconds)));
  shown = shown.replace(/Simulation \+([\d.,+\s]+(?:and\s+\+?\d+(?:\.\d+)?)?)\s*min\b/gi,
    (_whole, offsets: string) => offsets.match(/\d+(?:\.\d+)?/g)!.map((number) => clock(Number(number) * 60)).join("; "));
  shown = shown.replace(/\bat (\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)*(?:\s*,?\s*and\s+\d+(?:\.\d+)?)?)\s+(?:seconds?|s)\b/gi,
    (_whole, offsets: string) => "at " + offsets.match(/\d+(?:\.\d+)?/g)!.map((number) => clock(Number(number))).join("; "));
  shown = shown.replace(/Simulation \+(\d{2}):(\d{2}):(\d{2})/g,
    (_whole, hours: string, minutes: string, seconds: string) => clock(Number(hours) * 3600 + Number(minutes) * 60 + Number(seconds)));
  for (const group of scope) {
    for (const sample of group.samples) {
      const time = vietnamTime(sample.collected_at);
      if (time !== "Time unavailable") {
        const old = time.replace(", ", " ").replace(" Hanoi time", " ICT");
        shown = shown.split(old).join(time);
        if (sample.collected_at) shown = shown.split(sample.collected_at).join(time);
      }
    }
  }
  const knownValues = scope.flatMap((group) => group.samples.flatMap((sample) =>
    [sample.reported_value, ...sample.operating_references.map((item) => item.reference_value),
      ...(sample.model_expectations ?? []).filter((item) => ids.has(item.evidence_id)).map((item) => item.expected_value)]
      .map((number) => ({ number, unit: group.unit }))));
  for (const group of groups) for (const parameter of group.model_parameters ?? []) {
    if (ids.has(parameter.evidence_id) && Number.isFinite(parameter.value)) knownValues.push({ number: parameter.value, unit: parameter.unit });
  }
  const temporalDeltas = scope.filter((group) => ["K", "kelvin", "Kelvin", "degK", "°K"].includes(group.unit))
    .flatMap((group) => group.samples.flatMap((first, index) => group.samples.slice(index + 1)
      .filter((last) => first.collected_at && last.collected_at && last.collected_at > first.collected_at)
      .map((last) => last.reported_value - first.reported_value)));
  const matchesDisplayedDelta = (token: string) => {
    const number = Number(token.replace("−", "-"));
    const digits = token.includes(".") ? token.split(".")[1].length : 0;
    return temporalDeltas.some((delta) => Math.abs(Math.abs(delta) - Math.abs(number)) <=
      0.5 * 10 ** -digits + Number.EPSILON * Math.max(1, Math.abs(delta)));
  };
  // This grammar explicitly denotes a change, not an absolute temperature.
  // Both displayed endpoints must agree with cited same-channel temporal changes.
  shown = shown.replace(/((?:rose|increased|decreased|fell) by\s+)([+−-]?\d+(?:\.\d+)?)\s*(–|—|to)\s*([+−-]?\d+(?:\.\d+)?)\s+K\b/gi,
    (whole, prefix: string, first: string, separator: string, last: string) =>
      matchesDisplayedDelta(first) && matchesDisplayedDelta(last) ? `${prefix}${first}${separator === "to" ? " to " : separator}${last} °C` : whole);
  const matchesRounded = (token: string, number: number) => {
    const digits = token.includes(".") ? token.split(".")[1].length : 0;
    return Math.abs(Number(token.replace("−", "-")) - number) <=
      0.5 * 10 ** -digits + Number.EPSILON * Math.max(1, Math.abs(number));
  };
  const checkedDisplay = (token: string, unit: string) => {
    const matches = knownValues.filter((item) => item.unit === unit && matchesRounded(token, item.number));
    const displays = new Set(matches.map((item) => displayReading(item.number, item.unit)));
    return displays.size === 1 ? [...displays][0] : null;
  };
  const unconvertedRanges: string[] = [];
  // A shared-unit range is converted only when both exact endpoints are checked.
  shown = shown.replace(/(?<![\d.])([+-]?\d+(?:\.\d+)?)\s+to\s+([+-]?\d+(?:\.\d+)?)\s+(K|kg\/s|ppm)(?![\w/])/g,
    (whole, first: string, last: string, unit: string) => {
      if (![first, last].every((token) => checkedDisplay(token, unit) !== null)) {
        unconvertedRanges.push(whole); return `⟦unconverted-range-${unconvertedRanges.length - 1}⟧`;
      }
      return checkedDisplay(first, unit) + " to " + checkedDisplay(last, unit);
    });
  // Known design/model parameters keep their original semantic qualifier in prose.
  for (const item of knownValues) {
    const token = String(item.number).replaceAll(".", "\\.");
    const unit = item.unit.replace(/[.*+?^$()|[\]\\{}]/g, "\\$&");
    shown = shown.replace(new RegExp("(?<![\\d.])" + token + "\\s+" + unit + "(?![\\w/])", "g"), () => displayReading(item.number, item.unit));
  }
  // Resolve model-rounded absolute values only when cited values have one display result.
  shown = shown.replace(/(?<![\d.])([+-]?\d+(?:\.\d+)?)\s+(K|kg\/s|ppm)(?![\w/])/g,
    (whole, token: string, unit: string) => checkedDisplay(token, unit) ?? whole);
  shown = shown.replace(/⟦unconverted-range-(\d+)⟧/g, (_whole, index: string) => unconvertedRanges[Number(index)]);
  // Convert only a temperature difference numerically supported by these cited pairs.
  // The nearby comparison words distinguish a delta from an absolute temperature.
  shown = shown.replace(/(?<![\d.])([+−-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s+(K|kelvin|Kelvin|degK|°K)(?![\w/])/g,
    (whole, token: string, _unit: string, offset: number) => {
      const before = shown.slice(Math.max(0, offset - 80), offset);
      const after = shown.slice(offset + whole.length, offset + whole.length + 40);
      if (!/\b(?:difference|delta|change|increase|decrease|excess|subtraction|fell|rose|dropped)\b[^.!?]*$/i.test(before)
          && !/^\s*(?:above|below|higher|lower|warmer|cooler|different)\b/i.test(after)
          && !/^[^.!?]{0,60}\btemperature (?:decrease|increase|change)\b/i.test(after)) return whole;
      const value = Number(token.replace("−", "-"));
      const matches = scope.some((group) => ["K", "kelvin", "Kelvin", "degK", "°K"].includes(group.unit)
        && group.samples.some((sample) => sample.operating_references.some((reference) => {
          const expected = Math.abs(reference.reported_minus_reference);
          const representation = Number.EPSILON * (Math.abs(sample.reported_value) + Math.abs(reference.reference_value) + expected);
          return Math.abs(Math.abs(value) - expected) <= representation;
        })));
      return matches || matchesDisplayedDelta(token) ? displayReading(value, "K", true).replace(/^\+/, "") : whole;
    });
  // Non-numeric indicators also have their own validated observation clock.
  const eventClocks = evidenceTimes.filter((row) => ids.has(row.evidence_id) && row.field === "observed_at"
    && ["collected", "reported", "illustration_indicator_recorded"].includes(row.clock));
  for (const row of eventClocks) {
    const time = vietnamTime(row.timestamp);
    if (time === "Time unavailable") continue;
    const sameId = new Set(eventClocks.filter((other) => other.evidence_id === row.evidence_id).map((other) => other.timestamp));
    if (sameId.size !== 1) continue;
    shown = shown.split(time.replace(", ", " ").replace(" Hanoi time", " ICT")).join(time);
    shown = shown.split(row.timestamp).join(time);
  }
  // A legacy clock without an exact sample binding must not masquerade as collection time.
  shown = shown.replace(/\b(?:collected\s+)?\d{1,2} [A-Za-z]{3} \d{4}(?:,)? \d{2}:\d{2}:\d{2}(?:\.\d+)? ICT\b/gi,
    "Collection time unavailable");
  // A unit name attached to a registered sensor denotes its displayed reading unit.
  // It is not a free-standing number or an inferred physical quantity.
  for (const group of groups) {
    if (!["K", "kelvin", "Kelvin", "degK", "°K"].includes(group.unit)) continue;
    for (const id of [group.entity_id, group.point]) {
      shown = shown.split(id + " (K)").join(id + " (°C)");
    }
  }
  // Use only identifiers registered in the cited measurement groups, longest first.
  const names = new Map(groups.flatMap((group) => [
    [group.point, labels[group.entity_id] ?? showName(group.entity_id)], [group.entity_id, labels[group.entity_id] ?? showName(group.entity_id)], [group.room_id, labels[group.room_id] ?? showName(group.room_id)],
  ] as [string, string][]));
  for (const [id, label] of Object.entries(labels)) {
    names.set(id, label);
    const parts = id.split("_");
    if (parts.length > 2) names.set(parts.slice(0, -2).join(" ") + " " + parts.slice(-2).join("_"), label);
  }
  // Resolve a registered human label in prose too; repeated room names remain
  // ambiguous unless the stored identifier or floor already disambiguates them.
  const aliases = new Map<string, Set<string>>();
  for (const [id, label] of names) {
    for (const alias of [id, showName(id)]) {
      const key = alias.toLowerCase();
      if (!aliases.has(key)) aliases.set(key, new Set());
      aliases.get(key)!.add(label);
    }
  }
  const unique = new Map([...aliases].filter(([, values]) => values.size === 1)
    .map(([key, values]) => [key, [...values][0]]));
  const choices = [...unique.keys()].sort((a, b) => b.length - a.length)
    .map((id) => id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (choices.length) {
    shown = shown.replace(new RegExp("(?<![A-Za-z0-9_:-])(?:" + choices.join("|") + ")(?![A-Za-z0-9_-]|:[A-Za-z0-9_:-])", "gi"),
      (matched, offset: number) => {
        const label = unique.get(matched.toLowerCase())!;
        const following = shown.slice(offset + matched.length);
        const floor = label.includes(" · ") ? label.split(" · ").at(-1)! : "";
        const namedFloor = floor && new RegExp("^\\s*(?:room\\s*)?(?:,|on(?: the)?|in(?: the)?)\\s*" + floor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(?:[,. ]|$)", "i").test(following);
        return /^\s*·/.test(following) ? matched : namedFloor ? label.slice(0, label.lastIndexOf(" · ")) : label;
      });
  }
  const units = new Set(scope.map((group) => group.unit));
  if (units.size === 1 && units.has("K")) {
    shown = shown.replace(/\bunit \(K\)/g, "display unit (°C)");
    shown = shown.replace(/\btemperature in K\b/gi, "temperature in °C");
  }
  if (scope.some((group) => group.quantity === "temperature") && /temperature/i.test(shown)) {
    shown = shown.replace(/\brecording (both|the temperatures?) in K\b/gi, "recording $1 in °C");
  }
  return shown;
}
