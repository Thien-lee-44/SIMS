/** Display conversion only; persisted telemetry and citation values stay unchanged. */
export const KELVIN_AT_ZERO_CELSIUS = 273.15;
const numbers = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });
const signed = new Intl.NumberFormat("en", { maximumFractionDigits: 3, signDisplay: "exceptZero" });
export function displayReading(value: number, unit: string, difference = false): string {
  const kelvin = ["K", "kelvin", "Kelvin", "degK", "°K"].includes(unit);
  const celsius = ["°C", "degC", "Celsius", "celsius"].includes(unit);
  const shown = kelvin && !difference ? value - KELVIN_AT_ZERO_CELSIUS : value;
  const label = kelvin || celsius ? "°C" : unit === "1" ? "" : unit;
  const formatter = Math.abs(shown) > 0 && Math.abs(shown) < 0.001
    ? new Intl.NumberFormat("en", { maximumSignificantDigits: 3, ...(difference ? { signDisplay: "exceptZero" as const } : {}) })
    : difference ? signed : numbers;
  return formatter.format(shown) + (label ? " " + label : "");
}
