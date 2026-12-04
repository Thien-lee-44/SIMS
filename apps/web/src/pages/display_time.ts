export const OPERATOR_TIME_ZONE = "Asia/Ho_Chi_Minh";
const localTime = new Intl.DateTimeFormat("en-GB", {
  timeZone: OPERATOR_TIME_ZONE, year: "numeric", month: "short", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});
export function vietnamTime(value?: string | null): string {
  if (!value || !/(Z|[+-]\d{2}:\d{2})$/.test(value)) return "Time unavailable";
  const time = new Date(value);
  return Number.isFinite(time.getTime()) ? localTime.format(time) + " Hanoi time" : "Time unavailable";
}
