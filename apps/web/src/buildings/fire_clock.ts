const MILLISECONDS_PER_SECOND = 1000;

/** Pace illustration time against elapsed active time, independent of request latency. */
export class FireClock {
  private now: () => number;
  private startTime: number | null = null;
  private startSecond = 0;

  constructor(now: () => number = () => performance.now()) { this.now = now; }

  play(second: number): void { this.startSecond = second; this.startTime = this.now(); }
  pause(): void { this.startTime = null; }

  target(current: number, maximum: number, stepLimit: number): number {
    if (this.startTime === null) return current;
    const elapsed = Math.max(0, this.now() - this.startTime);
    const due = this.startSecond + Math.floor(elapsed / MILLISECONDS_PER_SECOND);
    return Math.max(current, Math.min(maximum, current + stepLimit, due));
  }

  delay(current: number): number {
    if (this.startTime === null) return MILLISECONDS_PER_SECOND;
    const next = this.startTime + (current - this.startSecond + 1) * MILLISECONDS_PER_SECOND;
    return Math.max(1, Math.ceil(next - this.now()));
  }
}
