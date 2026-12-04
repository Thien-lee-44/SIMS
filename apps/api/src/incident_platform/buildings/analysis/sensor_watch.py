"""Keep sensor-only suspicion separate from corroborated physical incidents."""
from dataclasses import dataclass, field


@dataclass
class SensorWatch:
    review_seconds: int
    max_gap_seconds: int
    first: int | None = None
    last: int | None = None
    episode_start: int | None = None
    episodes: int = 0
    recovered: bool = False
    confirmed: bool = False
    evidence_seconds: list[int] = field(default_factory=list)

    def observe(self, second: int, state: str | None) -> None:
        if state is None:
            return
        if state == "agreement":
            if self.episode_start is not None:
                self.evidence_seconds.append(second)
                self.recovered = True
                self.episode_start = None
            return
        if state != "disagreement":
            raise ValueError("Use a checked pair decision, not a scenario label.")
        if self.first is None:
            self.first = second
        if self.episode_start is None:
            self.evidence_seconds.append(second)
            self.episodes += 1
            self.episode_start = second
        elif self.last is not None and second - self.last > self.max_gap_seconds:
            # Unobserved gaps are neither persistence nor a confirmed recovery.
            self.episode_start = second
        self.last = second
        self.confirmed = (self.recovered and self.episodes >= 2
                          or second - self.episode_start >= self.review_seconds)

    @property
    def reason(self) -> str:
        if self.confirmed:
            return "Sensor disagreement recurred after an observed recovery or persisted across the review period; room heating is not established."
        if self.recovered and self.episode_start is None:
            return "The sensor disagreement recovered at a later paired observation; keep watching for recurrence. Room heating is not established."
        return "An isolated sensor disagreement needs another paired observation; it does not establish room heating."
