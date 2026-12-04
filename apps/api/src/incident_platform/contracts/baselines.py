"""Published names for the four incident workflows."""

from typing import Final, Literal

B1: Final = "B1"
B2: Final = "B2"
B3: Final = "B3"
B4: Final = "B4"

Baseline = Literal["B1", "B2", "B3", "B4"]
BASELINES: tuple[Baseline, ...] = (B1, B2, B3, B4)
