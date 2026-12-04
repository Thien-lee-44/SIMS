"""The two Digital Twin conditions used in comparisons."""

from typing import Final, Literal

DIGITAL_TWIN_ON: Final = "on"
DIGITAL_TWIN_OFF: Final = "off"

DigitalTwinCondition = Literal["on", "off"]
DIGITAL_TWIN_CONDITIONS: tuple[DigitalTwinCondition, ...] = (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF)
