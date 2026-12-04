"""Convert absolute temperatures between Kelvin and degrees Celsius."""

KELVIN_AT_ZERO_CELSIUS = 273.15


def kelvin_to_celsius(value: float) -> float:
    return value - KELVIN_AT_ZERO_CELSIUS


def celsius_to_kelvin(value: float) -> float:
    return value + KELVIN_AT_ZERO_CELSIUS
