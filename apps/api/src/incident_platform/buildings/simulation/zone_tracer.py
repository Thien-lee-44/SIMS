"""Educational well-mixed tracer balance, separate from BOPTEST and the drawing.

This model has no combustion, exposure, ignition or smoke-opacity calculation.
The scenario exchange is a declared assumption, never recirculated supply flow.
"""
from dataclasses import dataclass
from math import exp, isfinite
from typing import Annotated, Literal

from pydantic import Field

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp

GAS_CONSTANT_J_MOL_K = 8.31446261815324
PPM_PER_FRACTION = 1_000_000.0
CO_MOLAR_MASS_KG_MOL = 0.02801


class TracerSample(DesignRecord):
    point_id: StableId
    room_id: StableId
    observed_at: UtcTimestamp
    value: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    unit: Literal["ppm"] = "ppm"
    quantity: Literal["carbon_monoxide"] = "carbon_monoxide"
    basis: Literal["simulated_zone_mass_balance"] = "simulated_zone_mass_balance"


@dataclass(frozen=True)
class TracerConditions:
    volume_m3: float
    exchange_m3_s: float
    temperature_k: float = 298.15
    pressure_pa: float = 101325.0
    background_ppm: float = 0.4
    initial_ppm: float = 0.4

    def __post_init__(self) -> None:
        values = (self.volume_m3, self.exchange_m3_s, self.temperature_k,
                  self.pressure_pa, self.background_ppm, self.initial_ppm)
        if not all(isfinite(value) for value in values) or min(values) < 0:
            raise ValueError("Tracer conditions must be finite and nonnegative.")
        if min(self.volume_m3, self.temperature_k, self.pressure_pa) <= 0:
            raise ValueError("Volume, temperature and pressure must be positive.")

    @property
    def air_moles(self) -> float:
        return self.pressure_pa * self.volume_m3 / (GAS_CONSTANT_J_MOL_K * self.temperature_k)


@dataclass
class ZoneTracer:
    conditions: TracerConditions
    ppm: float | None = None
    added_moles: float = 0.0
    net_removed_moles: float = 0.0

    def __post_init__(self) -> None:
        if self.ppm is None:
            self.ppm = self.conditions.initial_ppm
        if not isfinite(self.ppm) or self.ppm < 0:
            raise ValueError("The initial concentration must be finite and nonnegative.")

    def advance(self, seconds: float, source_mol_s: float) -> float:
        if not all(isfinite(value) and value >= 0 for value in (seconds, source_mol_s)):
            raise ValueError("Elapsed duration and tracer source must be finite and nonnegative.")
        assert self.ppm is not None
        before = self.ppm
        c = self.conditions
        rate = c.exchange_m3_s / c.volume_m3
        added = source_mol_s * seconds
        source_ppm_s = source_mol_s / c.air_moles * PPM_PER_FRACTION
        if rate == 0:
            after = before + source_ppm_s * seconds
        else:
            decay = exp(-rate * seconds)
            after = c.background_ppm + (before - c.background_ppm) * decay + source_ppm_s / rate * (1 - decay)
        self.ppm = after
        self.added_moles += added
        self.net_removed_moles += added - (after - before) / PPM_PER_FRACTION * c.air_moles
        return after

    @property
    def mass_kg(self) -> float:
        assert self.ppm is not None
        return self.ppm / PPM_PER_FRACTION * self.conditions.air_moles * CO_MOLAR_MASS_KG_MOL
