"""Generate Modelica and the matching BOPTEST files from the building design."""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Final

from shapely.geometry import Polygon

from incident_platform.buildings.design.components import (
    INVALID_PHYSICAL_TOPOLOGY,
    AirflowSensor,
    AirHandler,
    AirOutlet,
    TemperatureSensor,
    ThermalRoom,
)
from incident_platform.buildings.design.spec import BuildingSpec, building_spec_hash
from incident_platform.buildings.simulation.signal_map import (
    AIRFLOW,
    AIRFLOW_UNIT,
    COOLING_HEALTH,
    FAN_HEALTH,
    FRACTION_UNIT,
    OUTDOOR_TEMPERATURE,
    OUTLET_OPENING,
    POWER_UNIT,
    ROOM_HEAT,
    SIGNAL_MAP_FILE,
    TEMPERATURE,
    TEMPERATURE_BIAS,
    TEMPERATURE_UNIT,
    InputPoint,
    MeasurementPoint,
    SignalMap,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.fields import reject_duplicates

MODEL_NAME: Final = "BuildingModel"
DEFAULT_STEP_SECONDS: Final = 300
_AIR_HEAT_CAPACITY_J_PER_KG_K: Final = 1006.0
_MIN_OUTDOOR_TEMPERATURE_K: Final = 233.15
_MAX_OUTDOOR_TEMPERATURE_K: Final = 333.15
_SIGNAL_EXCHANGE: Final = "Buildings.Utilities.IO.SignalExchange"


def _model_name(kind: str, entity_id: str) -> str:
    return f"{kind}_{re.sub(r'[^A-Za-z0-9_]', '_', entity_id)}"


@dataclass(frozen=True, slots=True)
class _Measurement:
    entity_id: str
    unit: str
    quantity: str
    expression: str

    @property
    def name(self) -> str:
        return _model_name(self.quantity, self.entity_id)

    @property
    def point(self) -> str:
        return f"{self.name}_y"

    def declaration(self) -> str:
        return (
            f'  output Real {self.point}(unit="{self.unit}");\n'
            f'  {_SIGNAL_EXCHANGE}.Read read_{self.name}'
            f'(y(unit="{self.unit}"), description="{self.quantity}");'
        )

    def equations(self) -> str:
        return (
            f"  read_{self.name}.u = {self.expression};\n"
            f"  {self.point} = read_{self.name}.y;"
        )

    def binding(self) -> MeasurementPoint:
        return MeasurementPoint(
            entity_id=self.entity_id, quantity=self.quantity, point=self.point, unit=self.unit
        )


@dataclass(frozen=True, slots=True)
class _Control:
    quantity: str
    entity_id: str
    unit: str
    minimum: float
    maximum: float
    normal: float

    @property
    def name(self) -> str:
        return _model_name(self.quantity, self.entity_id)

    @property
    def point(self) -> str:
        return f"{self.name}_u"

    @property
    def switch(self) -> str:
        return f"{self.name}_activate"

    @property
    def applied(self) -> str:
        return f"{self.name}_y"

    @property
    def value(self) -> str:
        return f"change_{self.name}.y"

    def declaration(self) -> str:
        return (
            f'  input Real {self.point}(unit="{self.unit}", min={self.minimum}, '
            f'max={self.maximum}, start={self.normal});\n'
            f'  input Boolean {self.switch}(start=false);\n'
            f'  output Real {self.applied}(unit="{self.unit}");\n'
            f'  {_SIGNAL_EXCHANGE}.Overwrite change_{self.name}'
            f'(uExt(y={self.point}), activate(y={self.switch}), '
            f'u(unit="{self.unit}", min={self.minimum}, max={self.maximum}), '
            f'description="{self.quantity.replace("_", " ")}");'
        )

    def equations(self) -> str:
        return f"  change_{self.name}.u = {self.normal};\n  {self.applied} = {self.value};"

    def binding(self) -> InputPoint:
        return InputPoint(
            entity_id=self.entity_id, quantity=self.quantity, point=self.point, unit=self.unit,
            activation_point=self.switch, applied_point=self.applied,
            min=self.minimum, max=self.maximum, normal=self.normal,
        )


def _heat_equation(
    room_id: str, thermal: ThermalRoom, outside: str, airflow: str, supply: str, room_heat: str,
    neighbors: list[tuple[str, float]],
) -> str:
    temperature = _model_name("room_temperature", room_id)
    terms = [
        f"{thermal.outside_heat_transfer_w_per_k} * ({outside} - {temperature})",
        room_heat,
        f"{_AIR_HEAT_CAPACITY_J_PER_KG_K} * {airflow} * ({supply} - {temperature})",
    ]
    for other, transfer in neighbors:
        other_temperature = _model_name("room_temperature", other)
        terms.append(f"{transfer} * ({other_temperature} - {temperature})")
    return f"  {thermal.heat_capacity_j_per_k} * der({temperature}) =\n    " + "\n    + ".join(terms) + ";"


def generate_model(
    spec: BuildingSpec, *, step_seconds: int = DEFAULT_STEP_SECONDS, use_operating_inputs: bool = False
) -> dict[str, bytes]:
    thermal_rooms = {space.entity_id: space.thermal for space in spec.spaces if space.thermal is not None}
    handlers = {item.entity_id: item for item in spec.equipment if isinstance(item, AirHandler)}
    outlets = {item.entity_id: item for item in spec.equipment if isinstance(item, AirOutlet)}
    room_outlets = {outlet.served_room_id: outlet for outlet in outlets.values()}
    temperatures = tuple(item for item in spec.sensors if isinstance(item, TemperatureSensor))
    airflow = tuple(item for item in spec.sensors if isinstance(item, AirflowSensor))
    if (
        not thermal_rooms or not thermal_rooms.keys() <= {item.room_id for item in temperatures}
        or not outlets.keys() <= {item.outlet_id for item in airflow}
    ):
        raise ValueError(
            f"{INVALID_PHYSICAL_TOPOLOGY}: each simulated room needs a temperature sensor "
            "and each air outlet needs an airflow sensor."
        )
    if step_seconds <= 0:
        raise ValueError("The simulation step must be greater than zero.")
    reject_duplicates((
        *(_model_name("room_temperature", entity_id) for entity_id in thermal_rooms),
        *(_model_name("supply_airflow", entity_id) for entity_id in outlets),
        *(_model_name("supply_temperature", entity_id) for entity_id in handlers),
    ))

    outside = str(spec.outdoor_temperature_k)
    controls: list[_Control] = []
    if use_operating_inputs:
        weather = _Control(
            OUTDOOR_TEMPERATURE, spec.building_id, TEMPERATURE_UNIT,
            _MIN_OUTDOOR_TEMPERATURE_K, _MAX_OUTDOOR_TEMPERATURE_K, spec.outdoor_temperature_k,
        )
        controls.append(weather)
        outside = weather.value
    measurements: list[_Measurement] = []
    declarations: list[str] = []
    equations: list[str] = []
    fan_outputs: dict[str, str] = {}
    for handler in handlers.values():
        fan = _Control(FAN_HEALTH, handler.fan.entity_id, FRACTION_UNIT, handler.fan.lowest_health, 1.0, 1.0)
        cooling = _Control(
            COOLING_HEALTH, handler.cooling_coil.entity_id, FRACTION_UNIT,
            handler.cooling_coil.lowest_health, 1.0, 1.0,
        )
        controls.extend((fan, cooling))
        fan_outputs[handler.entity_id] = fan.value
        supply = _model_name("supply_temperature", handler.entity_id)
        declarations.append(f'  Real {supply}(unit="{TEMPERATURE_UNIT}");')
        equations.append(
            f"  {supply} = {outside} + ({handler.supply_temperature_k} - {outside}) * {cooling.value};"
        )
    for outlet in outlets.values():
        opening = _Control(OUTLET_OPENING, outlet.entity_id, FRACTION_UNIT, 0.0, 1.0, 1.0)
        controls.append(opening)
        flow = _model_name("supply_airflow", outlet.entity_id)
        declarations.append(f'  Real {flow}(unit="{AIRFLOW_UNIT}");')
        equations.append(
            f"  {flow} = {outlet.rated_airflow_kg_s} * {fan_outputs[outlet.air_handler_id]} "
            f"* {opening.value};"
        )
    for sensor in temperatures:
        bias = _Control(TEMPERATURE_BIAS, sensor.entity_id, TEMPERATURE_UNIT, -sensor.bias_limit_k, sensor.bias_limit_k, 0.0)
        controls.append(bias)
        temperature = _model_name("room_temperature", sensor.room_id)
        measurements.append(_Measurement(sensor.entity_id, TEMPERATURE_UNIT, TEMPERATURE, f"{temperature} + {bias.value}"))
    for flow_sensor in airflow:
        flow = _model_name("supply_airflow", flow_sensor.outlet_id)
        measurements.append(_Measurement(flow_sensor.entity_id, AIRFLOW_UNIT, AIRFLOW, flow))

    neighbors: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for link in spec.room_heat_links:
        first, second = link.room_ids
        neighbors[first].append((second, link.heat_transfer_w_per_k))
        neighbors[second].append((first, link.heat_transfer_w_per_k))
    for room_id, thermal in thermal_rooms.items():
        temperature = _model_name("room_temperature", room_id)
        declarations.append(
            f'  Real {temperature}(unit="{TEMPERATURE_UNIT}", start={thermal.initial_temperature_k}, fixed=true);'
        )
        outlet = room_outlets[room_id]
        room_heat = str(thermal.internal_heat_w)
        if use_operating_inputs and thermal.internal_heat_w > 0:
            load = _Control(ROOM_HEAT, room_id, POWER_UNIT, 0.0, thermal.internal_heat_w, thermal.internal_heat_w)
            controls.append(load)
            room_heat = load.value
        equations.append(_heat_equation(
            room_id, thermal, outside,
            _model_name("supply_airflow", outlet.entity_id),
            _model_name("supply_temperature", outlet.air_handler_id),
            room_heat, neighbors[room_id],
        ))

    source = "\n".join((
        f"model {MODEL_NAME}",
        *(port.declaration() for port in measurements),
        *(port.declaration() for port in controls),
        "protected",
        *declarations,
        "equation",
        *(port.equations() for port in controls),
        *equations,
        *(port.equations() for port in measurements),
        f"end {MODEL_NAME};",
        "",
    )).encode()
    building_hash = building_spec_hash(spec)
    signal_map = SignalMap(
        building_id=spec.building_id, design_revision=spec.design_revision,
        building_hash=building_hash,
        measurements=tuple(port.binding() for port in measurements),
        inputs=tuple(port.binding() for port in controls),
    )
    files = {
        f"{MODEL_NAME}.mo": source,
        "resources/config.json": write_stable_json({
            "name": spec.building_id,
            "area": sum(Polygon(room.outline_xz_m).area for room in spec.spaces if room.thermal is not None),
            "start_time": 0, "warmup_period": 0, "step": step_seconds,
        }),
        "resources/kpis.json": write_stable_json({}),
        "resources/days.json": write_stable_json({}),
        SIGNAL_MAP_FILE: write_model_json(signal_map),
    }
    files["build_files.json"] = write_stable_json({
        "building_id": spec.building_id, "design_revision": spec.design_revision,
        "building_hash": building_hash,
        "files": {path: hash_bytes(data) for path, data in files.items()},
    })
    return files
