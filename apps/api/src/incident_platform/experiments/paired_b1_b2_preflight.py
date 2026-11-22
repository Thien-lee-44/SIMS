"""Read-only frozen-plan admission for the #106 paired B1/B2 DEV campaign."""

from dataclasses import dataclass
from typing import cast

from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    SingleAgentConfigurationV6,
    exact,
)
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6, SharedHashV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.scenario.model import EvidenceVariant

ScenarioCell = tuple[str, str, str, EvidenceVariant]


@dataclass(frozen=True)
class PairedB1B2Cell:
    scenario: ScenarioCell
    repetition_index: int
    b1_config_id: str
    b2_config_id: str


@dataclass(frozen=True)
class PairedB1B2Preflight:
    suite_id: str
    batch_id: str
    scenario_count: int
    repetition_count: int
    planned_attempts: int
    maximum_llm_calls: int
    maximum_tool_requests: int
    cells: tuple[PairedB1B2Cell, ...]


def preflight_paired_b1_b2(
    plan: FrozenBenchmarkPlan,
    *,
    expected_scenarios: tuple[ScenarioCell, ...],
    expected_repetitions: tuple[int, ...],
) -> PairedB1B2Preflight:
    """Fail closed before provider dispatch; this grants no source or budget authority."""

    checked = FrozenBenchmarkPlan.model_validate(plan)
    if not expected_scenarios or len(set(expected_scenarios)) != len(expected_scenarios):
        raise ValueError("paired preflight requires distinct expected scenario cells")
    if (
        not expected_repetitions
        or any(type(value) is not int or value < 1 for value in expected_repetitions)
        or tuple(sorted(set(expected_repetitions))) != expected_repetitions
    ):
        raise ValueError("paired preflight requires ordered distinct positive repetitions")

    first = checked.configs[0]
    common = exact(first.common_factors)
    matrix: dict[tuple[ScenarioCell, int], dict[str, ExperimentConfigV6]] = {}
    maximum_llm_calls = 0
    maximum_tool_requests = 0
    for config in checked.configs:
        if config.configuration not in {"B1", "B2"}:
            raise ValueError("paired B1/B2 preflight rejects other configurations")
        if not isinstance(config.configuration_specific, SingleAgentConfigurationV6):
            raise TypeError("paired B1/B2 preflight requires single-agent resources")
        if not isinstance(config.config_hash, ConfigHashV6) or not isinstance(
            config.shared_factors_fingerprint, SharedHashV6
        ):
            raise TypeError("paired B1/B2 preflight requires resolved configuration identities")
        if (
            config.config_hash != config_hash_v6(config)
            or config.shared_factors_fingerprint != shared_hash_v6(config)
        ):
            raise ValueError("paired B1/B2 preflight requires exact configuration identities")
        if exact(config.common_factors) != common:
            raise ValueError("paired B1/B2 plan changes common factors across cells")
        scenario = (
            config.scenario.scenario_id,
            config.scenario.scenario_version,
            config.scenario.scenario_instance_id,
            config.scenario.evidence_variant,
        )
        key = scenario, config.repetition_index
        arms = matrix.setdefault(key, {})
        if config.configuration in arms:
            raise ValueError("paired B1/B2 matrix repeats one arm")
        arms[config.configuration] = config
        resources = config.common_factors.resources
        maximum_llm_calls += resources.max_calls
        maximum_tool_requests += resources.max_calls * resources.max_tools_per_call

    expected_keys = {
        (scenario, repetition)
        for scenario in expected_scenarios
        for repetition in expected_repetitions
    }
    if set(matrix) != expected_keys:
        raise ValueError("paired B1/B2 matrix differs from the explicitly reviewed cells")

    cells = []
    for key in sorted(matrix):
        arms = matrix[key]
        if set(arms) != {"B1", "B2"}:
            raise ValueError("every paired cell requires exactly B1 and B2")
        b1 = arms["B1"]
        b2 = arms["B2"]
        b1_specific = cast(SingleAgentConfigurationV6, b1.configuration_specific)
        b2_specific = cast(SingleAgentConfigurationV6, b2.configuration_specific)
        if exact(b1.randomness) != exact(b2.randomness) or exact(
            b1_specific.resources
        ) != exact(b2_specific.resources):
            raise ValueError("paired B1/B2 arms differ beyond input representation")
        cells.append(
            PairedB1B2Cell(
                scenario=key[0],
                repetition_index=key[1],
                b1_config_id=b1.config_id,
                b2_config_id=b2.config_id,
            )
        )

    return PairedB1B2Preflight(
        suite_id=first.suite_id,
        batch_id=first.batch_id,
        scenario_count=len(expected_scenarios),
        repetition_count=len(expected_repetitions),
        planned_attempts=len(checked.configs),
        maximum_llm_calls=maximum_llm_calls,
        maximum_tool_requests=maximum_tool_requests,
        cells=tuple(cells),
    )
