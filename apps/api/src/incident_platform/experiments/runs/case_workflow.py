"""Choose the steps an incident case needs."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from incident_platform.agents.fixed_schedule import drive_fixed_roles
from incident_platform.agents.role_ids import RoleId
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.incident_reply import RunOutcome
from incident_platform.contracts.run_names import is_routing_check
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_RAW_EVIDENCE
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedSingleConfiguration,
)

STEP_FINISH: Final = "finish"
STEP_HAND_OFF: Final = "hand_off"

type RoleStep = RoleId | Literal["finish", "hand_off"]


class SingleAgentSteps(Protocol):
    async def reason(self, role_id: RoleId | None) -> None: ...

    async def verify(self) -> object: ...
    async def finish_decision(self, *, policy_stop: bool = False) -> RunOutcome: ...


class CaseSteps(SingleAgentSteps, Protocol):
    async def run_role(self, role_id: RoleId) -> None: ...

    async def next_role_step(self) -> RoleStep: ...


type RunSteps = Callable[[CaseSteps], Awaitable[RunOutcome]]


@dataclass(frozen=True, slots=True)
class CaseWorkflow:
    uses_state: bool
    routing_check: bool
    run_steps: RunSteps


async def run_single_agent_steps(case: SingleAgentSteps) -> RunOutcome:
    await case.reason(None)
    await case.verify()
    return await case.finish_decision()


async def run_fixed_steps(case: CaseSteps) -> RunOutcome:
    await drive_fixed_roles(case.run_role)
    return await case.finish_decision()


async def run_adaptive_steps(case: CaseSteps) -> RunOutcome:
    while True:
        step = await case.next_role_step()
        if step == STEP_HAND_OFF:
            return await case.finish_decision(policy_stop=True)
        if step == STEP_FINISH:
            return await case.finish_decision()
        await case.run_role(step)


def choose_case_workflow(config: ObservedNativeConfig) -> CaseWorkflow:
    """Choose input and steps from the checked run settings."""
    specific = config.configuration_specific
    routing_check = is_routing_check(config.suite_id)
    if routing_check and config.configuration != B4:
        raise ValueError("A routing check needs a B4 configuration.")
    if isinstance(specific, ObservedSingleConfiguration):
        return CaseWorkflow(specific.reasoning_input != RUN_INPUT_RAW_EVIDENCE, routing_check, run_single_agent_steps)
    steps = run_fixed_steps if isinstance(specific.orchestration, FixedWorkflowPolicy) else run_adaptive_steps
    return CaseWorkflow(True, routing_check, steps)
