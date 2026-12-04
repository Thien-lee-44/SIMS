"""Run a scenario with an incident state session."""

from dataclasses import dataclass

from incident_platform.scenario.runner import (
    CatalogSource,
    Clock,
    Monotonic,
    RunRequest,
    ScenarioRunRecord,
    run_scenario,
)
from incident_platform.scenario.scheduler import REPLAY_COMPLETED, SUBMISSION_REJECTED, ReplayConfig
from incident_platform.state.evidence_session import EvidenceStateHistory, EvidenceStateSession


@dataclass(frozen=True)
class ScenarioStateRun:
    scenario_run: ScenarioRunRecord
    history: EvidenceStateHistory

    @property
    def succeeded(self) -> bool:
        return self.scenario_run.execution_status == REPLAY_COMPLETED and all(
            outcome.result.status != SUBMISSION_REJECTED for outcome in self.scenario_run.outcomes
        )


async def run_state_scenario(
    catalog: CatalogSource,
    request: RunRequest,
    session: EvidenceStateSession,
    replay_config: ReplayConfig,
    *,
    clock: Clock,
    monotonic: Monotonic,
) -> ScenarioStateRun:
    """Run the existing scenario executor and keep failures alongside replayable State."""
    session.begin_scenario()
    record = await run_scenario(
        catalog,
        request,
        session,
        replay_config,
        clock=clock,
        monotonic=monotonic,
        new_run_id=lambda: session.current_state.run_id,
    )
    return ScenarioStateRun(record, session.history)
