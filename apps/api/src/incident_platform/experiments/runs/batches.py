"""Read earlier saved campaigns and report errors with safe labels."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import get_args

from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
)
from incident_platform.experiments.runs.run_dependencies import ObservedCampaignInstallation
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.storage.batch_checkpoints import (
    ObservedCheckpoint,
    inspect_private_observed_checkpoint,
)
from incident_platform.output.source_output_checks import (
    AcceptanceFailureKind,
    AcceptanceFailurePhase,
)
from incident_platform.scenario.model import ScenarioDefinition

_DURABLE_PHASES = frozenset({
    "run_attempt", "check_saved_result", "save_attempt",
})
_DURABLE_STAGES = frozenset({
    "reserved", "ingestion", "reasoning", "verification", "finishing", "publication", "unresolved",
})


def durable_rejection_detail(error: BaseException) -> dict[str, str] | None:
    """Return only our finite durable labels, never the original error message."""
    if type(error) is not ValueError:
        return None
    value = getattr(error, "_saved_run_phase", None)
    if not isinstance(value, tuple) or len(value) != 2:
        return None
    phase, stage = value
    if not isinstance(phase, str) or phase not in _DURABLE_PHASES:
        return None
    detail = {"phase": phase}
    if isinstance(stage, str) and stage in _DURABLE_STAGES:
        detail["attempt_stage"] = stage
    return detail


@contextmanager
def _durable_phase(phase: str, stage: str | None = None) -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        if type(error) is ValueError and durable_rejection_detail(error) is None:
            error.__dict__["_saved_run_phase"] = (phase, stage)
        raise


_ACCEPTANCE_PHASES = frozenset(get_args(AcceptanceFailurePhase))
_ACCEPTANCE_REASONS = frozenset(
    reason for literal in get_args(AcceptanceFailureKind) for reason in get_args(literal)
)


def durable_acceptance_detail(
    failure: tuple[AcceptanceFailurePhase, AcceptanceFailureKind] | None,
) -> str | None:
    if failure is None:
        return None
    phase, reason = failure
    if phase not in _ACCEPTANCE_PHASES or reason not in _ACCEPTANCE_REASONS:
        return None
    return f"{phase}/{reason}"



class SavedCampaignReader:
    """Check earlier saved results against the original cases and run records."""

    def __init__(self, installation: ObservedCampaignInstallation, *, authority_directory: Path) -> None:
        self.installation = installation
        self.authority_directory = authority_directory
        self.cases = {
            case.case_id: case
            for case in load_comparison_cases(installation.environment.repository_root)
        }

    def source(self, config: ObservedNativeConfig) -> ScenarioDefinition:
        source = self.cases[config.scenario.scenario_instance_id].scenario
        if config.scenario.event_sequence_identity != hash_event_sequence(source) or any(
            getattr(config.scenario, name) != getattr(source, name)
            for name in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant")
        ):
            raise ValueError("original scenario differs from saved campaign selection")
        return source

    async def inspect(self) -> ObservedCheckpoint | None:
        return await inspect_private_observed_checkpoint(
            self.authority_directory, self.installation.plan, source=self.source,
            check_run_artifacts=self.installation.check_run_artifacts,
        )
