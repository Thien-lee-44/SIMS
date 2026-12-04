"""Connect the real adaptive workflow and stores for recovery tests."""

from incident_platform.experiments.runs.adaptive_workflow import AdaptiveRunService
from incident_platform.persistence.adaptive.adaptive_run_finish import AdaptiveFinishStore
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.adaptive.adaptive_workflow_records import AdaptiveRunSettings
from incident_platform.persistence.adaptive.adaptive_workflow_store import AdaptiveWorkflowStore
from incident_platform.persistence.decisions.policy_handoff_access import PolicyStopCheck
from incident_platform.persistence.decisions.policy_handoff_commands import PolicyHandoffStore


def build_adaptive_workflow(
    adaptive: AdaptiveAdmissionStore, profile: AdaptiveRunSettings
) -> AdaptiveRunService:
    assessed = AdaptiveFinishStore(adaptive, clock=adaptive.clock)
    policy_check = PolicyStopCheck(adaptive, profile.policy_handoff)
    policy = PolicyHandoffStore(policy_check, clock=adaptive.clock)

    def check_completion() -> None:
        assessed.check_installation()
        policy.check_installation()

    runs = AdaptiveWorkflowStore(adaptive, profile, check_completion=check_completion)
    return AdaptiveRunService(runs=runs, roles=adaptive, assessed=assessed, policy=policy)
