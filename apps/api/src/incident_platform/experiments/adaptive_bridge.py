"""Opt-in B4 owner bridge for #128; the existing owned workflow is the runner.

This interface does not create a config6/B4 attempt, scorer, trace schema or
new dispatch authority. The common benchmark adapter remains a separate gate.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from incident_platform.experiments.adaptive_parity import (
    B3B4RoleParity,
    check_b3_b4_role_parity,
)
from incident_platform.experiments.b4_action_inventory import (
    B4OriginalActionInventory,
    inspect_b4_original_actions,
)
from incident_platform.experiments.b4_terminal_lineage import (
    B4TerminalLineage,
    inspect_b4_terminal_lineage,
)
from incident_platform.persistence.adaptive_child import child_profile
from incident_platform.persistence.adaptive_measurement import (
    AdaptiveChildUsageTotals,
    AdaptiveObservedUsageTotals,
    AdaptiveWorkflowAudit,
    inspect_adaptive_child_usage,
    inspect_adaptive_observed_usage,
    inspect_adaptive_workflow_result,
)
from incident_platform.persistence.adaptive_records import RouteAdmitted, replay_adaptive
from incident_platform.persistence.adaptive_workflow import (
    OwnedAdaptiveWorkflow,
    OwnedAdaptiveWorkflowProfile,
    OwnedAdaptiveWorkflowResult,
    OwnedAdaptiveWorkflowSnapshot,
)
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.store import PostgresStore
from incident_platform.tracing.model import TraceRecordV7
from incident_platform.tracing.session import TraceSession

if TYPE_CHECKING:
    from incident_platform.experiments.b4_stage_usage import B4StageUsageInventory


@dataclass(frozen=True)
class B4OwnedWorkflowObservation:
    """Exact owner result plus read-only audit; not a config6/run6 benchmark attempt."""

    parity: B3B4RoleParity
    result: OwnedAdaptiveWorkflowResult
    audit: AdaptiveWorkflowAudit
    action_inventory: B4OriginalActionInventory
    child_histories: tuple[ToolEpisodeHistory, ...]

    @property
    def child_usage(self) -> AdaptiveChildUsageTotals:
        return inspect_adaptive_child_usage(self.audit.routing)

    @property
    def observed_usage(self) -> AdaptiveObservedUsageTotals:
        return inspect_adaptive_observed_usage(
            self.result.snapshot.history, self.child_usage
        )

    @property
    def stage_usage(self) -> "B4StageUsageInventory":
        # Local import avoids circular module initialization with this bridge.
        from incident_platform.experiments.b4_stage_usage import inspect_b4_stage_usage

        return inspect_b4_stage_usage(self)

    @property
    def terminal_lineage(self) -> B4TerminalLineage | None:
        return inspect_b4_terminal_lineage(self.result.snapshot.history, self.audit)


class B4OwnedWorkflowBridge:
    """Dispatch only through ADR0047's original owned workflow and terminal CAS."""

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_workflow", "_b3_roles", "_b3_identity"} and hasattr(self, name):
            raise ValueError("installed B4 bridge dependencies are immutable")
        super().__setattr__(name, value)

    def __init__(self, workflow: OwnedAdaptiveWorkflow, b3_roles: NeutralRoleProfile) -> None:
        self._workflow = workflow
        self._b3_roles = b3_roles
        self._b3_identity = exact_bytes(b3_roles)

    @property
    def b3_profile(self) -> NeutralRoleProfile:
        self._require_parity()
        return self._b3_roles

    @property
    def effective_profile(self) -> OwnedAdaptiveWorkflowProfile:
        self._workflow.check()
        return self._workflow.profile

    def require_parent_trace(self, trace: TraceSession) -> None:
        self._require_parity()
        if self._workflow.adaptive.verifier_trace is not trace:
            raise ValueError("B4 neutral verifier must use the exact parent trace owner")

    def require_state_store(self, store: PostgresStore) -> None:
        self._require_parity()
        if self._workflow.adaptive.sources.engine is not store.engine:
            raise ValueError("B4 workflow and scenario ingestion require the same State store")

    def preflight(self) -> B3B4RoleParity:
        """Check actual installed resources, never assert campaign comparability."""
        self._workflow.check()
        if exact_bytes(self._b3_roles) != self._b3_identity:
            raise ValueError("B3 role resources changed after bridge installation")
        return check_b3_b4_role_parity(
            self._b3_roles, self._workflow.profile.adaptive
        )

    def _require_parity(self) -> None:
        result = self.preflight()
        if result.status != "shared_resources_equal":
            raise ValueError(
                "B3/B4 shared role resources are not comparable: "
                + ", ".join(result.mismatched_fields)
            )

    async def create(
        self,
        workflow_id: str,
        run_id: str,
        incident_id: str,
        trace_id: str,
        source_receipt_ids: tuple[str, ...] = (),
    ) -> OwnedAdaptiveWorkflowSnapshot:
        """Bind the existing owner once; no second execution or State engine."""
        self._require_parity()
        snapshot = await self._workflow.create(
            workflow_id, run_id, incident_id, trace_id, source_receipt_ids
        )
        self._require_parity()
        return snapshot

    async def inspect(self, workflow_id: str) -> OwnedAdaptiveWorkflowSnapshot:
        self._require_parity()
        snapshot = await self._workflow.inspect(workflow_id)
        self._require_parity()
        return snapshot

    async def run(self, workflow_id: str) -> OwnedAdaptiveWorkflowResult:
        """Preserve the owner's original pending/failed/cancelled/terminal outcomes."""
        self._require_parity()
        outcome = await self._workflow.run(workflow_id)
        self._require_parity()
        return outcome

    async def recover(self, workflow_id: str) -> OwnedAdaptiveWorkflowResult:
        """Only owner-backed historical recovery; never re-drive a model attempt."""
        self._require_parity()
        outcome = await self._workflow.recover(workflow_id)
        self._require_parity()
        return outcome

    async def _original_children(
        self, result: OwnedAdaptiveWorkflowResult
    ) -> tuple[ToolEpisodeHistory, ...]:
        """Read each originally admitted child through its installed owner."""
        history = result.snapshot.history
        children: list[ToolEpisodeHistory] = []
        for index, event in enumerate(history.events):
            route = event.observation
            if not isinstance(route, RouteAdmitted) or route.child_execution_id is None:
                continue
            prefix = replay_adaptive(history.execution, history.events[:index])
            profile = child_profile(prefix, route, route.source_receipt_ids)
            owner = self._workflow.adaptive._child(profile)
            children.append(await owner.inspect(route.child_execution_id))
        return tuple(children)

    async def _observe(
        self, result: OwnedAdaptiveWorkflowResult
    ) -> B4OwnedWorkflowObservation:
        parity = self.preflight()
        if parity.status != "shared_resources_equal":
            raise ValueError("B3/B4 resources changed before observation")
        children = await self._original_children(result)
        audit = inspect_adaptive_workflow_result(result, children)
        original_parent = self._workflow.adaptive.verifier_trace.snapshot()
        action_inventory = inspect_b4_original_actions(
            result.snapshot.history, children, audit,
            parent_trace=(
                original_parent if isinstance(original_parent, TraceRecordV7) else None
            ),
        )
        self._require_parity()
        return B4OwnedWorkflowObservation(
            parity=parity, result=result, audit=audit, action_inventory=action_inventory,
            child_histories=children,
        )

    async def run_observed(self, workflow_id: str) -> B4OwnedWorkflowObservation:
        """Run only the installed owner, then reconcile its exact #98 audit."""
        return await self._observe(await self.run(workflow_id))

    async def recover_observed(self, workflow_id: str) -> B4OwnedWorkflowObservation:
        """Audit retained owner history without redispatching model or State work."""
        return await self._observe(await self.recover(workflow_id))
