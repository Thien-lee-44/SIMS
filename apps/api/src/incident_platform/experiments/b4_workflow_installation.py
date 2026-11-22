"""Compose the existing B4 scenario owner from explicit shared benchmark resources.

This installs no routing policy, provider or new verifier transport. The original
ADR0044/0047 owners remain responsible for admission, State and terminal outcomes.
"""

from incident_platform.agents.router import RoutingDeriver
from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowBridge
from incident_platform.experiments.b4_native_records import B4NativeConfigV7
from incident_platform.experiments.b4_native_scenario import B4BridgeFactory
from incident_platform.experiments.benchmark_config import FixedRoleConfigurationV6
from incident_platform.experiments.benchmark_runner import BenchmarkEnvironment
from incident_platform.experiments.runner import _utc_text
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.model import RunContext
from incident_platform.persistence.adaptive_child import OwnedSingleRoleProducer
from incident_platform.persistence.adaptive_child_records import SingleRoleProfile
from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore
from incident_platform.persistence.adaptive_workflow import OwnedAdaptiveWorkflow
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.state.binding import bind_incident_state
from incident_platform.tracing.model import TraceRecordV7
from incident_platform.tracing.session import TraceSession


def b4_bridge_factory(
    config: B4NativeConfigV7, installed: BenchmarkEnvironment, *, deriver: RoutingDeriver,
) -> B4BridgeFactory:
    """Bind B4 to the same actual ingestion/source/adapter installation as B3.

    Every policy and resource value comes from the supplied frozen configuration.
    A caller must install a compatible verifier transport; a Modal adapter is not
    the local shared-native transport named by the currently accepted profile.
    """
    config = B4NativeConfigV7.model_validate(config)
    specific = config.reference_b3.configuration_specific
    if not isinstance(specific, FixedRoleConfigurationV6):
        raise TypeError("B4 installation requires original B3 role resources")
    common = installed.common
    if common.store is None or (installed.session_roles is None and installed.roles is None):
        raise ValueError("B4 installation requires durable State and original source owners")

    async def build(
        context: RunContext, session: DurableToolStateSession, parent: TraceSession,
    ) -> B4OwnedWorkflowBridge:
        # Reject unsupported transport before installing sources or creating any
        # workflow. A passing HTTP codec is not authority to relabel profile1.
        adapter = common.adapter_factory()
        if adapter.provider == "modal":
            raise ValueError("Modal requires a reviewed neutral-verifier transport profile")
        current = bind_incident_state(session.current_state)
        if (current.run_id, current.incident_id, current.state_version) != (
            context.run_id, context.incident_id, context.state_version,
        ):
            raise ValueError("B4 installation differs from actual ingested State")
        header = parent.snapshot()
        if not isinstance(header, TraceRecordV7):
            raise TypeError("B4 installation requires original trace7 parent")
        if (
            parent.context_ids != (context.run_id, context.trace_id, context.incident_id)
            or header.config.config_id != config.config_id
            or header.config.config_hash != config.config_hash
        ):
            raise ValueError("B4 installation differs from its original parent trace")
        if installed.session_roles is not None:
            selected = await installed.session_roles(context, session, parent)
        else:
            assert installed.roles is not None
            selected = await installed.roles(context)
        assert common.store is not None
        if selected.sources.engine is not common.store.engine:
            raise ValueError("B4 source owner differs from canonical ingestion storage")
        children: dict[str, OwnedSingleRoleProducer] = {}

        def child(profile: SingleRoleProfile) -> OwnedSingleRoleProducer:
            key = digest(exact_bytes(profile)).value
            if key not in children:
                child_trace = TraceSession(
                    TraceRecordV7.model_validate(header.model_copy(update={
                        "trace_id": identity("adaptive-trace", profile.parent_decision_id, 0),
                        "limits": profile.trace_limits, "capture_status": "open", "events": (),
                    })),
                    new_id=common.new_id, clock=common.clock, monotonic=common.monotonic,
                )
                children[key] = OwnedSingleRoleProducer(
                    selected.sources, owner_id=selected.owner_id, profile=profile,
                    adapter=adapter, new_call_id=common.new_id,
                    clock=lambda: _utc_text(common.clock()),
                    source_factory=selected.source_factory, trace=child_trace,
                )
            return children[key]

        adaptive = AdaptiveAdmissionStore(
            selected.sources, owner_id=selected.owner_id,
            profile=config.workflow_profile.adaptive, deriver=deriver, children=child,
            verifier_adapter=adapter, verifier_trace=parent, clock=lambda: _utc_text(common.clock()),
        )
        bridge = B4OwnedWorkflowBridge(OwnedAdaptiveWorkflow(adaptive, config.workflow_profile), specific.profile)
        bridge.require_state_store(common.store)
        bridge.require_parent_trace(parent)
        return bridge

    return build
