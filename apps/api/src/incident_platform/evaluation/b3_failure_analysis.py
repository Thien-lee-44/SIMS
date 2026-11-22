"""Read-only B3 stage inspection and candidate-signal evidence scaffolding.

The returned dataclasses are analysis views, not persisted experiment artifacts or
runtime authority.  They preserve the original run/journal identities and never
classify a failure or validate a routing signal automatically.
"""

from dataclasses import dataclass
from typing import Literal, get_args

from incident_platform.agents.roles import ROLE_SET, RoleId
from incident_platform.experiments.benchmark_artifacts import BenchmarkAttempt
from incident_platform.experiments.benchmark_usage import benchmark_usage
from incident_platform.experiments.owned_common_calls import PendingCallCapture
from incident_platform.inference.model import Measurement
from incident_platform.persistence.five_role_records import CommonAcceptanceStarted
from incident_platform.persistence.role_episode_records import EpisodeAdmitted, ResponseConsumed
from incident_platform.persistence.role_execution_records import AcceptanceObserved
from incident_platform.persistence.role_tool_history import replay_neutral_roles
from incident_platform.persistence.role_tool_records import SourceToolCommitted, SourceToolObserved
from incident_platform.state.binding import StateBinding

StageStatus = Literal["not_started", "pending", "failed", "completed"]
FailureCategory = Literal[
    "evidence_interpretation",
    "reference_grounding",
    "conflict_or_missing_information",
    "sop",
    "digital_twin",
    "planning",
    "verification",
    "termination_or_handoff",
    "provider_or_infrastructure",
]
CandidateSignal = Literal[
    "uncertainty",
    "missing_information",
    "evidence_conflict",
    "risk",
    "verification_need",
]
TransitionKind = Literal["episode_counter", "source_command", "response"]

_FAILURE_CATEGORIES = frozenset(get_args(FailureCategory))
_CANDIDATE_SIGNALS = frozenset(get_args(CandidateSignal))
_CONFIGURATIONS = frozenset(("B1", "B2", "B3"))
_ROLE_IDS = frozenset(role.role_id for role in ROLE_SET)


@dataclass(frozen=True)
class ProjectionIdentity:
    """Existing identities for one delivered role projection; no new hash contract."""

    call_id: str
    state: StateBinding
    prompt_id: str
    prompt_version: str
    allowed_tools: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class StateTransitionObservation:
    kind: TransitionKind
    before: StateBinding
    after: StateBinding
    receipt_ids: tuple[str, ...]


@dataclass(frozen=True)
class B3StageInspection:
    run_id: str
    trace_id: str
    incident_id: str
    ordinal: int
    role_id: RoleId
    status: StageStatus
    projections: tuple[ProjectionIdentity, ...]
    agent_calls: Measurement
    llm_calls: Measurement
    tool_calls: Measurement
    retrieval_calls: Measurement
    input_tokens: Measurement
    output_tokens: Measurement
    provider_latency_ms: Measurement
    wall_duration_ms: Measurement
    transitions: tuple[StateTransitionObservation, ...]
    failure_codes: tuple[str, ...]


@dataclass(frozen=True)
class B3AttemptInspection:
    run_id: str
    trace_id: str
    incident_id: str
    stages: tuple[B3StageInspection, ...]
    execution_status: str
    failure_class: str | None
    terminal_outcome: str | None


@dataclass(frozen=True)
class FailureEvidence:
    """Analyst-assigned DEV taxonomy evidence; the code does not infer its category."""

    category: FailureCategory
    configuration: Literal["B1", "B2", "B3"]
    run_id: str
    trace_id: str
    incident_id: str
    code: str
    role_id: RoleId | None = None
    dataset_split: Literal["DEV"] = "DEV"

    def __post_init__(self) -> None:
        if self.category not in _FAILURE_CATEGORIES:
            raise ValueError("failure evidence requires a known taxonomy category")
        if self.configuration not in _CONFIGURATIONS:
            raise ValueError("failure evidence requires a benchmark configuration")
        if self.role_id is not None and self.role_id not in _ROLE_IDS:
            raise ValueError("failure evidence requires a known B3 role")
        if self.dataset_split != "DEV":
            raise ValueError("routing-signal evidence is restricted to DEV")
        identities = self.run_id, self.trace_id, self.incident_id, self.code
        if not all(isinstance(value, str) and value.strip() for value in identities):
            raise ValueError("failure evidence requires traceable nonblank identities and code")


@dataclass(frozen=True)
class CandidateSignalProposal:
    signal: CandidateSignal
    status: Literal["candidate"]
    evidence_status: Literal["observed_dev_failures", "insufficient_evidence"]
    evidence: tuple[FailureEvidence, ...]

    def __post_init__(self) -> None:
        if self.signal not in _CANDIDATE_SIGNALS:
            raise ValueError("proposal requires a known candidate signal")
        if self.status != "candidate":
            raise ValueError("DEV proposal cannot promote a candidate signal")
        expected = "observed_dev_failures" if self.evidence else "insufficient_evidence"
        if self.evidence_status != expected:
            raise ValueError("proposal evidence status differs from its evidence")
        if not isinstance(self.evidence, tuple) or any(
            not isinstance(item, FailureEvidence) for item in self.evidence
        ):
            raise TypeError("proposal requires typed failure evidence")


def propose_candidate_signal(
    signal: CandidateSignal, evidence: tuple[FailureEvidence, ...]
) -> CandidateSignalProposal:
    """Keep every proposal candidate-only, including proposals with observed DEV evidence."""

    if signal not in _CANDIDATE_SIGNALS:
        raise ValueError("proposal requires a known candidate signal")
    if not isinstance(evidence, tuple) or any(
        not isinstance(item, FailureEvidence) for item in evidence
    ):
        raise TypeError("proposal requires typed failure evidence")

    return CandidateSignalProposal(
        signal=signal,
        status="candidate",
        evidence_status="observed_dev_failures" if evidence else "insufficient_evidence",
        evidence=evidence,
    )


def _measurement(
    captures: tuple[PendingCallCapture, ...],
    field: Literal["input_tokens", "output_tokens", "provider_latency_ms"],
) -> Measurement:
    results = [capture.result for capture in captures]
    if any(result is None for result in results):
        return Measurement.unavailable("one-or-more-call-results-unavailable")
    values = []
    for result in results:
        if result is None:
            continue
        if field == "input_tokens":
            values.append(result.usage.input_tokens)
        elif field == "output_tokens":
            values.append(result.usage.output_tokens)
        else:
            values.append(result.usage.provider_latency_ms)
    if any(value.value is None for value in values):
        return Measurement.unavailable("one-or-more-call-measurements-unavailable")
    return Measurement.reported(sum(value.value for value in values if value.value is not None))


def _wall_duration(captures: tuple[PendingCallCapture, ...]) -> Measurement:
    results = [capture.result for capture in captures]
    if any(result is None for result in results):
        return Measurement.unavailable("one-or-more-call-results-unavailable")
    return Measurement.reported(
        sum(result.timing.duration_ms for result in results if result is not None)
    )


def _status(
    admitted: bool,
    captures: tuple[PendingCallCapture, ...],
    consumed: bool,
    accepted: bool,
    role_id: RoleId,
) -> StageStatus:
    if not admitted:
        return "not_started"
    results = [capture.result for capture in captures]
    if any(result is None for result in results):
        return "pending"
    if any(result.status != "completed" for result in results if result is not None):
        return "failed"
    if role_id == "verification":
        return "completed" if accepted else "failed"
    return "completed" if consumed else "pending"


def _projection(capture: PendingCallCapture) -> ProjectionIdentity:
    basis = capture.scope.basis
    if basis.kind != "incident_state":
        raise ValueError("B3 role projection requires an IncidentState basis")
    request = capture.request
    return ProjectionIdentity(
        call_id=request.call_id,
        state=basis.state,
        prompt_id=request.prompt.prompt_id,
        prompt_version=request.prompt.prompt_version,
        allowed_tools=tuple((tool.name, tool.version) for tool in request.allowed_tools),
    )


def _reconcile(name: str, total: Measurement, parts: tuple[Measurement, ...]) -> None:
    if total.value is None:
        if all(part.value is not None for part in parts):
            raise ValueError(f"unavailable run {name} has a fabricated complete stage total")
    elif any(part.value is None for part in parts) or sum(
        part.value for part in parts if part.value is not None
    ) != total.value:
        raise ValueError(f"per-stage {name} does not reconcile with the run")


def _assert_partition(attempt: BenchmarkAttempt, stages: tuple[B3StageInspection, ...]) -> None:
    expected = benchmark_usage(attempt.execution)
    if attempt.record.usage != expected:
        raise ValueError("run usage differs from its original common execution")
    _reconcile("agent_calls", expected.agent_calls, tuple(s.agent_calls for s in stages))
    _reconcile("llm_calls", expected.llm_calls, tuple(s.llm_calls for s in stages))
    _reconcile("tool_calls", expected.tool_calls, tuple(s.tool_calls for s in stages))
    _reconcile(
        "retrieval_calls",
        expected.retrieval_calls,
        tuple(s.retrieval_calls for s in stages),
    )
    _reconcile("input_tokens", expected.input_tokens, tuple(s.input_tokens for s in stages))
    _reconcile("output_tokens", expected.output_tokens, tuple(s.output_tokens for s in stages))
    _reconcile(
        "provider_latency_ms",
        expected.provider_latency_ms,
        tuple(s.provider_latency_ms for s in stages),
    )


def inspect_b3_attempt(attempt: BenchmarkAttempt) -> B3AttemptInspection:
    """Build a deterministic five-stage view from an already retained B3 attempt."""

    run, execution = attempt.record, attempt.execution
    if run.configuration != "B3" or execution.adapter_id != "owned-neutral-fixed-roles":
        raise ValueError("B3 fixed-role attempt required")
    if (execution.run_id, execution.trace_id, execution.incident_id) != (
        run.run_id,
        run.trace_id,
        run.incident_id,
    ) or attempt.action_trace.trace_id != run.trace_id:
        raise ValueError("attempt, execution and action trace identities differ")
    role_execution = execution.role_execution
    if role_execution is None:
        if execution.call_prefix or execution.role_events:
            raise ValueError("role observations require their original journal")
        roles = tuple(role.role_id for role in ROLE_SET)
    else:
        replay_neutral_roles(role_execution, execution.role_events)
        roles = tuple(role.role_id for role in role_execution.profile.roles)
        if roles != tuple(role.role_id for role in ROLE_SET):
            raise ValueError("B3 inspection requires the exact fixed five-role order")

    captures_by_role = {
        role_id: tuple(
            capture for capture in execution.call_prefix if capture.request.context.role == role_id
        )
        for role_id in roles
    }
    transitions: dict[str, list[StateTransitionObservation]] = {role_id: [] for role_id in roles}
    tools: dict[str, list[SourceToolObserved]] = {role_id: [] for role_id in roles}
    consumed: set[str] = set()
    admitted: set[str] = set()
    current_role: str | None = None
    for event in execution.role_events:
        observation = event.observation
        if isinstance(observation, EpisodeAdmitted):
            current_role = roles[observation.ordinal]
            admitted.add(current_role)
            if observation.counter_receipt_id is not None:
                transitions[current_role].append(StateTransitionObservation(
                    "episode_counter", observation.before, observation.after,
                    (observation.counter_receipt_id,),
                ))
        elif current_role is None:
            raise ValueError("role event appears before its episode admission")
        elif isinstance(observation, SourceToolObserved):
            tools[current_role].append(observation)
        elif isinstance(observation, SourceToolCommitted):
            transitions[current_role].append(StateTransitionObservation(
                "source_command", observation.before, observation.after,
                (() if observation.state_receipt_id is None else (observation.state_receipt_id,)),
            ))
        elif isinstance(observation, ResponseConsumed):
            transitions[current_role].append(StateTransitionObservation(
                "response", observation.before, observation.after,
                observation.proposal_receipt_ids,
            ))
            consumed.add(current_role)
        elif isinstance(observation, (CommonAcceptanceStarted, AcceptanceObserved)):
            continue

    accepted = execution.acceptance is not None
    stages = []
    for ordinal, role_id in enumerate(roles):
        captures = captures_by_role[role_id]
        projections = tuple(_projection(capture) for capture in captures)
        stage_tools = tools[role_id]
        results = [capture.result for capture in captures]
        failure_codes = tuple(
            result.error.code
            for result in results
            if result is not None and result.error is not None
        )
        stages.append(B3StageInspection(
            run_id=run.run_id,
            trace_id=run.trace_id,
            incident_id=run.incident_id,
            ordinal=ordinal,
            role_id=role_id,
            status=_status(
                role_id in admitted,
                captures,
                role_id in consumed,
                accepted,
                role_id,
            ),
            projections=projections,
            agent_calls=Measurement.reported(len(captures)),
            llm_calls=(
                Measurement.unavailable("one-or-more-call-results-unavailable")
                if any(result is None for result in results)
                else Measurement.reported(sum(
                    result.adapter_invoked for result in results if result is not None
                ))
            ),
            tool_calls=Measurement.reported(len(stage_tools)),
            retrieval_calls=Measurement.reported(sum(tool.handler_invoked for tool in stage_tools)),
            input_tokens=_measurement(captures, "input_tokens"),
            output_tokens=_measurement(captures, "output_tokens"),
            provider_latency_ms=_measurement(captures, "provider_latency_ms"),
            wall_duration_ms=_wall_duration(captures),
            transitions=tuple(transitions[role_id]),
            failure_codes=failure_codes,
        ))
    inspected = tuple(stages)
    _assert_partition(attempt, inspected)
    return B3AttemptInspection(
        run_id=run.run_id,
        trace_id=run.trace_id,
        incident_id=run.incident_id,
        stages=inspected,
        execution_status=run.execution_status,
        failure_class=run.failure_class,
        terminal_outcome=run.terminal_outcome,
    )
