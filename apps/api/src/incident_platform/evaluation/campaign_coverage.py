"""Transient native archive coverage for #280, never a new metric or score export.

Each entry point reinspects original artifacts. Gold3's reviewed output1 oracle,
ADR0045's config5 observations and eight-base paired arithmetic are not silently
adapted to config6/config7 or to the selected DEV30 matrix.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.b3_failure_analysis import (
    B3AttemptInspection,
    inspect_b3_attempt,
)
from incident_platform.evaluation.benchmark_accounting import BenchmarkCellAccounting
from incident_platform.experiments.b4_native_archive import (
    B4ArchiveManifestV7,
    verify_b4_native_archive,
)
from incident_platform.experiments.b4_native_records import (
    B4NativeConfigV7,
    B4NativeRunV7,
    parse_b4_native_config_json,
    parse_b4_native_run_json,
)
from incident_platform.experiments.benchmark_archive import SourceLoader, inspect_benchmark
from incident_platform.experiments.benchmark_artifacts import BenchmarkAttempt
from incident_platform.experiments.benchmark_plan import (
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
)
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.records import RunUsage
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.output.common_model import CommonBasis, CommonStructuredOutput
from incident_platform.persistence.adaptive_records import (
    AdaptiveAcceptance,
    AdaptiveEvent,
    VerificationEntry,
)
from incident_platform.scenario.model import ScenarioDefinition


@dataclass(frozen=True)
class UnavailableMetric:
    metric: str
    reason: str
    value: None = None


@dataclass(frozen=True)
class MetricCoverage:
    """Implementation coverage, not a claim that a particular attempt observed a value."""

    dimension: str
    original_observations: tuple[str, ...]
    unavailable: tuple[UnavailableMetric, ...]


def native_metric_coverage() -> tuple[MetricCoverage, ...]:
    """Keep #280's eight reporting dimensions separate under the existing contracts."""
    return (
        MetricCoverage("task_outcome", ("original run status/disposition", "retained acceptance/terminal artifacts"), (
            UnavailableMetric("task_correctness", "reviewed Gold3 output1 has no approved native output3 task adapter"),
            UnavailableMetric("action_validity_and_coverage", "no independently reviewed native action oracle"),
        )),
        MetricCoverage("policy_and_authority", ("original acceptance findings", "original terminal receipts"), (
            UnavailableMetric("sop_conformance", "no complete reviewed mandatory-applicable constraint denominator"),
            UnavailableMetric("handoff_correctness", "policy stops and assessed handoffs are distinct; native correctness oracle unavailable"),
        )),
        MetricCoverage("grounding_and_state", ("retained evidence/source references", "original State history where applicable"), (
            UnavailableMetric("semantic_grounding", "reference resolution and retained verifier judgments are not independent gold scoring"),
            UnavailableMetric("full_traceability", "no approved complete Evidence/SOP/DT semantic-coverage oracle"),
            UnavailableMetric("conflict_and_missing_information_recall", "pilot narrative gold is not a typed native item oracle"),
            UnavailableMetric("unsupported_resolution_rate", "no reviewed resolution-item denominator"),
        )),
        MetricCoverage("tool_use", ("original registered tool requests/results", "action trace identities"), (
            UnavailableMetric("tool_relevance_and_no_call_correctness", "no approved per-step tool-choice/no-call oracle"),
        )),
        MetricCoverage("multi_agent_contribution", ("existing B3 stage inspection", "B4 original child/verifier/router artifact references"), (
            UnavailableMetric("paired_quality_effect", "no native quality scorer and no campaign-level comparability established by one archive"),
            UnavailableMetric("coordination_score", "no approved coordination metric formula"),
        )),
        MetricCoverage("reliability", ("all original failures/retries/reservations", "original outcome distribution inputs"), (
            UnavailableMetric("repeated_run_reliability", "requires independent campaign repetition/group eligibility; not established by archive inspection"),
            UnavailableMetric("pass_k", "no approved versioned formula or denominator"),
        )),
        MetricCoverage("efficiency", ("original RunUsage with availability reasons", "original duration where recorded"), (
            UnavailableMetric("estimated_cost", "only observed billed cost with currency is reportable; no estimate or zero fill"),
            UnavailableMetric("unrecorded_stage_timing", "internal source/permission/commit phases have no separate retained timings"),
        )),
        MetricCoverage("coverage_and_reproducibility", ("independently bound plan/config/source", "original manifest digest and artifact references", "missing planned cells/attempts"), (
            UnavailableMetric("scientific_comparability", "byte consistency is not effective-factor parity or model-quality authority"),
            UnavailableMetric("paired_dev_interval", "existing paired policy requires its complete eight-base six-condition matrix; DEV30 is not that matrix"),
        )),
    )


@dataclass(frozen=True)
class ArtifactReference:
    path: str
    sha256: str


@dataclass(frozen=True)
class NativeAttemptCoverage:
    original: BenchmarkAttempt
    references: tuple[ArtifactReference, ...]
    b3_stages: B3AttemptInspection | None
    stage_unavailable_reason: str | None


@dataclass(frozen=True)
class NativeCellCoverage:
    accounting: BenchmarkCellAccounting
    attempts: tuple[NativeAttemptCoverage, ...]


@dataclass(frozen=True)
class NativeArchiveCoverage:
    manifest_sha256: str
    expected_plan: FrozenBenchmarkPlan
    cells: tuple[NativeCellCoverage, ...]
    pending: PendingBenchmarkAttempt | None
    manifest_total_attempt_usage: RunUsage
    references: tuple[ArtifactReference, ...]
    metric_coverage: tuple[MetricCoverage, ...]
    inspection: Literal["structural-original-observations-only"] = "structural-original-observations-only"


async def inspect_native_campaign_archive(
    directory: Path, *, expected_plan: FrozenBenchmarkPlan, source: SourceLoader,
) -> NativeArchiveCoverage:
    """Original config6 observations only; no fresh assessment or provider dispatch."""
    inspected = await inspect_benchmark(directory, expected_plan=expected_plan, source=source)
    references = tuple(ArtifactReference(path, sha256(raw).hexdigest())
                       for path, raw in sorted(inspected.content.items()))
    grouped: dict[str, list[BenchmarkAttempt]] = defaultdict(list)
    for attempt in inspected.attempts:
        grouped[attempt.record.config_id].append(attempt)
    pending = inspected.manifest.in_flight
    cells = []
    for config in inspected.manifest.plan.configs:
        attempts = tuple(grouped[config.config_id])
        reservation = pending.reservation if pending and pending.reservation.config_id == config.config_id else None
        projected = []
        for attempt in attempts:
            is_b3 = config.configuration == "B3"
            projected.append(NativeAttemptCoverage(
                original=attempt,
                references=tuple(ref for ref in references if ref.path.startswith(f"runs/{attempt.record.run_id}/")),
                b3_stages=inspect_b3_attempt(attempt) if is_b3 else None,
                stage_unavailable_reason=None if is_b3 else "single-agent attempt has no five-role stage partition",
            ))
        cells.append(NativeCellCoverage(
            BenchmarkCellAccounting(config, tuple(attempt.record for attempt in attempts), reservation),
            tuple(projected),
        ))
    return NativeArchiveCoverage(
        manifest_sha256=sha256(inspected.content["manifest.json"]).hexdigest(),
        expected_plan=inspected.manifest.plan, cells=tuple(cells), pending=pending,
        manifest_total_attempt_usage=inspected.manifest.total_attempt_usage,
        references=references, metric_coverage=native_metric_coverage(),
    )


@dataclass(frozen=True)
class B4AttemptCoverage:
    original: B4NativeRunV7
    references: tuple[ArtifactReference, ...]
    stage_unavailable_reason: str
    candidate: CommonStructuredOutput | None
    accepted_output: CommonStructuredOutput | None
    acceptance_basis: CommonBasis | None
    acceptance_outcome: str | None
    output_unavailable_reason: str | None
    stages: None = None


@dataclass(frozen=True)
class B4ArchiveCoverage:
    manifest_sha256: str
    config: B4NativeConfigV7
    planned_run_ids: tuple[str, ...]
    missing_or_unexecuted: tuple[str, ...]
    attempts: tuple[B4AttemptCoverage, ...]
    references: tuple[ArtifactReference, ...]
    metric_coverage: tuple[MetricCoverage, ...]
    inspection: Literal["structural-original-observations-only"] = "structural-original-observations-only"


def inspect_native_b4_campaign_archive(
    directory: Path, *, expected_config: B4NativeConfigV7,
    expected_source: ScenarioDefinition, planned_run_ids: tuple[str, ...],
) -> B4ArchiveCoverage:
    """Inspect exact B4 originals, without treating policy-terminal as task success.

The existing reader validates owned histories. Its manifest-only API does not
return a live workflow observation; keep its indexed stage evidence references
instead of installing another replay owner or inventing a stage summary.
"""
    original_manifest = (directory / "manifest.json").read_bytes()
    manifest = verify_b4_native_archive(directory)
    if B4ArchiveManifestV7.model_validate(strict_json_loads(original_manifest)) != manifest:
        raise ValueError("B4 verified manifest differs from original manifest snapshot")
    if manifest.planned_run_ids != planned_run_ids:
        raise ValueError("B4 archive differs from independently planned attempt IDs")
    expected = parse_b4_native_config_json(expected_config.model_dump_json())
    selection = expected.reference_b3.scenario
    if any(getattr(selection, name) != getattr(expected_source, name) for name in (
        "scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant",
    )) or selection.event_sequence_identity != hash_event_sequence(expected_source):
        raise ValueError("B4 expected configuration differs from independent scenario")
    entries = {entry.path: entry for entry in manifest.files}

    def read(path: str) -> bytes:
        entry = entries[path]
        raw = (directory / path).read_bytes()
        if len(raw) != entry.size or sha256(raw).hexdigest() != entry.sha256:
            raise ValueError("B4 artifact changed after original archive inspection")
        return raw

    config = parse_b4_native_config_json(read("config.json"))
    if typed_bytes(config) != typed_bytes(expected):
        raise ValueError("B4 archive differs from independently frozen configuration")
    references = tuple(ArtifactReference(entry.path, entry.sha256) for entry in manifest.files)
    attempts = []
    for run_id in manifest.retained_run_ids:
        candidate: CommonStructuredOutput | None = None
        accepted_output: CommonStructuredOutput | None = None
        basis: CommonBasis | None = None
        outcome: str | None = None
        event_path = f"runs/{run_id}/adaptive-events.json"
        if event_path in entries:
            document = strict_json_loads(read(event_path))
            if not isinstance(document, list):
                raise ValueError("original B4 event sequence must be a list")
            # The archive reader already verified the journal; parse only the
            # original retained entries here, without replaying or installing an owner.
            for item in document:
                event = AdaptiveEvent.model_validate(item).observation
                if isinstance(event, VerificationEntry):
                    candidate, basis = event.entry.candidate, event.entry.context.basis
                elif isinstance(event, AdaptiveAcceptance):
                    acceptance = event.original_acceptance
                    accepted_output, outcome = acceptance.result.output, acceptance.result.outcome
                    if basis != acceptance.context.basis:
                        raise ValueError("original B4 acceptance differs from its entry basis")
        attempts.append(B4AttemptCoverage(
            original=parse_b4_native_run_json(read(f"runs/{run_id}/run.json")),
            references=tuple(ref for ref in references if ref.path.startswith(f"runs/{run_id}/")),
            stage_unavailable_reason="original stage evidence retained by reference; manifest reader supplies no derived workflow observation",
            candidate=candidate, accepted_output=accepted_output, acceptance_basis=basis,
            acceptance_outcome=outcome,
            output_unavailable_reason=None if candidate is not None else "no_original_verification_entry_policy_or_ingestion_outcome_is_not_content",
        ))
    if (directory / "manifest.json").read_bytes() != original_manifest:
        raise ValueError("B4 manifest changed during original archive inspection")
    return B4ArchiveCoverage(
        manifest_sha256=sha256(original_manifest).hexdigest(), config=config,
        planned_run_ids=manifest.planned_run_ids, missing_or_unexecuted=manifest.missing_or_unexecuted,
        attempts=tuple(attempts), references=references, metric_coverage=native_metric_coverage(),
    )
