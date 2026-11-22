"""Existing source wires retained beside a v3 State history; never archive authority.

Applications supply the source/history and recorded-permission owners independently.
No resolver is constructed from imported files, and no candidate is added to history.
"""

from dataclasses import asdict, dataclass, replace

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.digital_twin.canonical import canonical_dt_snapshot_bytes
from incident_platform.digital_twin.context import (
    canonical_dt_context_bytes,
    hash_dt_context,
    load_dt_context_json,
)
from incident_platform.digital_twin.context_ports import RetainedContextSources
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.loader import load_dt_snapshot_json, parse_dt_snapshot
from incident_platform.digital_twin.state_integration import (
    DtContextTransition,
    apply_dt_context_delta,
)
from incident_platform.evidence.loader import dump_evidence, load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.b2 import B2StateHistory
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.evaluation import (
    canonical_sop_evaluation_bytes,
    hash_sop_evaluation,
    load_sop_evaluation_json,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import ExistingItemBinding, SopSourceRef
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader
from incident_platform.sop.state_integration import (
    SopMissingInformationTransition,
    apply_sop_missing_information_delta,
)
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import AddEvidenceRef, StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta


@dataclass(frozen=True)
class SourceArchiveDependencies:
    """Installed application owners, not serialized permission/history claims."""

    sop: SopSourceReader | None = None
    evaluations: EvaluationOwner | None = None
    contexts: ContextService | None = None
    dt_sources: RetainedContextSources | None = None


def source_prefix(own: str, version: int) -> str:
    return own + f"state/sources/{version:06d}/"


def source_history_files(
    own: str, history: B2StateHistory, dependencies: SourceArchiveDependencies | None,
) -> dict[str, bytes]:
    """Recompute retained associations before producing any archive bytes."""
    files: dict[str, bytes] = {}
    by_version = {d.to_state_version: d for d in history.accepted_deltas}
    seen: set[int] = set()
    transitions: tuple[DtContextTransition | SopMissingInformationTransition, ...] = (
        *history.verified_dt_contexts, *history.verified_sop_evaluations,
    )
    for transition in transitions:
        version = transition.delta.to_state_version
        if version in seen or by_version.get(version) != transition.delta:
            raise ExportIntegrityError("source association is duplicate or outside State history")
        seen.add(version)
        prefix = source_prefix(own, version)
        if isinstance(transition, DtContextTransition):
            files[prefix + "context.json"] = canonical_dt_context_bytes(transition.context)
        else:
            files[prefix + "evaluation.json"] = canonical_sop_evaluation_bytes(transition.evaluation)
    if not files:
        return files
    restored, sources = restore_source_history(
        own, history.initial_state, history.accepted_deltas,
        history.canonical_evidence_records, files, dependencies,
    )
    if _canonical_associations(restored) != _canonical_associations(history):
        raise ExportIntegrityError("retained source associations differ from independent replay")
    files.update(sources)
    return files


def _canonical_associations(history: B2StateHistory) -> B2StateHistory:
    """Registered set fields can reorder during independent evaluation."""
    return replace(
        history,
        verified_dt_contexts=tuple(replace(
            t, context=load_dt_context_json(canonical_dt_context_bytes(t.context)),
        ) for t in history.verified_dt_contexts),
        verified_sop_evaluations=tuple(replace(
            t, evaluation=load_sop_evaluation_json(canonical_sop_evaluation_bytes(t.evaluation)),
        ) for t in history.verified_sop_evaluations),
    )


def restore_source_history(
    own: str,
    initial: IncidentState,
    deltas: tuple[StateDelta, ...],
    evidence: tuple[AnyEvidenceRecord, ...],
    content: dict[str, bytes],
    dependencies: SourceArchiveDependencies | None,
) -> tuple[B2StateHistory, dict[str, bytes]]:
    """Recompute using external owners, returning the exact required companion files.

    The caller compares these bytes with the inventory. That proves retained-source
    consistency, not that the archive can authorize a command or resume execution.
    """
    if dependencies is None:
        raise ExportIntegrityError("source history requires independent application dependencies")
    state = initial
    contexts: list[DtContextTransition] = []
    evaluations: list[SopMissingInformationTransition] = []
    expected: dict[str, bytes] = {}
    registered = 0
    for delta in deltas:
        prefix = source_prefix(own, delta.to_state_version)
        context_raw = content.get(prefix + "context.json")
        evaluation_raw = content.get(prefix + "evaluation.json")
        if context_raw is not None and evaluation_raw is not None:
            raise ExportIntegrityError("one State delta has multiple source associations")
        if (delta.actor.kind, delta.actor.actor_id, delta.actor.role) != (
            "service", "b2-state-builder", None,
        ):
            raise ExportIntegrityError("State history differs from the approved B2 actor")
        if context_raw is not None:
            context = load_dt_context_json(context_raw)
            reference = DtContextArtifactRef(
                schema_id="dt_context", schema_version=context.schema_version,
                context_id=context.context_id, artifact_hash=hash_dt_context(context),
            )
            if dependencies.contexts is None:
                raise ExportIntegrityError("DT history requires a recorded-permission verifier")
            accepted = apply_dt_context_delta(
                state, delta, reference, context_service=dependencies.contexts,
            )
            if canonical_dt_context_bytes(accepted.context) != canonical_dt_context_bytes(context):
                raise ExportIntegrityError("archived context differs from independently retained context")
            contexts.append(accepted)
            state = accepted.state
            expected[prefix + "context.json"] = canonical_dt_context_bytes(context)
            expected.update(_context_sources(prefix, reference, dependencies))
        elif evaluation_raw is not None:
            evaluation = load_sop_evaluation_json(evaluation_raw)
            if dependencies.sop is None:
                raise ExportIntegrityError("SOP history requires independent source/history owners")
            if dependencies.evaluations is None:
                raise ExportIntegrityError("SOP history requires an independent retained-evaluation owner")
            evaluation_ref = EvaluationRef(
                schema_id="sop_evaluation", schema_version=evaluation.schema_version,
                evaluation_id=evaluation.evaluation_id, artifact_hash=hash_sop_evaluation(evaluation),
            )
            retained = dependencies.evaluations.load(evaluation_ref)
            if not isinstance(retained, bytes) or canonical_sop_evaluation_bytes(
                load_sop_evaluation_json(retained)
            ) != canonical_sop_evaluation_bytes(evaluation):
                raise ExportIntegrityError("SOP evaluation differs from the independently retained record")
            canonical = {e.evidence_id: dump_evidence(e) for e in evidence[:registered]}
            for evidence_ref in evaluation.input.evidence_sources:
                raw = dependencies.sop.evidence_json(evidence_ref)
                if not isinstance(raw, bytes) or (
                    evidence_ref.run_id != state.run_id
                    or canonical.get(evidence_ref.evidence_id) != dump_evidence(load_evidence_json(raw))
                ):
                    raise ExportIntegrityError("SOP source differs from canonical delivered evidence")
            prior_refs = {t.evaluation_ref for t in evaluations}
            if any(
                isinstance(link, ExistingItemBinding) and link.prior_evaluation not in prior_refs
                for link in evaluation.input.item_bindings
            ):
                raise ExportIntegrityError("prior SOP evaluation is outside the archived State history")
            accepted_sop = apply_sop_missing_information_delta(
                state, delta, evaluation, source_reader=dependencies.sop,
                context_service=dependencies.contexts,
            )
            evaluations.append(accepted_sop)
            state = accepted_sop.state
            expected[prefix + "evaluation.json"] = canonical_sop_evaluation_bytes(evaluation)
            companions = _evaluation_sources(prefix, evaluation, dependencies)
            for index, evidence_ref in enumerate(evaluation.input.evidence_sources, 1):
                retained_evidence = load_evidence_json(companions[prefix + f"evidence/{index:06d}.json"])
                if canonical.get(evidence_ref.evidence_id) != dump_evidence(retained_evidence):
                    raise ExportIntegrityError("SOP evidence owner changed during source collection")
            expected.update(companions)
        else:
            if (
                len(delta.changes) != 1 or not isinstance(delta.changes[0], AddEvidenceRef)
                or registered >= len(evidence)
                or delta.changes[0].evidence_ref.evidence_id != evidence[registered].evidence_id
            ):
                raise ExportIntegrityError("State delta has no verified source or evidence association")
            state = apply_state_delta(state, delta)
            registered += 1
    # A failed ingestion may retain one canonical record before its delta commits.
    if len(evidence) > registered + 1:
        raise ExportIntegrityError("canonical evidence exceeds the accepted registration prefix")
    return B2StateHistory(
        initial, deltas, state, bind_incident_state(state), evidence,
        tuple(contexts), tuple(evaluations),
    ), expected


def _context_sources(
    prefix: str, reference: DtContextArtifactRef, dependencies: SourceArchiveDependencies,
) -> dict[str, bytes]:
    if dependencies.contexts is None or dependencies.dt_sources is None:
        raise ExportIntegrityError("DT history requires independent retained snapshot sources")
    context = dependencies.contexts.verify_retained(reference)
    raw = dependencies.dt_sources.load_snapshot(context.query.snapshot)
    if isinstance(raw, str | bytes):
        snapshot = load_dt_snapshot_json(raw)
    else:
        snapshot = parse_dt_snapshot(raw)
    # ContextService independently checks this same identity against its installed
    # source owner. Compare the companion against that reference as well.
    from incident_platform.digital_twin.query import snapshot_identity
    identity = snapshot_identity(snapshot)
    ref = context.query.snapshot
    if (
        (identity.dt_snapshot_id, identity.dt_snapshot_version) !=
        (ref.dt_snapshot_id, ref.dt_snapshot_version)
        or identity.value != ref.artifact_hash.value
        or identity.hash_algorithm != ref.artifact_hash.hash_algorithm
        or identity.canonicalization_id != ref.artifact_hash.canonicalization_id
        or identity.projection_id != ref.artifact_hash.projection_id
    ):
        raise ExportIntegrityError("retained DT snapshot differs from its context source")
    return {
        prefix + "snapshot.json": canonical_dt_snapshot_bytes(snapshot),
        prefix + "retained-context.json": canonical_dt_context_bytes(context),
    }


def _evaluation_sources(
    prefix: str, evaluation: SopEvaluation, dependencies: SourceArchiveDependencies,
) -> dict[str, bytes]:
    assert dependencies.sop is not None
    files: dict[str, bytes] = {}
    references = tuple(
        SopSourceRef.model_validate(source_snapshot(reference))
        for reference in evaluation.input.sop_sources
    )
    for index, reference in enumerate(references, 1):
        # A source callback must not mutate either the evaluation or its expected identity.
        selector = SopSourceRef.model_validate(source_snapshot(reference))
        raw = dependencies.sop.sop_json(selector)
        if not isinstance(raw, bytes):
            raise ExportIntegrityError("retained SOP source bytes are unavailable")
        definition = load_sop_definition_json(raw)
        if (
            (definition.sop_id, definition.sop_data_version) !=
            (reference.sop_id, reference.sop_data_version)
            or asdict(hash_sop_definition(definition)) != reference.artifact_hash.model_dump()
        ):
            raise ExportIntegrityError("retained SOP source differs from its exact reference")
        files[prefix + f"sops/{index:06d}.json"] = raw
    for index, reference_evidence in enumerate(evaluation.input.evidence_sources, 1):
        raw = dependencies.sop.evidence_json(reference_evidence)
        if not isinstance(raw, bytes):
            raise ExportIntegrityError("retained SOP evidence bytes are unavailable")
        load_evidence_json(raw)
        files[prefix + f"evidence/{index:06d}.json"] = raw
    for index, reference_context in enumerate(evaluation.input.dt_contexts, 1):
        files.update(_context_sources(prefix + f"contexts/{index:06d}/", reference_context, dependencies))
    # A prior canonical evaluation remains owned by the installed history index;
    # copying it is not promotion of the current candidate into that index.
    history = dependencies.sop.history_for(evaluation.input.state)
    for index, binding in enumerate(evaluation.input.item_bindings, 1):
        if isinstance(binding, ExistingItemBinding):
            raw = history.evaluation_json(binding.prior_evaluation)
            if not isinstance(raw, bytes):
                raise ExportIntegrityError("canonical prior evaluation is unavailable")
            prior = load_sop_evaluation_json(raw)
            if (
                prior.evaluation_id != binding.prior_evaluation.evaluation_id
                or hash_sop_evaluation(prior) != binding.prior_evaluation.artifact_hash
            ):
                raise ExportIntegrityError("canonical prior evaluation differs from its reference")
            files[prefix + f"prior-evaluations/{index:06d}.json"] = raw
    return files
