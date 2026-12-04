"""Check the sources saved alongside an incident's state history."""

from dataclasses import asdict, dataclass, replace

from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.digital_twin.context import (
    dt_context_json_bytes,
    hash_dt_context,
    load_dt_context_json,
)
from incident_platform.digital_twin.context_interfaces import SavedContextSources
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.map_hash import dt_map_hash_bytes
from incident_platform.digital_twin.map_io import load_dt_map_json, parse_dt_map
from incident_platform.digital_twin.state_updates import (
    DtContextTransition,
    apply_dt_context_delta,
)
from incident_platform.evidence.loader import dump_evidence, load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.evaluation import (
    hash_sop_evaluation,
    load_sop_evaluation_json,
    sop_evaluation_json_bytes,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import ExistingItemBinding, SopSourceRef
from incident_platform.sop.source_interfaces import SopEvaluationReader, SopSourceReader
from incident_platform.sop.state_updates import (
    SopMissingInformationTransition,
    apply_sop_missing_information_delta,
)
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import AddEvidenceRef, StateDelta
from incident_platform.state.evidence_session import STATE_BUILDER_ID, EvidenceStateHistory
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta


@dataclass(frozen=True)
class SourceArchiveDependencies:
    """Use the app's installed source and history readers."""

    sop: SopSourceReader | None = None
    evaluations: SopEvaluationReader | None = None
    contexts: ContextService | None = None
    dt_sources: SavedContextSources | None = None


def source_prefix(run_prefix: str, version: int) -> str:
    return run_prefix + f"state/sources/{version:06d}/"


def source_history_files(
    run_prefix: str, history: EvidenceStateHistory, dependencies: SourceArchiveDependencies | None,
) -> dict[str, bytes]:
    """Recompute saved associations before producing any archive bytes."""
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
        prefix = source_prefix(run_prefix, version)
        if isinstance(transition, DtContextTransition):
            files[prefix + "context.json"] = dt_context_json_bytes(transition.context)
        else:
            files[prefix + "evaluation.json"] = sop_evaluation_json_bytes(transition.evaluation)
    if not files:
        return files
    restored, sources = restore_source_history(
        run_prefix, history.initial_state, history.accepted_deltas,
        history.stored_evidence_records, files, dependencies,
    )
    if _collect_ordered_associations(restored) != _collect_ordered_associations(history):
        raise ExportIntegrityError("saved source associations differ from independent replay")
    files.update(sources)
    return files


def _collect_ordered_associations(history: EvidenceStateHistory) -> EvidenceStateHistory:
    """Registered set fields can reorder during independent evaluation."""
    return replace(
        history,
        verified_dt_contexts=tuple(replace(
            t, context=load_dt_context_json(dt_context_json_bytes(t.context)),
        ) for t in history.verified_dt_contexts),
        verified_sop_evaluations=tuple(replace(
            t, evaluation=load_sop_evaluation_json(sop_evaluation_json_bytes(t.evaluation)),
        ) for t in history.verified_sop_evaluations),
    )


def restore_source_history(
    run_prefix: str,
    initial: IncidentState,
    deltas: tuple[StateDelta, ...],
    evidence: tuple[AnyEvidenceRecord, ...],
    content: dict[str, bytes],
    dependencies: SourceArchiveDependencies | None,
) -> tuple[EvidenceStateHistory, dict[str, bytes]]:
    """Recompute using the independently installed readers, returning the exact required companion files.

    The caller compares these bytes with the inventory. That proves saved-source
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
        prefix = source_prefix(run_prefix, delta.to_state_version)
        context_raw = content.get(prefix + "context.json")
        evaluation_raw = content.get(prefix + "evaluation.json")
        if context_raw is not None and evaluation_raw is not None:
            raise ExportIntegrityError("one State delta has multiple source associations")
        if (delta.actor.kind, delta.actor.actor_id, delta.actor.role) != (
            "service", STATE_BUILDER_ID, None,
        ):
            raise ExportIntegrityError("State history differs from the approved B2 actor")
        if context_raw is not None:
            context = load_dt_context_json(context_raw)
            reference = DtContextArtifactRef(
                schema_id="dt_context",
                context_id=context.context_id, artifact_hash=hash_dt_context(context),
            )
            if dependencies.contexts is None:
                raise ExportIntegrityError("To read the Digital Twin history, verify the saved permissions.")
            accepted = apply_dt_context_delta(
                state, delta, reference, context_service=dependencies.contexts,
            )
            if dt_context_json_bytes(accepted.context) != dt_context_json_bytes(context):
                raise ExportIntegrityError("archived context differs from independently saved context")
            contexts.append(accepted)
            state = accepted.state
            expected[prefix + "context.json"] = dt_context_json_bytes(context)
            expected.update(_context_sources(prefix, reference, dependencies))
        elif evaluation_raw is not None:
            evaluation = load_sop_evaluation_json(evaluation_raw)
            if dependencies.sop is None:
                raise ExportIntegrityError("Reading SOP history needs separate readers for sources and saved evaluations.")
            if dependencies.evaluations is None:
                raise ExportIntegrityError("Reading SOP history needs a separate reader for saved evaluations.")
            evaluation_ref = EvaluationRef(
                schema_id="sop_evaluation",
                evaluation_id=evaluation.evaluation_id, artifact_hash=hash_sop_evaluation(evaluation),
            )
            saved_evaluation = dependencies.evaluations.load(evaluation_ref)
            if not isinstance(saved_evaluation, bytes) or sop_evaluation_json_bytes(
                load_sop_evaluation_json(saved_evaluation)
            ) != sop_evaluation_json_bytes(evaluation):
                raise ExportIntegrityError("SOP evaluation differs from the independently saved record")
            accepted_by_id = {e.evidence_id: dump_evidence(e) for e in evidence[:registered]}
            for evidence_ref in evaluation.input.evidence_sources:
                raw = dependencies.sop.evidence_json(evidence_ref)
                if not isinstance(raw, bytes) or (
                    evidence_ref.run_id != state.run_id
                    or accepted_by_id.get(evidence_ref.evidence_id) != dump_evidence(load_evidence_json(raw))
                ):
                    raise ExportIntegrityError("SOP source differs from accepted reports from the run")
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
            expected[prefix + "evaluation.json"] = sop_evaluation_json_bytes(evaluation)
            companions = _evaluation_sources(prefix, evaluation, dependencies)
            for index, evidence_ref in enumerate(evaluation.input.evidence_sources, 1):
                saved_evidence = load_evidence_json(companions[prefix + f"evidence/{index:06d}.json"])
                if accepted_by_id.get(evidence_ref.evidence_id) != dump_evidence(saved_evidence):
                    raise ExportIntegrityError("The evidence reader changed while gathering SOP sources.")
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
    # A failed ingestion may keep one accepted report before its delta commits.
    if len(evidence) > registered + 1:
        raise ExportIntegrityError("accepted evidence exceeds the accepted registration prefix")
    return EvidenceStateHistory(
        initial, deltas, state, bind_incident_state(state), evidence,
        tuple(contexts), tuple(evaluations),
    ), expected


def _context_sources(
    prefix: str, reference: DtContextArtifactRef, dependencies: SourceArchiveDependencies,
) -> dict[str, bytes]:
    if dependencies.contexts is None or dependencies.dt_sources is None:
        raise ExportIntegrityError("Digital Twin history needs an independent map reader.")
    context = dependencies.contexts.check_saved_context(reference)
    raw = dependencies.dt_sources.load_map(context.query.map_ref)
    if isinstance(raw, str | bytes):
        building_map = load_dt_map_json(raw)
    else:
        building_map = parse_dt_map(raw)
    # ContextService independently checks this same identity against its installed
    # source reader. Compare the related file against that reference too.
    from incident_platform.digital_twin.query import get_map_identity
    identity = get_map_identity(building_map)
    ref = context.query.map_ref
    if (
        (identity.map_id, identity.map_revision) !=
        (ref.map_id, ref.map_revision)
        or identity.value != ref.artifact_hash.value
        or identity.hash_algorithm != ref.artifact_hash.hash_algorithm
        or identity.json_format != ref.artifact_hash.json_format
        or identity.hash_fields != ref.artifact_hash.hash_fields
    ):
        raise ExportIntegrityError("The saved map differs from the map used for this query.")
    return {
        prefix + "building_map.json": dt_map_hash_bytes(building_map),
        prefix + "saved-context.json": dt_context_json_bytes(context),
    }


def _evaluation_sources(
    prefix: str, evaluation: SopEvaluation, dependencies: SourceArchiveDependencies,
) -> dict[str, bytes]:
    assert dependencies.sop is not None
    files: dict[str, bytes] = {}
    references = tuple(
        SopSourceRef.model_validate(copy_source_values(reference))
        for reference in evaluation.input.sop_sources
    )
    for index, reference in enumerate(references, 1):
        # A source callback must not mutate either the evaluation or its expected identity.
        selector = SopSourceRef.model_validate(copy_source_values(reference))
        raw = dependencies.sop.sop_json(selector)
        if not isinstance(raw, bytes):
            raise ExportIntegrityError("saved SOP source bytes are unavailable")
        definition = load_sop_definition_json(raw)
        if (
            (definition.sop_id, definition.step_set) !=
            (reference.sop_id, reference.step_set)
            or asdict(hash_sop_definition(definition)) != reference.artifact_hash.model_dump()
        ):
            raise ExportIntegrityError("saved SOP source differs from its exact reference")
        files[prefix + f"sops/{index:06d}.json"] = raw
    for index, reference_evidence in enumerate(evaluation.input.evidence_sources, 1):
        raw = dependencies.sop.evidence_json(reference_evidence)
        if not isinstance(raw, bytes):
            raise ExportIntegrityError("saved SOP evidence bytes are unavailable")
        load_evidence_json(raw)
        files[prefix + f"evidence/{index:06d}.json"] = raw
    for index, reference_context in enumerate(evaluation.input.dt_contexts, 1):
        files.update(_context_sources(prefix + f"contexts/{index:06d}/", reference_context, dependencies))
    # Copy the earlier checked evaluation from history. Leave the current candidate out of the index.
    history = dependencies.sop.history_for(evaluation.input.state)
    for index, binding in enumerate(evaluation.input.item_bindings, 1):
        if isinstance(binding, ExistingItemBinding):
            raw = history.evaluation_json(binding.prior_evaluation)
            if not isinstance(raw, bytes):
                raise ExportIntegrityError("earlier saved evaluation is unavailable")
            prior = load_sop_evaluation_json(raw)
            if (
                prior.evaluation_id != binding.prior_evaluation.evaluation_id
                or hash_sop_evaluation(prior) != binding.prior_evaluation.artifact_hash
            ):
                raise ExportIntegrityError("earlier saved evaluation differs from its reference")
            files[prefix + f"prior-evaluations/{index:06d}.json"] = raw
    return files
