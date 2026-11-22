"""Bind original campaign runs to case sources before canonical ingestion.

This registry is an application capability, not an imported receipt or a frozen
experiment configuration. It grants no execution or provider approval.
"""

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import RawEvidenceOwner, RawEvidenceScope, RawSourceError
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.dev30_source_binding import DtMode, bind_dev30_sources
from incident_platform.experiments.dev30_source_checkpoint import OwnedDev30SourceCheckpoint
from incident_platform.experiments.dev30_source_ingestion import Dev30CaseIngestion
from incident_platform.experiments.dev30_source_observations import (
    Dev30ObservedSources,
    install_raw_observed_sources,
    install_state_observed_sources,
)
from incident_platform.inference.model import RunContext
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.scheduler import EvidenceSink


@dataclass(frozen=True)
class Dev30RunBinding:
    run_id: str
    incident_id: str
    ingestion_parent_trace_id: str
    case_id: str
    dt_mode: DtMode

    def __post_init__(self) -> None:
        for value in (self.run_id, self.incident_id, self.ingestion_parent_trace_id, self.case_id):
            TypeAdapter(StableId).validate_python(value)
        if self.dt_mode not in ("on", "off"):
            raise ValueError("an explicit DT condition is required")


class Dev30SourceInstallation:
    """Own one observer per original run, with no replay on lookup or restart.

    The execution owner supplies reserved run bindings independently of model
    output. A B4 run uses its own run/incident; B3 pairing is verified by the
    campaign plan, not inferred from a shared incident or evidence label here.
    """

    def __init__(
        self, root: Path, runs: tuple[Dev30RunBinding, ...], *,
        checkpoints: Mapping[str, OwnedDev30SourceCheckpoint] | None = None,
    ) -> None:
        self._root = root.resolve(strict=True)
        self._cases = {case.case_id: case for case in load_dev30_catalog(self._root)}
        if not runs or any(run.case_id not in self._cases for run in runs):
            raise ValueError("all original run bindings must select pinned DEV30 cases")
        if len({run.run_id for run in runs}) != len(runs):
            raise ValueError("run identity cannot repeat in a source installation")
        self._runs = {run.run_id: run for run in runs}
        self._checkpoints = dict(checkpoints or {})
        if set(self._checkpoints) - set(self._runs):
            raise ValueError("source checkpoint is outside the original run selection")
        for run_id, checkpoint in self._checkpoints.items():
            run = self._runs[run_id]
            context = checkpoint.ingestion_context
            if checkpoint.binding != bind_dev30_sources(self._root, run.case_id, run.dt_mode) or (
                context.run_id, context.incident_id, context.trace_id,
            ) != (run.run_id, run.incident_id, run.ingestion_parent_trace_id):
                raise ValueError("source checkpoint differs from original run/case/condition binding")
        self._observed: dict[str, Dev30CaseIngestion] = {}
        self._owners: dict[tuple[str, str, int | None], Dev30ObservedSources] = {}
        self._state_stores: dict[tuple[str, str, int | None], PostgresStore] = {}
        self._raw_inputs: dict[tuple[str, str, int | None], tuple[RawEvidenceOwner, RawEvidenceScope]] = {}
        self._installation_lock = asyncio.Lock()

    def ingestion_sink(
        self, context: RunContext, source: ScenarioDefinition, sink: EvidenceSink,
    ) -> EvidenceSink:
        selected = self._selected(context)
        if context.trace_id != selected.ingestion_parent_trace_id:
            raise RawSourceError("DEV30_TRACE_MISMATCH", "ingestion belongs to another parent trace")
        if source != self._cases[selected.case_id].scenario:
            raise RawSourceError("DEV30_CASE_MISMATCH", "ingestion differs from the independently selected case")
        if context.run_id in self._observed:
            raise RawSourceError("DEV30_INGESTION_REPEATED", "an original ingestion observer already exists")
        checkpoint = self._checkpoints.get(context.run_id)
        observer = (checkpoint.ingestion(context, sink) if checkpoint is not None else
                    Dev30CaseIngestion(
                        bind_dev30_sources(self._root, selected.case_id, selected.dt_mode), context, sink,
                    ))
        self._observed[context.run_id] = observer
        return observer

    def _selected(self, context: RunContext) -> Dev30RunBinding:
        checked = RunContext.model_validate(context)
        selected = self._runs.get(checked.run_id)
        if selected is None or selected.incident_id != checked.incident_id:
            raise RawSourceError("DEV30_RUN_MISMATCH", "no original case binding owns this run/incident")
        return selected

    def _capture(self, context: RunContext) -> Dev30CaseIngestion:
        self._selected(context)
        observed = self._observed.get(context.run_id)
        if observed is None:
            raise RawSourceError("DEV30_INGESTION_MISSING", "original ingestion was not observed")
        observed.require_complete()
        return observed

    async def raw_sources(
        self, context: RunContext, evidence: RawEvidenceOwner, scope: RawEvidenceScope,
        *, new_id: Callable[[], str],
    ) -> Dev30ObservedSources:
        original = self._capture(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            existing = self._owners.get(key)
            if existing is not None:
                prior = self._raw_inputs.get(key)
                if prior is None or prior[0] is not evidence or prior[1] != scope:
                    raise RawSourceError("DEV30_OWNER_CHANGED", "raw owner cannot be replaced within an original trace")
                await existing.verify_basis(existing.basis, existing.evidence_sources)
                return existing
            owner = await install_raw_observed_sources(
                binding=original.binding, context=context, ingestion=original,
                evidence=evidence, scope=scope, new_id=new_id,
                checkpoint=self._checkpoints.get(context.run_id),
            )
            self._owners[key] = owner
            self._raw_inputs[key] = evidence, scope
            return owner

    async def state_sources(
        self, context: RunContext, store: PostgresStore, *, new_id: Callable[[], str],
    ) -> Dev30ObservedSources:
        original = self._capture(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            existing = self._owners.get(key)
            if existing is not None:
                if self._state_stores.get(key) is not store:
                    raise RawSourceError("DEV30_OWNER_CHANGED", "canonical store cannot be replaced within an original trace")
                await existing.verify_basis(existing.basis, existing.evidence_sources)
                return existing
            owner = await install_state_observed_sources(
                binding=original.binding, context=context, ingestion=original, store=store, new_id=new_id,
                checkpoint=self._checkpoints.get(context.run_id),
            )
            self._owners[key] = owner
            self._state_stores[key] = store
            return owner

    async def recover_raw_sources(
        self, context: RunContext, evidence: RawEvidenceOwner, scope: RawEvidenceScope,
        *, new_id: Callable[[], str],
    ) -> Dev30ObservedSources:
        """Recover only original settled source work, with a real canonical raw owner."""
        self._selected(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            if key in self._owners:
                raise RawSourceError("DEV30_OWNER_EXISTS", "source recovery cannot replace a live owner")
            checkpoint = self._checkpoints.get(context.run_id)
            if checkpoint is None:
                raise RawSourceError("DEV30_OWNER_UNAVAILABLE", "no original source checkpoint was installed")
            owner = await checkpoint.recover_raw(context=context, evidence=evidence, scope=scope, new_id=new_id)
            self._owners[key] = owner
            self._raw_inputs[key] = evidence, scope
            return owner

    async def recover_state_sources(
        self, context: RunContext, store: PostgresStore, *, new_id: Callable[[], str],
    ) -> Dev30ObservedSources:
        """Recover original reads against the actual current canonical State store."""
        self._selected(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            if key in self._owners:
                raise RawSourceError("DEV30_OWNER_EXISTS", "source recovery cannot replace a live owner")
            checkpoint = self._checkpoints.get(context.run_id)
            if checkpoint is None:
                raise RawSourceError("DEV30_OWNER_UNAVAILABLE", "no original source checkpoint was installed")
            owner = await checkpoint.recover_state(context=context, store=store, new_id=new_id)
            self._owners[key] = owner
            self._state_stores[key] = store
            return owner
