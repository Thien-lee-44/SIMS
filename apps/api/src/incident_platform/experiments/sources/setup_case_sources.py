"""Match each original run to the sources it can read."""

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import (
    SOURCE_CASE_MISMATCH,
    RawEvidenceReader,
    RawEvidenceScope,
    RawSourceError,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
    DigitalTwinCondition,
)
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.ingestion import CaseEvidenceIngestion
from incident_platform.experiments.sources.source_read_log import CaseSourceLog
from incident_platform.experiments.sources.source_reads import (
    CaseSourceReader,
    install_raw_observed_sources,
    install_state_observed_sources,
)
from incident_platform.inference.model import RunContext
from incident_platform.persistence.errors import SOURCE_LOG_MISSING
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.scheduler import EvidenceSender


@dataclass(frozen=True)
class RunCaseSelection:
    run_id: str
    incident_id: str
    ingestion_parent_trace_id: str
    case_id: str
    dt_mode: DigitalTwinCondition

    def __post_init__(self) -> None:
        for value in (self.run_id, self.incident_id, self.ingestion_parent_trace_id, self.case_id):
            TypeAdapter(StableId).validate_python(value)
        if self.dt_mode not in (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF):
            raise ValueError("an explicit Digital Twin condition is required")


class CaseSourceSetup:
    """Set up one observer per original run. Lookups and restart only read existing records.

    The run store supplies reserved run references independently of model
    output. B4 uses separate run and incident IDs. B3 pairing is verified by the
    campaign plan, not inferred from a shared incident or evidence label here.
    """

    def __init__(
        self, root: Path, runs: tuple[RunCaseSelection, ...], *,
        checkpoints: Mapping[str, CaseSourceLog] | None = None,
    ) -> None:
        self._root = root.resolve(strict=True)
        self._cases = {case.case_id: case for case in load_comparison_cases(self._root)}
        if not runs or any(run.case_id not in self._cases for run in runs):
            raise ValueError("each run must use a case from the checked comparison list")
        if len({run.run_id for run in runs}) != len(runs):
            raise ValueError("run identity cannot repeat in a source installation")
        self._runs = {run.run_id: run for run in runs}
        self._checkpoints = dict(checkpoints or {})
        if set(self._checkpoints) - set(self._runs):
            raise ValueError("source checkpoint is outside the original run selection")
        for run_id, checkpoint in self._checkpoints.items():
            run = self._runs[run_id]
            context = checkpoint.ingestion_context
            if checkpoint.binding != load_case_sources(self._root, run.case_id, run.dt_mode) or (
                context.run_id, context.incident_id, context.trace_id,
            ) != (run.run_id, run.incident_id, run.ingestion_parent_trace_id):
                raise ValueError("source checkpoint differs from original run/case/condition binding")
        self._observed: dict[str, CaseEvidenceIngestion] = {}
        self._readers: dict[tuple[str, str, int | None], CaseSourceReader] = {}
        self._state_stores: dict[tuple[str, str, int | None], PostgresStore] = {}
        self._raw_inputs: dict[tuple[str, str, int | None], tuple[RawEvidenceReader, RawEvidenceScope]] = {}
        self._installation_lock = asyncio.Lock()

    def wrap_evidence_sender(
        self, context: RunContext, source: ScenarioDefinition, sender: EvidenceSender,
    ) -> EvidenceSender:
        selected = self._selected(context)
        if context.trace_id != selected.ingestion_parent_trace_id:
            raise RawSourceError("SOURCE_TRACE_MISMATCH", "ingestion belongs to another parent trace")
        if source != self._cases[selected.case_id].scenario:
            raise RawSourceError(SOURCE_CASE_MISMATCH, "ingestion differs from the independently selected case")
        if context.run_id in self._observed:
            raise RawSourceError("EVIDENCE_DELIVERY_ALREADY_STARTED", "an original ingestion observer already exists")
        checkpoint = self._checkpoints.get(context.run_id)
        observer = (checkpoint.ingestion(context, sender) if checkpoint is not None else
                    CaseEvidenceIngestion(
                        load_case_sources(self._root, selected.case_id, selected.dt_mode), context, sender,
                    ))
        self._observed[context.run_id] = observer
        return observer

    def _selected(self, context: RunContext) -> RunCaseSelection:
        checked = RunContext.model_validate(context)
        selected = self._runs.get(checked.run_id)
        if selected is None or selected.incident_id != checked.incident_id:
            raise RawSourceError("RUN_CASE_MISMATCH", "No case is linked to this run and incident.")
        return selected

    def _read_ingestion(self, context: RunContext) -> CaseEvidenceIngestion:
        self._selected(context)
        observed = self._observed.get(context.run_id)
        if observed is None:
            raise RawSourceError("EVIDENCE_DELIVERY_MISSING", "original ingestion was not observed")
        observed.require_complete()
        return observed

    async def raw_sources(
        self, context: RunContext, evidence: RawEvidenceReader, scope: RawEvidenceScope,
        *, new_id: Callable[[], str],
    ) -> CaseSourceReader:
        original = self._read_ingestion(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            existing = self._readers.get(key)
            if existing is not None:
                prior = self._raw_inputs.get(key)
                if prior is None or prior[0] is not evidence or prior[1] != scope:
                    raise RawSourceError("SOURCE_STORE_CHANGED", "The raw evidence store cannot change within a trace.")
                await existing.verify_basis(existing.basis, existing.evidence_sources)
                return existing
            reader = await install_raw_observed_sources(
                binding=original.binding, context=context, ingestion=original,
                evidence=evidence, scope=scope, new_id=new_id,
                checkpoint=self._checkpoints.get(context.run_id),
            )
            self._readers[key] = reader
            self._raw_inputs[key] = evidence, scope
            return reader

    async def state_sources(
        self, context: RunContext, store: PostgresStore, *, new_id: Callable[[], str],
    ) -> CaseSourceReader:
        original = self._read_ingestion(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            existing = self._readers.get(key)
            if existing is not None:
                if self._state_stores.get(key) is not store:
                    raise RawSourceError("SOURCE_STORE_CHANGED", "accepted store cannot be replaced within an original trace")
                await existing.verify_basis(existing.basis, existing.evidence_sources)
                return existing
            reader = await install_state_observed_sources(
                binding=original.binding, context=context, ingestion=original, store=store, new_id=new_id,
                checkpoint=self._checkpoints.get(context.run_id),
            )
            self._readers[key] = reader
            self._state_stores[key] = store
            return reader

    async def recover_raw_sources(
        self, context: RunContext, evidence: RawEvidenceReader, scope: RawEvidenceScope,
        *, new_id: Callable[[], str],
    ) -> CaseSourceReader:
        """Recover confirmed source reads from the installed raw evidence store."""
        self._selected(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            if key in self._readers:
                raise RawSourceError("SOURCE_READER_ALREADY_OPEN", "source recovery requires a separate reader")
            checkpoint = self._checkpoints.get(context.run_id)
            if checkpoint is None:
                raise RawSourceError(SOURCE_LOG_MISSING, "no original source checkpoint was installed")
            reader = await checkpoint.recover_raw(context=context, evidence=evidence, scope=scope, new_id=new_id)
            self._readers[key] = reader
            self._raw_inputs[key] = evidence, scope
            return reader

    async def recover_state_sources(
        self, context: RunContext, store: PostgresStore, *, new_id: Callable[[], str],
    ) -> CaseSourceReader:
        """Recover original reads against the actual current incident state store."""
        self._selected(context)
        key = context.run_id, context.trace_id, context.state_version
        async with self._installation_lock:
            if key in self._readers:
                raise RawSourceError("SOURCE_READER_ALREADY_OPEN", "source recovery requires a separate reader")
            checkpoint = self._checkpoints.get(context.run_id)
            if checkpoint is None:
                raise RawSourceError(SOURCE_LOG_MISSING, "no original source checkpoint was installed")
            reader = await checkpoint.recover_state(context=context, store=store, new_id=new_id)
            self._readers[key] = reader
            self._state_stores[key] = store
            return reader
