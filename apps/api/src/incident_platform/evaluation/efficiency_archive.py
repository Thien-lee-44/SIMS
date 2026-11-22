"""ADR0041: immutable efficiency lineage, distinct from source authorization."""

import os
import stat
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from pydantic import Field, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evaluation.paired_dev import (
    MAX_ARTIFACT_BYTES,
    PairedAnalysis,
    analyze_paired_dev,
    load_paired_analysis,
    serialize_paired_analysis,
)
from incident_platform.evaluation.paired_source import (
    EfficiencyMetric,
    _EfficiencySource,
    _project_efficiency,
    _verified_efficiency_source,
)
from incident_platform.experiments.archive_publication import publish_inspected_files
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import CommonAttemptEnvironment
from incident_platform.experiments.export import (
    ExportIntegrityError,
    _entry_mode,
    _require_empty_target,
)
from incident_platform.experiments.records import Sha256Hex
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.output.full_model import FullRecord

INDEX_PATH = "index.json"
MAX_INDEX_BYTES = 64 * 1024
_METRICS = frozenset(get_args(EfficiencyMetric))
_FILENAMES = frozenset(f"{metric}.json" for metric in _METRICS)


class EfficiencySourceReference(FullRecord):
    schema_id: Literal["export_manifest"]
    schema_version: Literal["4.0.0"]
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    manifest_bytes_sha256: Sha256Hex


class EfficiencyResultReference(FullRecord):
    metric_id: EfficiencyMetric
    path: str
    schema_id: Literal["dev_base_paired_analysis"]
    schema_version: Literal["1.0.0"]
    byte_length: Annotated[PositiveInt, Field(le=MAX_ARTIFACT_BYTES)]
    bytes_sha256: Sha256Hex

    @model_validator(mode="after")
    def _filename(self) -> Self:
        if self.path != f"{self.metric_id}.json":
            raise ValueError("efficiency result requires its exact fixed filename")
        return self


class EfficiencyIndex(FullRecord):
    schema_id: Literal["dev_efficiency_index"]
    schema_version: Literal["1.0.0"]
    purpose: Literal["development_efficiency_lineage_only"]
    derivation_version: Literal["common-efficiency-input-r1"]
    source: EfficiencySourceReference
    results: Annotated[tuple[EfficiencyResultReference, ...], Field(min_length=1, max_length=4)]
    publication_offline_assessments: NonNegativeInt

    @model_validator(mode="after")
    def _inventory(self) -> Self:
        metrics = tuple(entry.metric_id for entry in self.results)
        if metrics != tuple(sorted(set(metrics))):
            raise ValueError("efficiency metrics must be sorted and unique")
        return self


@dataclass(frozen=True)
class InspectedEfficiencyBundle:
    """Structural inspection only; parsed references do not establish authority."""

    index: EfficiencyIndex
    reports: tuple[PairedAnalysis, ...]
    content: tuple[tuple[str, bytes], ...]


@dataclass(frozen=True)
class VerifiedEfficiencyBundle:
    """Result of this fresh operation, not a serialized or reusable access grant."""

    bundle: InspectedEfficiencyBundle
    offline_assessments: int


def load_efficiency_index(raw: str | bytes) -> EfficiencyIndex:
    if len(raw.encode("utf-8") if isinstance(raw, str) else raw) > MAX_INDEX_BYTES:
        raise ValueError("efficiency index exceeds byte limit")
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise TypeError("efficiency index must be an object")
    check_envelope(document, "dev_efficiency_index", frozenset({"1.0.0"}))
    return EfficiencyIndex.model_validate(document)


def _read_bounded(path: Path, limit: int) -> bytes:
    if not stat.S_ISREG(_entry_mode(path)) or path.stat().st_size > limit:
        raise ExportIntegrityError("efficiency artifact is not a bounded regular file")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ExportIntegrityError("efficiency artifact exceeds byte limit")
    return raw


def inspect_efficiency_bundle(directory: Path) -> InspectedEfficiencyBundle:
    if not stat.S_ISDIR(_entry_mode(directory)):
        raise ExportIntegrityError("efficiency bundle must be an ordinary directory")
    paths: list[str] = []
    # Flat and bounded: never descend into caller-selected paths or subdirectories.
    with os.scandir(directory) as entries:
        for directory_entry in entries:
            path = directory / directory_entry.name
            if (
                len(paths) == 5
                or path.name not in {INDEX_PATH, *_FILENAMES}
                or not stat.S_ISREG(_entry_mode(path))
            ):
                raise ExportIntegrityError("efficiency bundle has an unknown or nonregular entry")
            paths.append(path.name)
    if INDEX_PATH not in paths:
        raise ExportIntegrityError("efficiency index is missing")
    raw_index = _read_bounded(directory / INDEX_PATH, MAX_INDEX_BYTES)
    index = load_efficiency_index(raw_index)
    if set(paths) != {INDEX_PATH, *(entry.path for entry in index.results)}:
        raise ExportIntegrityError("efficiency bundle differs from exact index inventory")
    content = {INDEX_PATH: raw_index}
    reports = []
    for entry in index.results:
        raw = _read_bounded(directory / entry.path, MAX_ARTIFACT_BYTES)
        if len(raw) != entry.byte_length or sha256(raw).hexdigest() != entry.bytes_sha256:
            raise ExportIntegrityError("efficiency report differs from retained bytes")
        report = load_paired_analysis(raw)
        if report.input.metric.metric_id != entry.metric_id or (
            report.input.suite_id,
            report.input.batch_id,
        ) != (index.source.suite_id, index.source.batch_id):
            raise ExportIntegrityError("efficiency report identity differs from index")
        content[entry.path] = raw
        reports.append(report)
    return InspectedEfficiencyBundle(index, tuple(reports), tuple(sorted(content.items())))


def _selection(metrics: tuple[EfficiencyMetric, ...]) -> tuple[EfficiencyMetric, ...]:
    if (
        not isinstance(metrics, tuple)
        or not 1 <= len(metrics) <= 4
        or any(type(metric) is not str or metric not in _METRICS for metric in metrics)
        or len(set(metrics)) != len(metrics)
    ):
        raise ValueError("select one to four unique supported efficiency metrics")
    return tuple(sorted(metrics))


def _source_reference(source: _EfficiencySource) -> EfficiencySourceReference:
    manifest = source.checked.manifest
    return EfficiencySourceReference(
        schema_id="export_manifest",
        schema_version="4.0.0",
        export_id=manifest.export_id,
        suite_id=manifest.suite_id,
        batch_id=manifest.batch_id,
        manifest_bytes_sha256=sha256(source.checked.content["manifest.json"]).hexdigest(),
    )


def _derive_files(
    source: _EfficiencySource, metrics: tuple[EfficiencyMetric, ...]
) -> dict[str, bytes]:
    files = {}
    references = []
    for metric in metrics:
        report = analyze_paired_dev(_project_efficiency(source, metric))
        raw = serialize_paired_analysis(report).encode("utf-8")
        path = f"{metric}.json"
        files[path] = raw
        references.append(
            EfficiencyResultReference(
                metric_id=metric,
                path=path,
                schema_id="dev_base_paired_analysis",
                schema_version="1.0.0",
                byte_length=len(raw),
                bytes_sha256=sha256(raw).hexdigest(),
            )
        )
    index = EfficiencyIndex(
        schema_id="dev_efficiency_index",
        schema_version="1.0.0",
        purpose="development_efficiency_lineage_only",
        derivation_version="common-efficiency-input-r1",
        source=_source_reference(source),
        results=tuple(references),
        publication_offline_assessments=source.checked.offline_assessments,
    )
    files[INDEX_PATH] = typed_bytes(index)
    load_efficiency_index(files[INDEX_PATH])
    return files


def _separate(directory: Path, source_directory: Path) -> None:
    destination, source = directory.resolve(), source_directory.resolve()
    if destination == source or destination in source.parents or source in destination.parents:
        raise ValueError("efficiency destination must be separate from the source archive")


async def verify_efficiency_bundle(
    directory: Path,
    *,
    source_directory: Path,
    expected_plan: FrozenCommonPlan,
    environment: CommonAttemptEnvironment,
) -> VerifiedEfficiencyBundle:
    _separate(directory, source_directory)
    inspected = inspect_efficiency_bundle(directory)
    source = await _verified_efficiency_source(source_directory, expected_plan, environment)
    metrics = tuple(entry.metric_id for entry in inspected.index.results)
    expected = _derive_files(source, metrics)
    if dict(inspected.content) != expected:
        raise ExportIntegrityError(
            "efficiency lineage or analysis differs from freshly verified source"
        )
    return VerifiedEfficiencyBundle(inspected, source.checked.offline_assessments)


async def write_efficiency_bundle(
    directory: Path,
    *,
    source_directory: Path,
    expected_plan: FrozenCommonPlan,
    environment: CommonAttemptEnvironment,
    metrics: tuple[EfficiencyMetric, ...],
) -> VerifiedEfficiencyBundle:
    selected = _selection(metrics)
    _separate(directory, source_directory)
    if directory.exists() or directory.is_symlink():
        _entry_mode(directory)
    _require_empty_target(directory)
    source = await _verified_efficiency_source(source_directory, expected_plan, environment)
    files = _derive_files(source, selected)

    async def inspect_staging(path: Path) -> VerifiedEfficiencyBundle:
        inspected = inspect_efficiency_bundle(path)
        if dict(inspected.content) != files:
            raise ExportIntegrityError("efficiency staging bytes differ from verified derivation")
        return VerifiedEfficiencyBundle(inspected, source.checked.offline_assessments)

    return await publish_inspected_files(directory, files, inspect_staging)
