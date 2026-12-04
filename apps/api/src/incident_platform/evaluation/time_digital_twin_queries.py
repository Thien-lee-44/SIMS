"""Check Digital Twin answers and time queries on a sample map."""

import argparse
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.digital_twin.query import get_map_identity, select_graph
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    LocationResult,
    MapIdentity,
)

P95_LIMIT_NS: Literal[500000000] = 500_000_000  # The Digital Twin query time target is 500 ms.
Digest = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
Positive = Annotated[StrictInt, Field(gt=0)]
Nanoseconds = Annotated[StrictInt, Field(ge=0)]
LoadValue = Annotated[StrictFloat, Field(ge=0, allow_inf_nan=False)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ExpectedSelection(_Record):
    entity_ids: tuple[StableId, ...]
    relation_ids: tuple[StableId, ...]
    resolution_status: Literal["resolved", "unresolved", "ambiguous", "stale"]
    issue_codes: tuple[StableId, ...]
    location: LocationResult

    @model_validator(mode="after")
    def _unique(self) -> Self:
        reject_duplicates(self.entity_ids)
        reject_duplicates(self.relation_ids)
        return self


class SampleQueryCase(_Record):
    case_id: StableId
    query: GraphQuery
    scope_complete: StrictBool
    hidden_entity_ids: tuple[StableId, ...]
    expected: ExpectedSelection


class SampleQuerySet(_Record):
    schema_id: Literal["digital_twin_questions"]
    question_set_id: StableId
    map_sha256: Digest
    review_status: Literal["waiting_for_review"]
    cases: Annotated[tuple[SampleQueryCase, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _identities(self) -> Self:
        reject_duplicates(tuple(case.case_id for case in self.cases))
        reject_duplicates(tuple(case.query.query_id for case in self.cases))
        return self


def load_sample_queries(raw: bytes) -> SampleQuerySet:
    value = strict_json_loads(raw)
    if not isinstance(value, dict):
        raise TypeError("artifact must be an object")
    return SampleQuerySet.model_validate(value)


class _SampleQueryScope:
    """Apply the permissions declared by the sample query."""

    def __init__(self, building_map: DigitalTwinMap, query_case: SampleQueryCase) -> None:
        hidden = set(query_case.hidden_entity_ids)
        self.scope = GraphScope(
            allowed_query=query_case.query,
            permitted_entity_ids=tuple(
                sorted(
                    (
                        {entity.entity_id for entity in building_map.entities}
                        | {query_case.query.target_entity_id}
                    )
                    - hidden
                )
            ),
            permitted_relation_ids=tuple(relation.relation_id for relation in building_map.relations),
            permitted_relation_types=query_case.query.relation_types,
            permitted_attribute_ids=query_case.query.selected_attribute_ids,
            scope_complete=query_case.scope_complete,
        )

    def scope_for(self, query: GraphQuery) -> GraphScope:
        return self.scope


def assert_expected(result: GraphSelection, expected: ExpectedSelection) -> None:
    observed = ExpectedSelection(
        entity_ids=tuple(sorted(entity.entity_id for entity in result.entities)),
        relation_ids=tuple(sorted(relation.relation_id for relation in result.relations)),
        resolution_status=result.resolution_status,
        issue_codes=tuple(sorted(issue.code for issue in result.issues)),
        location=result.location,
    )
    if observed != expected:
        raise ValueError(f"sample query result differs: {result.query.query_id}")


def check_sample_queries_against_map(map_bytes: bytes, sample_queries: SampleQuerySet) -> DigitalTwinMap:
    if hash_bytes(map_bytes) != sample_queries.map_sha256:
        raise ValueError("map bytes differ from the sample query set")
    building_map = load_dt_map_json(map_bytes)
    identity = get_map_identity(building_map)
    entities = {entity.entity_id for entity in building_map.entities}
    for query_case in sample_queries.cases:
        if query_case.query.map_ref != identity:
            raise ValueError("map identity differs from the sample query")
        if not set(query_case.hidden_entity_ids).issubset(entities):
            raise ValueError("sample query hides an unknown source entity")
        result = select_graph(
            building_map, query_case.query, scope_provider=_SampleQueryScope(building_map, query_case)
        )
        assert_expected(result, query_case.expected)
        if result.map_data_as_of != building_map.data_as_of or result.query != query_case.query:
            raise ValueError("sample query source details differ")
    return building_map


def nearest_rank_p95(samples: tuple[int, ...]) -> int:
    if not samples or any(type(value) is not int or value < 0 for value in samples):
        raise ValueError("latency samples must be nonnegative integer nanoseconds")
    return sorted(samples)[((95 * len(samples) + 99) // 100) - 1]


class QueryTiming(_Record):
    case_id: StableId
    kind: Literal["location", "parents", "dependencies", "relations"]
    samples_ns: Annotated[tuple[Nanoseconds, ...], Field(min_length=1)]
    p95_ns: Nanoseconds
    below_limit: StrictBool

    @model_validator(mode="after")
    def _check_measured_time(self) -> Self:
        if self.p95_ns != nearest_rank_p95(self.samples_ns):
            raise ValueError("p95 must be the nearest-rank sample")
        if self.below_limit != (self.p95_ns < P95_LIMIT_NS):
            raise ValueError("threshold result differs from measured p95")
        return self


class QueryTimingReport(_Record):
    schema_id: Literal["map_query_timings"]
    measurement_basis: Literal["perf_counter_ns"]
    scope: Literal["sample_map_queries"]
    map_sha256: Digest
    questions_sha256: Digest
    map_ref: MapIdentity
    map_data_as_of: UtcTimestamp
    question_set_id: StableId
    implementation_revision: StableId
    measured_at: UtcTimestamp
    python_version: StrictStr
    pydantic_version: StrictStr
    rfc8785_version: StrictStr
    platform: StrictStr
    logical_cpu_count: Positive | None
    cpu_quota: Literal["not_measured"]
    environment_notes: Literal["host_isolation_and_background_load_not_controlled"]
    load_average_after: tuple[LoadValue, LoadValue, LoadValue] | None
    clock: Literal["perf_counter_ns"]
    clock_implementation: StrictStr
    clock_resolution_seconds: Annotated[StrictFloat, Field(gt=0)]
    query_order: Literal["question_order"]
    quantile: Literal["nearest_rank_ceiling_0.95_n"]
    warmup_per_query: Positive
    samples_per_query: Positive
    limit_ns: Literal[500000000]
    timings: Annotated[tuple[QueryTiming, ...], Field(min_length=1)]
    below_limit: StrictBool

    @model_validator(mode="after")
    def _complete(self) -> Self:
        reject_duplicates(tuple(timing.case_id for timing in self.timings))
        if any(len(timing.samples_ns) != self.samples_per_query for timing in self.timings):
            raise ValueError("sample counts differ")
        if self.below_limit != all(timing.below_limit for timing in self.timings):
            raise ValueError("aggregate threshold result differs")
        return self


def load_query_timing_report(raw: bytes) -> QueryTimingReport:
    value = strict_json_loads(raw)
    if not isinstance(value, dict):
        raise TypeError("artifact must be an object")
    return QueryTimingReport.model_validate(value)


def _load_average() -> tuple[float, float, float] | None:
    if not hasattr(os, "getloadavg"):
        return None
    try:
        one_minute, five_minutes, fifteen_minutes = os.getloadavg()
        return float(one_minute), float(five_minutes), float(fifteen_minutes)
    except OSError:
        # Optional environment observation; absence must not fabricate zero load.
        return None


def time_sample_queries(
    map_bytes: bytes,
    sample_query_bytes: bytes,
    *,
    warmup: int,
    samples: int,
    implementation_revision: str,
) -> QueryTimingReport:
    if type(warmup) is not int or type(samples) is not int or min(warmup, samples) < 1:
        raise ValueError("warmup and samples must be positive integers")
    sample_queries = load_sample_queries(sample_query_bytes)
    building_map = check_sample_queries_against_map(map_bytes, sample_queries)
    timings = []
    for query_case in sample_queries.cases:
        provider = _SampleQueryScope(building_map, query_case)
        for _ in range(warmup):
            assert_expected(
                select_graph(building_map, query_case.query, scope_provider=provider), query_case.expected
            )
        durations = []
        for _ in range(samples):
            started = time.perf_counter_ns()
            result = select_graph(building_map, query_case.query, scope_provider=provider)
            durations.append(time.perf_counter_ns() - started)
            assert_expected(result, query_case.expected)
        p95 = nearest_rank_p95(tuple(durations))
        timings.append(
            QueryTiming(
                case_id=query_case.case_id,
                kind=query_case.query.kind,
                samples_ns=tuple(durations),
                p95_ns=p95,
                below_limit=p95 < P95_LIMIT_NS,
            )
        )
    return QueryTimingReport(
        schema_id="map_query_timings",
        measurement_basis="perf_counter_ns",
        scope="sample_map_queries",
        map_sha256=hash_bytes(map_bytes),
        questions_sha256=hash_bytes(sample_query_bytes),
        map_ref=get_map_identity(building_map),
        map_data_as_of=building_map.data_as_of,
        question_set_id=sample_queries.question_set_id,
        implementation_revision=implementation_revision,
        measured_at=datetime.now(UTC).isoformat(),
        python_version=platform.python_version(),
        pydantic_version=version("pydantic"),
        rfc8785_version=version("rfc8785"),
        platform=platform.platform(),
        logical_cpu_count=os.cpu_count(),
        cpu_quota="not_measured",
        environment_notes="host_isolation_and_background_load_not_controlled",
        load_average_after=_load_average(),
        clock="perf_counter_ns",
        clock_implementation=time.get_clock_info("perf_counter").implementation,
        clock_resolution_seconds=time.get_clock_info("perf_counter").resolution,
        query_order="question_order",
        quantile="nearest_rank_ceiling_0.95_n",
        warmup_per_query=warmup,
        samples_per_query=samples,
        limit_ns=P95_LIMIT_NS,
        timings=tuple(timings),
        below_limit=all(timing.below_limit for timing in timings),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_file", type=Path)
    parser.add_argument("sample_queries", type=Path)
    parser.add_argument("--implementation-revision", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    report = time_sample_queries(
        args.map_file.read_bytes(),
        args.sample_queries.read_bytes(),
        warmup=args.warmup,
        samples=args.samples,
        implementation_revision=args.implementation_revision,
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.below_limit else 1


if __name__ == "__main__":
    sys.exit(main())
