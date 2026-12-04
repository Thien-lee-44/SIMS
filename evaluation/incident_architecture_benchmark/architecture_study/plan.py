"""Check the matched study plan and retain the exact source bytes approved for dispatch."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from .budget import (
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_PLAN_COST,
    PICO_USD,
    STUDY_COST_LIMIT,
    TOTAL_EPISODES,
)
from .inputs import STAGE_COUNT, Data, read_source
from .json_io import loads
from .provider import MODEL, STANDARD_SERVICE_TIER
from .workflow import REASONING_EFFORT, Arm

DEVELOPMENT_CASES = 24
HOLDOUT_CASES = 48
DEVELOPMENT_REPETITIONS = frozenset({1})
HOLDOUT_REPETITIONS = frozenset({1, 2})
WORKER_COUNT = 1


class Split(StrEnum):
    DEVELOPMENT = "development"
    HOLDOUT = "holdout"


type Text = Annotated[StrictStr, Field(min_length=1)]
type FileDigest = Annotated[StrictStr, Field(pattern=r"^[a-f0-9]{64}$")]


class Episode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    episode_id: Annotated[StrictStr, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
    arm: Arm
    base_id: Text
    case_id: Text
    case_key: Text
    repetition_index: StrictInt
    split: Split
    input_file: Text
    input_id: Text


class PlanFields(BaseModel):
    """Validate the working fields while allowing additional descriptive plan metadata."""

    episodes: tuple[Episode, ...]
    file_hashes: dict[Text, FileDigest]
    prior_exposure_pico_usd: Annotated[StrictInt, Field(ge=0)]
    prior_record_file: Text | None = None
    calls_per_episode: StrictInt
    model: StrictStr
    service_tier: StrictStr
    reasoning_effort: StrictStr
    max_input_tokens: StrictInt
    max_output_tokens: StrictInt
    hard_cap_usd: StrictInt
    concurrent_workers: StrictInt


@dataclass(frozen=True)
class CheckedPlan:
    episodes: tuple[Episode, ...]
    file_hashes: Mapping[str, str]
    source_bytes: Mapping[str, bytes]
    prior_exposure_pico_usd: int
    prior_record: Data | None
    sha256: str

    def source_for(self, episode: Episode) -> Data:
        return read_source(self.source_bytes[episode.input_file])


def check_matrix(episodes: tuple[Episode, ...]) -> None:
    if len(episodes) != TOTAL_EPISODES or len(
        {row.episode_id for row in episodes}
    ) != len(episodes):
        raise ValueError("Plan needs the full episode count and distinct episode IDs")
    by_key: dict[str, list[Episode]] = defaultdict(list)
    for row in episodes:
        by_key[row.case_key].append(row)

    case_repetitions: dict[str, set[int]] = defaultdict(set)
    case_sources: dict[str, tuple[Split, str, str, str]] = {}
    for group in by_key.values():
        row = group[0]
        if len(group) != len(Arm) or {item.arm for item in group} != set(Arm):
            raise ValueError("Each matched key needs exactly one episode per workflow")
        case_source = (row.split, row.base_id, row.input_id, row.input_file)
        for partner in group:
            if (
                partner.split,
                partner.base_id,
                partner.input_id,
                partner.input_file,
            ) != case_source or (partner.case_id, partner.repetition_index) != (
                row.case_id,
                row.repetition_index,
            ):
                raise ValueError(
                    "Matched episodes differ in case, split, repetition or input"
                )
        if case_sources.setdefault(row.case_id, case_source) != case_source:
            raise ValueError("A repeated case changed source or split")
        repetitions = case_repetitions[row.case_id]
        if row.repetition_index in repetitions:
            raise ValueError("Case repetition appears in more than one matched key")
        repetitions.add(row.repetition_index)

    if len({source[2] for source in case_sources.values()}) != len(case_sources):
        raise ValueError("Distinct cases must have distinct source input IDs")
    for split, count, required_repetitions in (
        (Split.DEVELOPMENT, DEVELOPMENT_CASES, DEVELOPMENT_REPETITIONS),
        (Split.HOLDOUT, HOLDOUT_CASES, HOLDOUT_REPETITIONS),
    ):
        cases = [
            case_id for case_id, source in case_sources.items() if source[0] == split
        ]
        if len(cases) != count or any(
            case_repetitions[case_id] != required_repetitions for case_id in cases
        ):
            raise ValueError(
                f"Incorrect case or repetition count for the {split} split"
            )


def check_settings(plan: PlanFields) -> None:
    if (
        plan.calls_per_episode != STAGE_COUNT
        or plan.model != MODEL
        or plan.service_tier != STANDARD_SERVICE_TIER
        or plan.reasoning_effort != REASONING_EFFORT
        or plan.max_input_tokens != MAX_INPUT_TOKENS
        or plan.max_output_tokens != MAX_OUTPUT_TOKENS
        or plan.hard_cap_usd * PICO_USD != STUDY_COST_LIMIT
        or plan.concurrent_workers != WORKER_COUNT
    ):
        raise ValueError("Plan settings differ from the runner settings")
    if MAX_PLAN_COST + plan.prior_exposure_pico_usd > STUDY_COST_LIMIT:
        raise ValueError("Whole plan exceeds the spending limit")
    if plan.prior_exposure_pico_usd and plan.prior_record_file is None:
        raise ValueError("Nonzero prior exposure needs a checksummed prior record")


def read_checked_files(
    root: Path, plan: PlanFields, required: set[str]
) -> dict[str, bytes]:
    if not required.issubset(plan.file_hashes):
        raise ValueError(
            "Every input and referenced prior record needs an approved checksum"
        )
    source_bytes: dict[str, bytes] = {}
    for name, expected in plan.file_hashes.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != name
        ):
            raise ValueError("Plan paths must be relative to the study folder")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(
                "Plan file is outside the study folder or is not a regular file"
            )
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Plan file changed: {name}")
        if name in required:
            source_bytes[name] = data
    return source_bytes


def verify_plan(root: Path, expected_sha256: str | None = None) -> CheckedPlan:
    root = root.resolve(strict=True)
    plan_bytes = (root / "plan.json").read_bytes()
    sha256 = hashlib.sha256(plan_bytes).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError("Plan checksum differs from launch authorization")
    plan = PlanFields.model_validate(loads(plan_bytes.decode("utf-8")))
    check_settings(plan)
    check_matrix(plan.episodes)

    required = {episode.input_file for episode in plan.episodes}
    if plan.prior_record_file is not None:
        required.add(plan.prior_record_file)
    source_bytes = read_checked_files(root, plan, required)
    prior: Data | None = None
    if plan.prior_record_file is not None:
        value = loads(source_bytes.pop(plan.prior_record_file).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Prior exposure record must be an object")
        prior = dict(value)
        amount = prior.get("total_exposure_pico_usd")
        if type(amount) is not int or amount != plan.prior_exposure_pico_usd:
            raise ValueError("Prior exposure differs from the approved plan")
    identities = {
        name: read_source(data)["input_id"] for name, data in source_bytes.items()
    }
    if any(identities.get(row.input_file) != row.input_id for row in plan.episodes):
        raise ValueError("Source input ID differs from its episode")
    return CheckedPlan(
        plan.episodes,
        MappingProxyType(plan.file_hashes),
        MappingProxyType(source_bytes),
        plan.prior_exposure_pico_usd,
        prior,
        sha256,
    )
