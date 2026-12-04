"""Hash records used by the run and trace readers."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from incident_platform.contracts.artifact_references import JsonFormat, Sha256Algorithm
from incident_platform.experiments.storage.run_records import Sha256Hex
from incident_platform.output.full_model import FullRecord

BENCHMARK_RUN_HASH_RULE: Final = "benchmark-run-settings"
BENCHMARK_SHARED_HASH_RULE: Final = "benchmark-comparison-settings"
FIVE_ROLE_RUN_HASH_RULE: Final = "five-role-run-settings"
FIVE_ROLE_SHARED_HASH_RULE: Final = "five-role-comparison-settings"
COMPARISON_RUN_HASH_RULE: Final = "comparison-run-settings"
COMPARISON_SHARED_HASH_RULE: Final = "case-comparison-settings"
TOOL_RUN_HASH_RULE: Final = "source-tool-run-settings"
TOOL_RUN_SHARED_HASH_RULE: Final = "source-tool-comparison-settings"


class BenchmarkConfigHash(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["benchmark-run-settings"]


class BenchmarkSharedSettingsHash(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["benchmark-comparison-settings"]


class FiveRoleConfigHash(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["five-role-run-settings"]


class FiveRoleSharedSettingsHash(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["five-role-comparison-settings"]


class RunConfigHash(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["comparison-run-settings"]


class RunSharedSettingsHash(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["case-comparison-settings"]


class ToolRunConfigHash(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["source-tool-run-settings"]


class ToolRunSharedSettingsHash(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["source-tool-comparison-settings"]
