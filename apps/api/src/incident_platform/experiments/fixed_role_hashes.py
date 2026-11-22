"""Exact identity shapes shared by config4 and its trace reference."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from incident_platform.experiments.records import Sha256Hex


class ConfigHashV4(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["experiment-config-r4"]


class SharedHashV4(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["shared-factors-r3"]
