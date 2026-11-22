"""Exact output3 execution identities; earlier projections remain unchanged."""

from typing import Literal

from incident_platform.experiments.records import Sha256Hex
from incident_platform.output.full_model import FullRecord


class ConfigHashV5(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["experiment-config-r5"]


class SharedHashV5(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["shared-factors-r4"]
