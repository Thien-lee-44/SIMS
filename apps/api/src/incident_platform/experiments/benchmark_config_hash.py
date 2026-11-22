"""Exact identities for the shared original-verifier benchmark family."""

from typing import Literal

from incident_platform.experiments.records import Sha256Hex
from incident_platform.output.full_model import FullRecord


class ConfigHashV6(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["experiment-config-r6"]


class SharedHashV6(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["shared-factors-r5"]
