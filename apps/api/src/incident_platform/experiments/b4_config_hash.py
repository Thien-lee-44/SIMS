"""Exact B4 config7 hash identity; distinct from released config6."""

from typing import Literal

from incident_platform.experiments.records import Sha256Hex
from incident_platform.output.full_model import FullRecord


class B4ConfigHashV7(FullRecord):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["b4-native-effective-r1"]
