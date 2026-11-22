"""Explicit configuration choices for the sealed local config6 runtime."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from incident_platform.contracts.fields import StableId
from incident_platform.experiments.local_common_profile import CASES, CaseSources, installed_sources

_id = TypeAdapter(StableId)
_available_cases = frozenset(scenario_id for scenario_id, _, _ in CASES)


@dataclass(frozen=True)
class LocalBenchmarkProfile:
    """Select an admitted subset of installed sources; never install new permissions."""

    profile_id: str
    scenario_ids: frozenset[str]

    def __post_init__(self) -> None:
        _id.validate_python(self.profile_id)
        if not isinstance(self.scenario_ids, frozenset):
            raise TypeError("local benchmark profile scope must be immutable")
        if not self.scenario_ids or not self.scenario_ids <= _available_cases:
            raise ValueError("local benchmark profile requires existing pinned scenarios")

    def sources(self, root: Path) -> tuple[CaseSources, ...]:
        return tuple(
            case for case in installed_sources(root) if case.scenario_id in self.scenario_ids
        )


DEFAULT_PROFILE = LocalBenchmarkProfile("local-explicit-common-native", _available_cases)
LOCAL_PROFILES = (
    DEFAULT_PROFILE,
    LocalBenchmarkProfile("local-explicit-fire-native", frozenset({"fire-smoke-room-01"})),
)


def index_profiles(profiles: Iterable[LocalBenchmarkProfile]) -> dict[str, LocalBenchmarkProfile]:
    """Index explicitly installed profiles without silent duplicate replacement."""
    indexed: dict[str, LocalBenchmarkProfile] = {}
    for profile in profiles:
        if profile.profile_id in indexed:
            raise ValueError("duplicate local benchmark profile id")
        indexed[profile.profile_id] = profile
    return indexed
