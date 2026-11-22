"""Explicit opt-in synthetic DEV selections; never an implicit latest release."""

from types import MappingProxyType

from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    ValidatedCatalog,
    select_catalog_release,
)

DEV2_R2 = (
    ("fire-smoke-room-01", "r2"),
    ("equipment-ahu-fan-fault-01", "r2"),
)
DEV8_ADDITIONS_R1 = (
    ("fire-panel-smoke-01", "r1"),
    ("fire-corridor-smoke-01", "r1"),
    ("fire-multiarea-smoke-01", "r1"),
    ("equipment-ups-power-01", "r1"),
    ("equipment-cooling-degradation-01", "r1"),
    ("equipment-coupled-power-cooling-01", "r1"),
)
DEVELOPMENT_RELEASES = MappingProxyType(
    {
        "dev2-r2": DEV2_R2,
        "dev8-r1": DEV2_R2 + DEV8_ADDITIONS_R1,
    }
)


def select_development_release(catalog: ValidatedCatalog, *, release_id: str) -> ValidatedCatalog:
    """Require a named DEV release and validate all selected split/schema boundaries.

    The full history was already validated by load_seed_catalog. Selection does not
    certify source content or gold, and cannot rewrite an existing caller's release.
    """
    if not isinstance(release_id, str) or release_id not in DEVELOPMENT_RELEASES:
        raise ReleaseSelectionError("UNKNOWN_DEVELOPMENT_RELEASE", {})
    selected = select_catalog_release(catalog, DEVELOPMENT_RELEASES[release_id])
    for seed in selected:
        if seed.base.split != "development" or seed.base.schema_version != "2.0.0":
            raise ReleaseSelectionError(
                "INVALID_DEVELOPMENT_RELEASE_SOURCE",
                {
                    "scenario_id": seed.base.scenario_id,
                    "scenario_version": seed.base.scenario_version,
                },
            )
    return selected
