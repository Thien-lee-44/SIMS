"""Pure planned-input identities and explicit replay-origin verification (ADR 0010).

No ingestion, provider, archive I/O or clock is invoked. Parsed v2 identities are
claims; verify_experiment_identities recomputes them before returning verified values.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import cast

import rfc8785
from pydantic import JsonValue, ValidationError

from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import find_json_value_problem
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.paired_records import ExperimentConfigV3
from incident_platform.experiments.pilot_records import (
    EVENT_SEQUENCE_PROJECTION_ID,
    EXPERIMENT_CANONICALIZATION_ID,
    EXPERIMENT_CONFIG_PROJECTION_ID,
    EXPERIMENT_HASH_ALGORITHM,
    SHARED_FACTORS_PROJECTION_ID,
    ComputedIdentity,
    DerivedIdentityV2,
    ExperimentConfigV2,
    ProjectionId,
    ReplayFactor,
    parse_experiment_config_v2,
)
from incident_platform.experiments.records import EXPERIMENT_CONFIG_SCHEMA_ID
from incident_platform.scenario.loader import parse_scenario
from incident_platform.scenario.model import SCENARIO_SCHEMA_ID, ScenarioDefinition


class ExperimentIdentityError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        self.violations = violations
        super().__init__(", ".join(item.code for item in violations))

    def to_dict(self) -> dict[str, object]:
        return {"violations": [item.to_dict() for item in self.violations]}


@dataclass(frozen=True)
class VerifiedExperimentIdentities:
    """Recomputed values, distinct from a reader's untrusted digest claims.

    This verifies input integrity only. Factor availability, paired-run comparisons,
    archive completeness and actual delivery success have separate #95 gates.
    """

    event_sequence_identity: ComputedIdentity
    config_hash: ComputedIdentity
    shared_factors_fingerprint: ComputedIdentity
    replay_origin: str


def _reject(code: str, loc: tuple[str | int, ...], message: str) -> ExperimentIdentityError:
    return ExperimentIdentityError((ContractViolation(code, loc, message),))


def _scenario_snapshot(scenario: ScenarioDefinition) -> ScenarioDefinition:
    return parse_scenario(detached_model(scenario, SCENARIO_SCHEMA_ID, ScenarioDefinition))


def _config_snapshot(config: ExperimentConfigV2) -> ExperimentConfigV2:
    return parse_experiment_config_v2(
        detached_model(config, EXPERIMENT_CONFIG_SCHEMA_ID, ExperimentConfigV2)
    )


def _canonical(projection: dict[str, JsonValue]) -> bytes:
    if find_json_value_problem(projection) is not None:
        raise _reject("INVALID_JSON_VALUE", (), "projection violates PLAN-04 JSON limits")
    try:
        return rfc8785.dumps(projection)
    except rfc8785.CanonicalizationError as exc:
        raise _reject(
            "CANONICALIZATION_FAILED", (), "validated projection cannot be serialized with JCS"
        ) from exc


def _hash(canonical: bytes, projection_id: ProjectionId) -> ComputedIdentity:
    return ComputedIdentity(
        status="computed",
        value=sha256(canonical).hexdigest(),
        hash_algorithm=EXPERIMENT_HASH_ALGORITHM,
        canonicalization_id=EXPERIMENT_CANONICALIZATION_ID,
        projection_id=projection_id,
    )


def _event_bytes(scenario: ScenarioDefinition) -> bytes:
    events: list[JsonValue] = []
    for event in scenario.events:
        evidence = event.evidence_input.model_dump(mode="json", exclude_unset=True)
        # This exact schema path is a declared set. No nested payload or provenance
        # sequence is sorted, even if a field there happens to be named entity_refs.
        evidence["entity_refs"] = sorted(event.evidence_input.entity_refs, key=rfc8785.dumps)
        events.append(
            {
                "event_type": event.event_type,
                "received_offset_ms": event.received_offset_ms,
                "evidence_input": evidence,
            }
        )
    return _canonical(
        {
            "projection_id": EVENT_SEQUENCE_PROJECTION_ID,
            "scenario_schema_id": scenario.schema_id,
            "scenario_schema_version": scenario.schema_version,
            "events": events,
        }
    )


def canonical_event_sequence_bytes(scenario: ScenarioDefinition) -> bytes:
    """Complete validated planned stream, including all repeated deliveries."""
    return _event_bytes(_scenario_snapshot(scenario))


def hash_event_sequence(scenario: ScenarioDefinition) -> ComputedIdentity:
    return _hash(canonical_event_sequence_bytes(scenario), EVENT_SEQUENCE_PROJECTION_ID)


def _require_identity(
    claimed: DerivedIdentityV2, expected: ComputedIdentity, loc: tuple[str | int, ...]
) -> None:
    if not isinstance(claimed, ComputedIdentity):
        raise _reject("IDENTITY_UNAVAILABLE", loc, "an unavailable identity cannot be verified")
    if claimed != expected:
        raise _reject("IDENTITY_MISMATCH", loc, "identity differs from the validated source")


def _linked_inputs(
    config: ExperimentConfigV2, scenario: ScenarioDefinition
) -> tuple[ExperimentConfigV2, ScenarioDefinition, ComputedIdentity]:
    checked_config = _config_snapshot(config)
    checked_scenario = _scenario_snapshot(scenario)
    for field in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"):
        if getattr(checked_config.scenario, field) != getattr(checked_scenario, field):
            raise _reject(
                "SCENARIO_FACTOR_MISMATCH",
                ("scenario", field),
                "config scenario factor differs from the retained source",
            )
    expected = _hash(_event_bytes(checked_scenario), EVENT_SEQUENCE_PROJECTION_ID)
    _require_identity(
        checked_config.scenario.event_sequence_identity,
        expected,
        ("scenario", "event_sequence_identity"),
    )
    return checked_config, checked_scenario, expected


def _config_bytes(config: ExperimentConfigV2 | ExperimentConfigV3) -> bytes:
    snapshot = config.model_dump(mode="json", exclude_unset=True)
    return _canonical(
        {
            field: snapshot[field]
            for field in (
                "common_factors",
                "scenario",
                "configuration",
                "configuration_specific",
                "randomness",
            )
        }
    )


def _shared_bytes(config: ExperimentConfigV2 | ExperimentConfigV3) -> bytes:
    snapshot = config.model_dump(mode="json", exclude_unset=True)
    common = cast(dict[str, JsonValue], snapshot["common_factors"])
    inference = cast(dict[str, JsonValue], common["inference"])
    # PLAN-04's logical randomness.policy is named seed_policy in the pilot wire
    # contract. Equality with optional duplicate storage was checked by the model.
    inference["seed_policy"] = config.randomness.seed_policy
    return _canonical({"common_factors": common, "scenario": snapshot["scenario"]})


def canonical_experiment_config_bytes(
    config: ExperimentConfigV2, scenario: ScenarioDefinition
) -> bytes:
    checked_config, _, _ = _linked_inputs(config, scenario)
    return _config_bytes(checked_config)


def hash_experiment_config(
    config: ExperimentConfigV2, scenario: ScenarioDefinition
) -> ComputedIdentity:
    return _hash(
        canonical_experiment_config_bytes(config, scenario), EXPERIMENT_CONFIG_PROJECTION_ID
    )


def canonical_shared_factors_bytes(
    config: ExperimentConfigV2, scenario: ScenarioDefinition
) -> bytes:
    checked_config, _, _ = _linked_inputs(config, scenario)
    return _shared_bytes(checked_config)


def hash_shared_factors(
    config: ExperimentConfigV2, scenario: ScenarioDefinition
) -> ComputedIdentity:
    return _hash(canonical_shared_factors_bytes(config, scenario), SHARED_FACTORS_PROJECTION_ID)


def _verify_origin(
    factor: ReplayFactor, scenario: ScenarioDefinition, actual_origin: object
) -> str:
    if not isinstance(actual_origin, datetime):
        raise _reject("INVALID_REPLAY_ORIGIN", ("replay_origin",), "expected an aware datetime")
    try:
        if actual_origin.tzinfo is None or actual_origin.utcoffset() is None:
            raise _reject(
                "INVALID_REPLAY_ORIGIN", ("replay_origin",), "origin must have a timezone"
            )
        actual_utc = actual_origin.astimezone(UTC)
    except TypeError as exc:
        raise _reject(
            "INVALID_REPLAY_ORIGIN", ("replay_origin",), "origin has an invalid timezone"
        ) from exc
    except (ValueError, OverflowError) as exc:
        raise _reject(
            "TIMESTAMP_OUT_OF_RANGE",
            ("replay_origin",),
            "origin is not a representable UTC instant",
        ) from exc
    recorded = datetime.fromisoformat(factor.replay_origin)
    if actual_utc != recorded:
        raise _reject(
            "REPLAY_ORIGIN_MISMATCH",
            ("replay_origin",),
            "replay environment differs from the frozen origin",
        )
    _validate_offsets(recorded, scenario)
    return factor.replay_origin


def _validate_offsets(recorded: datetime, scenario: ScenarioDefinition) -> None:
    for index, event in enumerate(scenario.events):
        for offset, loc in (
            (
                event.evidence_input.observed_offset_ms,
                ("events", index, "evidence_input", "observed_offset_ms"),
            ),
            (event.received_offset_ms, ("events", index, "received_offset_ms")),
        ):
            try:
                recorded + timedelta(milliseconds=offset)
            except OverflowError as exc:
                raise _reject(
                    "TIMESTAMP_OUT_OF_RANGE",
                    loc,
                    "planned offset is not representable at the frozen origin",
                ) from exc


def verify_replay_origin(
    factor: ReplayFactor, scenario: ScenarioDefinition, actual_origin: object
) -> str:
    """Check the explicit environment origin and every planned timestamp without I/O."""
    validated_factor = _replay_factor_snapshot(factor)
    return _verify_origin(validated_factor, _scenario_snapshot(scenario), actual_origin)


def _replay_factor_snapshot(factor: ReplayFactor) -> ReplayFactor:
    try:
        return ReplayFactor.model_validate(
            detached_model(factor, "experiment_config", ReplayFactor)
        )
    except ValidationError as exc:
        raise ExperimentIdentityError(tuple(violations_from_pydantic(exc))) from exc


def validate_planned_replay_timestamps(factor: ReplayFactor, scenario: ScenarioDefinition) -> str:
    """Validate frozen inputs only; no actual runtime environment is supplied/verified."""
    checked_factor = _replay_factor_snapshot(factor)
    checked_scenario = _scenario_snapshot(scenario)
    _validate_offsets(datetime.fromisoformat(checked_factor.replay_origin), checked_scenario)
    return checked_factor.replay_origin


def verify_experiment_identities(
    config: ExperimentConfigV2, scenario: ScenarioDefinition, *, replay_origin: object
) -> VerifiedExperimentIdentities:
    """Recompute all three claims, resolve their source links and verify the origin."""
    checked_config, checked_scenario, event_identity = _linked_inputs(config, scenario)
    config_identity = _hash(_config_bytes(checked_config), EXPERIMENT_CONFIG_PROJECTION_ID)
    shared_identity = _hash(_shared_bytes(checked_config), SHARED_FACTORS_PROJECTION_ID)
    _require_identity(checked_config.config_hash, config_identity, ("config_hash",))
    _require_identity(
        checked_config.shared_factors_fingerprint, shared_identity, ("shared_factors_fingerprint",)
    )
    origin = _verify_origin(checked_config.common_factors.replay, checked_scenario, replay_origin)
    return VerifiedExperimentIdentities(event_identity, config_identity, shared_identity, origin)
