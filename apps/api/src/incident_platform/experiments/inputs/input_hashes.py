"""Check hashes and replay time against planned inputs."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final, cast

from pydantic import JsonValue, ValidationError

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import JsonEncodingError, write_stable_json
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    JSON_ENCODING_FAILED,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import find_json_value_problem
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.evidence_run_records import (
    EVENT_SEQUENCE_HASH_RULE,
    EVIDENCE_RUN_SETTINGS_HASH_RULE,
    EVIDENCE_RUN_SETTINGS_KIND,
    EVIDENCE_SHARED_SETTINGS_HASH_RULE,
    ComputedIdentity,
    EvidenceRunSettings,
    ReplayFactor,
    RunHashInput,
    SavedHashIdentity,
    parse_evidence_run_settings,
)
from incident_platform.experiments.inputs.hash_fields import (
    select_comparison_fields,
    select_saved_run_fields,
)
from incident_platform.experiments.storage.paired_records import RawAndStateRunSettings
from incident_platform.experiments.storage.run_records import SCENARIO_FACTOR_MISMATCH
from incident_platform.scenario.loader import parse_scenario
from incident_platform.scenario.model import SCENARIO_SCHEMA_ID, ScenarioDefinition
from incident_platform.scenario.scheduler import REPLAY_TIMESTAMP_OUT_OF_RANGE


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
    comparison_inputs_hash: ComputedIdentity
    replay_origin: str


RUN_INPUT_IDENTITY_MISMATCH: Final = "IDENTITY_MISMATCH"


def _reject(code: str, loc: tuple[str | int, ...], message: str) -> ExperimentIdentityError:
    return ExperimentIdentityError((ContractViolation(code, loc, message),))


def _copy_checked_scenario(scenario: ScenarioDefinition) -> ScenarioDefinition:
    return parse_scenario(copy_model_fields(scenario, SCENARIO_SCHEMA_ID, ScenarioDefinition))


def _copy_checked_config(config: EvidenceRunSettings) -> EvidenceRunSettings:
    return parse_evidence_run_settings(
        copy_model_fields(config, EVIDENCE_RUN_SETTINGS_KIND, EvidenceRunSettings)
    )


def check_and_encode_hash_input(hash_input: object) -> bytes:
    if find_json_value_problem(hash_input) is not None:
        raise _reject(INVALID_JSON_VALUE, (), "the hash input is outside the JSON limits")
    try:
        return write_stable_json(hash_input)
    except JsonEncodingError as exc:
        raise _reject(
            JSON_ENCODING_FAILED, (), "Could not write the input for the hash as stable JSON."
        ) from exc


def make_saved_run_hash(hash_input: bytes, input_rule: RunHashInput) -> ComputedIdentity:
    return ComputedIdentity(
        status="computed",
        value=hash_bytes(hash_input),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
        hash_fields=input_rule,
    )


def _encode_event_hash_input(scenario: ScenarioDefinition) -> bytes:
    events: list[JsonValue] = []
    for event in scenario.events:
        evidence = event.evidence_input.model_dump(mode="json", exclude_unset=True)
        # Sort this set of entity references. Keep the order in the payload and processing steps.
        evidence["entity_refs"] = sorted(event.evidence_input.entity_refs, key=write_stable_json)
        events.append(
            {
                "event_type": event.event_type,
                "received_offset_ms": event.received_offset_ms,
                "evidence_input": evidence,
            }
        )
    return check_and_encode_hash_input(
        {
            "hash_fields": EVENT_SEQUENCE_HASH_RULE,
            "scenario_schema_id": scenario.schema_id,
            "events": events,
        }
    )


def encode_planned_events(scenario: ScenarioDefinition) -> bytes:
    """Complete validated planned stream, including all repeated deliveries."""
    return _encode_event_hash_input(_copy_checked_scenario(scenario))


def hash_event_sequence(scenario: ScenarioDefinition) -> ComputedIdentity:
    return make_saved_run_hash(encode_planned_events(scenario), EVENT_SEQUENCE_HASH_RULE)


def input_mismatch_note(field: str | int) -> str:
    field_name = field.rsplit(".", 1)[-1] if isinstance(field, str) else ""
    return {
        "event_sequence_identity": "The case events do not match the saved events.",
        "config_hash": "The run settings do not match the saved settings.",
        "comparison_inputs_hash": "The settings used to compare runs do not match the saved settings.",
    }.get(field_name, "The run input does not match the saved input.")


def _require_identity(
    claimed: SavedHashIdentity, expected: ComputedIdentity, loc: tuple[str | int, ...]
) -> None:
    if not isinstance(claimed, ComputedIdentity):
        raise _reject("IDENTITY_UNAVAILABLE", loc, "an unavailable identity cannot be verified")
    if claimed != expected:
        raise _reject(RUN_INPUT_IDENTITY_MISMATCH, loc, input_mismatch_note(loc[-1]))


def _linked_inputs(
    config: EvidenceRunSettings, scenario: ScenarioDefinition
) -> tuple[EvidenceRunSettings, ScenarioDefinition, ComputedIdentity]:
    checked_config = _copy_checked_config(config)
    checked_scenario = _copy_checked_scenario(scenario)
    for field in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(checked_config.scenario, field) != getattr(checked_scenario, field):
            raise _reject(
                SCENARIO_FACTOR_MISMATCH,
                ("scenario", field),
                "config scenario factor differs from the saved source",
            )
    expected = make_saved_run_hash(_encode_event_hash_input(checked_scenario), EVENT_SEQUENCE_HASH_RULE)
    _require_identity(
        checked_config.scenario.event_sequence_identity,
        expected,
        ("scenario", "event_sequence_identity"),
    )
    return checked_config, checked_scenario, expected


def encode_saved_run_hash_input(config: EvidenceRunSettings | RawAndStateRunSettings) -> bytes:
    config_data = config.model_dump(mode="json", exclude_unset=True)
    return check_and_encode_hash_input(select_saved_run_fields(config_data))


def encode_saved_comparison_fields(config: EvidenceRunSettings | RawAndStateRunSettings) -> bytes:
    config_data = config.model_dump(mode="json", exclude_unset=True)
    common = cast(dict[str, JsonValue], config_data["common_factors"])
    return check_and_encode_hash_input(
        select_comparison_fields(common, config_data["scenario"], config.randomness.seed_policy)
    )


def encode_checked_run_settings(
    config: EvidenceRunSettings, scenario: ScenarioDefinition
) -> bytes:
    checked_config, _, _ = _linked_inputs(config, scenario)
    return encode_saved_run_hash_input(checked_config)


def hash_experiment_config(
    config: EvidenceRunSettings, scenario: ScenarioDefinition
) -> ComputedIdentity:
    return make_saved_run_hash(
        encode_checked_run_settings(config, scenario), EVIDENCE_RUN_SETTINGS_HASH_RULE
    )


def encode_checked_comparison_fields(
    config: EvidenceRunSettings, scenario: ScenarioDefinition
) -> bytes:
    checked_config, _, _ = _linked_inputs(config, scenario)
    return encode_saved_comparison_fields(checked_config)


def hash_comparison_factors(
    config: EvidenceRunSettings, scenario: ScenarioDefinition
) -> ComputedIdentity:
    return make_saved_run_hash(encode_checked_comparison_fields(config, scenario), EVIDENCE_SHARED_SETTINGS_HASH_RULE)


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
            REPLAY_TIMESTAMP_OUT_OF_RANGE,
            ("replay_origin",),
            "origin is not a representable UTC instant",
        ) from exc
    recorded = datetime.fromisoformat(factor.replay_origin)
    if actual_utc != recorded:
        raise _reject(
            "REPLAY_ORIGIN_MISMATCH",
            ("replay_origin",),
            "replay environment differs from the checked origin",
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
                    REPLAY_TIMESTAMP_OUT_OF_RANGE,
                    loc,
                    "planned offset is not representable at the checked origin",
                ) from exc


def verify_replay_origin(
    factor: ReplayFactor, scenario: ScenarioDefinition, actual_origin: object
) -> str:
    """Check the explicit environment origin and every planned timestamp without I/O."""
    validated_factor = _copy_checked_replay_factor(factor)
    return _verify_origin(validated_factor, _copy_checked_scenario(scenario), actual_origin)


def _copy_checked_replay_factor(factor: ReplayFactor) -> ReplayFactor:
    try:
        return ReplayFactor.model_validate(
            copy_model_fields(factor, "experiment_config", ReplayFactor)
        )
    except ValidationError as exc:
        raise ExperimentIdentityError(tuple(violations_from_pydantic(exc))) from exc


def validate_planned_replay_timestamps(factor: ReplayFactor, scenario: ScenarioDefinition) -> str:
    """Validate checked inputs only; no actual runtime environment is supplied/verified."""
    checked_factor = _copy_checked_replay_factor(factor)
    checked_scenario = _copy_checked_scenario(scenario)
    _validate_offsets(datetime.fromisoformat(checked_factor.replay_origin), checked_scenario)
    return checked_factor.replay_origin


def verify_experiment_identities(
    config: EvidenceRunSettings, scenario: ScenarioDefinition, *, replay_origin: object
) -> VerifiedExperimentIdentities:
    """Recompute all three claims, resolve their source links and verify the origin."""
    checked_config, checked_scenario, event_identity = _linked_inputs(config, scenario)
    config_identity = make_saved_run_hash(encode_saved_run_hash_input(checked_config), EVIDENCE_RUN_SETTINGS_HASH_RULE)
    comparison_identity = make_saved_run_hash(encode_saved_comparison_fields(checked_config), EVIDENCE_SHARED_SETTINGS_HASH_RULE)
    _require_identity(checked_config.config_hash, config_identity, ("config_hash",))
    _require_identity(
        checked_config.comparison_inputs_hash, comparison_identity, ("comparison_inputs_hash",)
    )
    origin = _verify_origin(checked_config.common_factors.replay, checked_scenario, replay_origin)
    return VerifiedExperimentIdentities(event_identity, config_identity, comparison_identity, origin)
