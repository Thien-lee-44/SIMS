"""Read-only B3 v6 / original-owner B4 v7 attempt identity preflight (#128).

Do not coerce a B4 run into RunRecordV6 or emit reportable paired metrics.
Failures, cancellation and unresolved attempts are observations, not common
factor drift. Real run inputs, gold and metric approval remain #131/#135.
"""

from dataclasses import dataclass
from typing import Literal

from incident_platform.experiments.b4_comparability import (
    inspect_b3_b4_comparability,
)
from incident_platform.experiments.b4_native_records import B4NativeConfigV7, B4NativeRunV7
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_run_record import RunRecordV6


@dataclass(frozen=True)
class B3B4RunPreflight:
    status: Literal["inputs_aligned", "not_comparable", "missing_attempt"]
    mismatched_fields: tuple[str, ...]
    missing_configurations: tuple[Literal["B3", "B4"], ...]
    b3_execution_status: str | None
    b4_workflow_disposition: str | None
    publication_status: Literal["unverified"] = "unverified"


def inspect_b3_b4_run_pair(
    b3_config: ExperimentConfigV6,
    b4_config: B4NativeConfigV7,
    *,
    b3_run: RunRecordV6 | None,
    b4_run: B4NativeRunV7 | None,
) -> B3B4RunPreflight:
    """Check frozen values and actual run identity; never score or discard failures.

    An aligned result says only that *recorded* configuration factors and B3
    attempt metadata match. It does not prove effective B4 input delivery,
    trusted terminal trace, accepted DEV gold or empirical comparability.
    """
    b3 = ExperimentConfigV6.model_validate(b3_config)
    b4 = B4NativeConfigV7.model_validate(b4_config)
    preflight = inspect_b3_b4_comparability(b3, b4)
    mismatches = set(preflight.mismatched_factors)
    missing: list[Literal["B3", "B4"]] = []
    b3_status: str | None = None
    b4_status: str | None = None
    checked_b3: RunRecordV6 | None = None
    checked_b4: B4NativeRunV7 | None = None

    if b3_run is None:
        missing.append("B3")
    else:
        checked_b3 = RunRecordV6.model_validate(b3_run)
        b3_status = checked_b3.execution_status
        expected = {
            "configuration": b3.configuration,
            "config_id": b3.config_id,
            "config_hash": b3.config_hash,
            "shared_factors_fingerprint": b3.shared_factors_fingerprint,
            "suite_id": b3.suite_id,
            "batch_id": b3.batch_id,
            "repetition_index": b3.repetition_index,
            "scenario_id": b3.scenario.scenario_id,
            "scenario_version": b3.scenario.scenario_version,
            "scenario_instance_id": b3.scenario.scenario_instance_id,
            "evidence_variant": b3.scenario.evidence_variant,
            "seed": b3.randomness.requested_seed,
        }
        for field, value in expected.items():
            if getattr(checked_b3, field) != value:
                mismatches.add(f"b3_run.{field}")

    if b4_run is None:
        missing.append("B4")
    else:
        checked_b4 = B4NativeRunV7.model_validate(b4_run)
        b4_status = checked_b4.workflow_disposition
        if checked_b4.configuration != "B4":
            mismatches.add("b4_run.configuration")
        if checked_b4.config_id != b4.config_id:
            mismatches.add("b4_run.config_id")
        if checked_b4.config_hash != b4.config_hash:
            mismatches.add("b4_run.config_hash")

    if (checked_b3 is not None and checked_b4 is not None
        and checked_b3.run_id == checked_b4.run_id):
        mismatches.add("run_id_not_independent")

    return B3B4RunPreflight(
        status=(
            "not_comparable" if mismatches else
            "missing_attempt" if missing else "inputs_aligned"
        ),
        mismatched_fields=tuple(sorted(mismatches)),
        missing_configurations=tuple(missing),
        b3_execution_status=b3_status,
        b4_workflow_disposition=b4_status,
    )
