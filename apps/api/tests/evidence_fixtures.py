"""Reusable DATA-01C fixtures derived from the committed Scenario seed catalog.

These helpers deliberately stop at the EvidenceRecord contract boundary.  They are
not a DATA-02 ingestion adapter: delivery metadata remains on EvidenceSubmission
and VariantOracle remains test-only guidance.
"""

import copy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from incident_platform.contracts.strict_json import MAX_JSON_DEPTH
from incident_platform.evidence.payload import EVIDENCE_OBJECT_DOCUMENT_DEPTH
from incident_platform.scenario.catalog import load_seed_catalog, select_catalog_release
from incident_platform.scenario.model import EvidenceInput, EvidenceVariant, IncidentFamily
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import EvidenceSubmission, ReplayConfig, build_submissions
from incident_platform.scenario.variants import VariantOracle, generate_variant

SCENARIO_ROOT = Path(__file__).resolve().parents[3] / "scenarios"
FIXTURE_ORIGIN = datetime(2026, 10, 15, 10, 0, tzinfo=UTC)


@dataclass(frozen=True)
class EvidenceFixtureRun:
    """One generated Scenario condition and its EvidenceRecord-v2 test documents."""

    scenario_id: str
    incident_families: tuple[IncidentFamily, ...]
    condition: EvidenceVariant
    oracle: VariantOracle
    submissions: tuple[EvidenceSubmission, ...]
    documents: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class InvalidEvidenceFixture:
    """An intentionally invalid v2 document with its stable rejection codes."""

    name: str
    document: object
    expected_codes: tuple[str, ...]


def evidence_v2_document(submission: EvidenceSubmission) -> dict[str, object]:
    """Faithfully project one Scenario delivery to a test-only EvidenceRecord v2 document."""
    evidence = submission.evidence_input
    serialized = evidence.model_dump(mode="json", exclude_unset=True)
    document: dict[str, object] = {
        "schema_id": "evidence_record",
        "schema_version": "2.0.0",
        "evidence_id": evidence.evidence_id,
        "source_id": evidence.source_id,
        "modality": evidence.modality,
        "payload": serialized["payload"],
        "entity_refs": list(evidence.entity_refs),
        "observed_at": submission.observed_at,
        "received_at": submission.received_at,
        "raw_ref": evidence.raw_ref,
        "provenance": serialized["provenance"],
        # Scenario supplies no canonical parent.  Empty lineage is declared rather
        # than inferred, as required by evidence_record@2.0.0.
        "derived_from_evidence_ids": [],
    }
    if "quality" in serialized:
        document["quality"] = serialized["quality"]
    return document


def array_evidence_submission() -> EvidenceSubmission:
    """A validated Scenario delivery whose payload and quality both contain arrays."""
    base = evidence_fixture_runs()[0].submissions[0]
    source = base.evidence_input.model_dump(mode="json", exclude_unset=True)
    source["payload"] = {"samples": [0.1, {"labels": ["smoke", "visual"]}]}
    source["quality"] = {"checks": [{"name": "range", "passed": True}]}
    return replace(base, evidence_input=EvidenceInput.model_validate(source))


def depth_boundary_evidence_documents() -> tuple[dict[str, object], dict[str, object]]:
    """Return Scenario-derived documents at and just beyond the Evidence depth limit."""
    valid = evidence_v2_document(evidence_fixture_runs()[0].submissions[0])
    nested: object = "leaf"
    for _ in range(MAX_JSON_DEPTH - EVIDENCE_OBJECT_DOCUMENT_DEPTH):
        nested = [nested]
    valid["payload"] = {"nested": nested}
    invalid = copy.deepcopy(valid)
    invalid["payload"] = {"nested": [nested]}
    return valid, invalid


def repeated_run_submissions() -> tuple[tuple[EvidenceSubmission, ...], ...]:
    """Replay one clean Scenario under distinct run IDs for shared-service tests."""
    loaded = load_scenario_run(
        SCENARIO_ROOT, "fire-smoke-room-01", "r1", "clean"
    )
    return tuple(
        build_submissions(loaded, ReplayConfig(FIXTURE_ORIGIN, "unpaced"), run_id)
        for run_id in ("fixture-repeat-a", "fixture-repeat-b")
    )


def evidence_fixture_runs(root: Path = SCENARIO_ROOT) -> tuple[EvidenceFixtureRun, ...]:
    """Build the committed 2 × 6 Scenario matrix with a deterministic run origin."""
    runs: list[EvidenceFixtureRun] = []
    catalog = load_seed_catalog(root)
    release = select_catalog_release(catalog, (
        ("fire-smoke-room-01", "r1"), ("equipment-ahu-fan-fault-01", "r1"),
    ))
    for seed in release:
        for condition in ("clean", "missing", "delayed", "duplicate", "conflicting", "stale_irrelevant"):
            generated = generate_variant(seed.base, condition)
            loaded = load_scenario_run(root, seed.base.scenario_id, seed.base.scenario_version, condition)
            expected_context = {
                "scenario_id": generated.instance.scenario_id,
                "scenario_version": generated.instance.scenario_version,
                "scenario_instance_id": generated.instance.scenario_instance_id,
                "evidence_variant": generated.instance.evidence_variant,
                "source_path": seed.path,
            }
            if (
                loaded.events != generated.instance.events
                or loaded.context.to_dict() != expected_context
            ):
                raise AssertionError(
                    "loaded delivery stream does not match the generated variant oracle"
                )
            submissions = build_submissions(
                loaded,
                ReplayConfig(FIXTURE_ORIGIN, "unpaced"),
                f"fixture-{generated.instance.scenario_instance_id}",
            )
            runs.append(
                EvidenceFixtureRun(
                    scenario_id=seed.base.scenario_id,
                    incident_families=seed.base.incident_families,
                    condition=condition,
                    oracle=generated.oracle,
                    submissions=submissions,
                    documents=tuple(evidence_v2_document(submission) for submission in submissions),
                )
            )
    return tuple(runs)


def invalid_evidence_fixtures() -> tuple[InvalidEvidenceFixture, ...]:
    """Return fresh structured-negative fixtures without coupling to ingestion behavior."""
    normal = evidence_fixture_runs()[0].documents[0]

    def changed(**updates: object) -> dict[str, object]:
        document = dict(normal)
        document.update(updates)
        return document

    _, too_deep = depth_boundary_evidence_documents()
    return (
        InvalidEvidenceFixture(
            "observed-after-received",
            changed(observed_at="2026-10-15T10:10:00.000000Z"),
            ("OBSERVED_AFTER_RECEIVED",),
        ),
        InvalidEvidenceFixture("raw-ref-whitespace", changed(raw_ref="raw: source"), ("string_pattern_mismatch",)),
        InvalidEvidenceFixture("empty-provenance", changed(provenance=[]), ("too_short",)),
        InvalidEvidenceFixture("quality-null", changed(quality=None), ("NULL_NOT_ALLOWED",)),
        InvalidEvidenceFixture("payload-too-deep", too_deep, ("INVALID_JSON_VALUE",)),
        InvalidEvidenceFixture(
            "duplicate-lineage",
            changed(derived_from_evidence_ids=["ev-parent-1", "ev-parent-1"]),
            ("DUPLICATE_SET_ELEMENT",),
        ),
        InvalidEvidenceFixture(
            "self-referential-lineage",
            changed(derived_from_evidence_ids=[str(normal["evidence_id"])]),
            ("SELF_REFERENTIAL_LINEAGE",),
        ),
        InvalidEvidenceFixture("not-an-object", [], ("NOT_AN_OBJECT",)),
    )
