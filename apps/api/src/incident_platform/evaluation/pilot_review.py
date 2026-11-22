"""ADR0022: explicit installed-review gate for homogeneous DEV8 pilot Gold3."""

import csv
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from io import StringIO

import rfc8785

from incident_platform.evaluation.pilot_gold import (
    DevelopmentGoldCaseV3,
    gold_catalog_violations_v3,
    load_development_gold_v3_json,
    require_dev8_catalog,
)
from incident_platform.evaluation.pilot_scoring import (
    score_attempt_v3,
    serialize_pilot_scores_v3_csv,
)
from incident_platform.evaluation.development_review import (
    _STABLE_ID,
    REVIEW_POLICY_VERSION,
    DevelopmentReviewSource,
    ReviewInputError,
    _verified_reviews,
)
from incident_platform.evaluation.gold import InstanceKey
from incident_platform.evaluation.metrics import PilotAttempt
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, instance_id

DEV8_REVIEW_RUBRIC = "dev8-pilot-content-r1"


def _gold_sources_v3(
    catalog: ValidatedCatalog,
    gold_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
) -> dict[InstanceKey, DevelopmentGoldCaseV3]:
    require_dev8_catalog(catalog)
    expected = {
        (instance_id(seed.base.scenario_id, condition), seed.base.scenario_version)
        for seed in catalog
        for condition in EVIDENCE_VARIANTS
    }
    if set(gold_sources) != expected:
        raise ReviewInputError(
            "REVIEW_GOLD_COVERAGE", "gold must cover the exact selected DEV matrix"
        )
    if set(scenario_sources) != {
        (seed.base.scenario_id, seed.base.scenario_version) for seed in catalog
    }:
        raise ReviewInputError("REVIEW_SCENARIO_COVERAGE", "retain each selected scenario source")
    for seed in catalog:
        source = load_scenario_base_json(
            scenario_sources[(seed.base.scenario_id, seed.base.scenario_version)]
        )
        # Compare declared values including absence, not Pydantic's default-filled view.
        selected = rfc8785.dumps(seed.base.model_dump(mode="json", exclude_unset=True))
        retained = rfc8785.dumps(source.model_dump(mode="json", exclude_unset=True))
        if selected != retained:
            raise ReviewInputError(
                "REVIEW_SCENARIO_MISMATCH", "retained source differs from selection"
            )
    cases: dict[InstanceKey, DevelopmentGoldCaseV3] = {}
    for key, raw in gold_sources.items():
        case = load_development_gold_v3_json(raw)
        if key != (case.scenario_instance_id, case.scenario_version):
            raise ReviewInputError("REVIEW_GOLD_KEY", "gold key differs from its source")
        if gold_catalog_violations_v3(case, catalog):
            raise ReviewInputError(
                "REVIEW_GOLD_SOURCE", "gold does not match the selected scenario"
            )
        if (
            case.source_scenario_sha256
            != sha256(scenario_sources[(case.scenario_id, case.scenario_version)]).hexdigest()
        ):
            raise ReviewInputError(
                "GOLD_SCENARIO_DIGEST",
                "authored source digest differs from retained scenario bytes",
            )
        cases[key] = case
    return cases


def serialize_automated_dev_scores_v3(
    attempts: Iterable[PilotAttempt],
    *,
    catalog: ValidatedCatalog,
    gold_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
    review_ids: Sequence[str],
    review_source: DevelopmentReviewSource,
    content_author_ids: frozenset[str],
) -> str:
    """Score retained v3 gold under separate automated DEV acceptance.

    Run facts must come from verified run/trace metadata, as for score_attempt.
    This grants neither provider authenticity nor expert/final-EVAL certification.
    Authored annotation_status stays draft; source-installed receipts establish acceptance.
    """
    # Snapshot selection and attempts before any installed source callback can mutate
    # caller-owned collections. Identity elements remain strict, never string-coerced.
    if isinstance(review_ids, (str, bytes)) or not isinstance(review_ids, Sequence):
        raise TypeError("review_ids must be a sequence of stable identities")
    selected_ids = tuple(_STABLE_ID.validate_python(value) for value in review_ids)
    if not isinstance(content_author_ids, (set, frozenset)):
        raise TypeError("content_author_ids must be a set of stable identities")
    selected_authors = frozenset(_STABLE_ID.validate_python(value) for value in content_author_ids)
    selected_rubric = DEV8_REVIEW_RUBRIC
    selected_attempts = tuple(attempts)
    # Detach caller mappings before source callbacks; bytes remain immutable.
    gold_bytes, scenario_bytes = dict(gold_sources), dict(scenario_sources)
    if any(type(raw) is not bytes for raw in (*gold_bytes.values(), *scenario_bytes.values())):
        raise TypeError("reviewed gold and scenario sources must be original bytes")
    cases = _gold_sources_v3(catalog, gold_bytes, scenario_bytes)
    references = _verified_reviews(
        review_ids=selected_ids,
        source=review_source,
        rubric_version=selected_rubric,
        content_author_ids=selected_authors,
        cases=cases,
        gold_sources=gold_bytes,
        scenario_sources=scenario_bytes,
    )
    rows = []
    run_ids: set[str] = set()
    for attempt in selected_attempts:
        key = (attempt.scenario_instance_id, attempt.scenario_version)
        if key not in cases:
            raise ReviewInputError("REVIEW_ATTEMPT_CASE", "attempt is outside the reviewed matrix")
        if attempt.run_id in run_ids:
            raise ReviewInputError("REVIEW_DUPLICATE_RUN", "an attempt must not be counted twice")
        run_ids.add(attempt.run_id)
        rows.append(score_attempt_v3(cases[key], attempt, catalog=catalog))
    if not rows:
        raise ReviewInputError("REVIEW_NO_ATTEMPTS", "a report requires executed attempts")
    base = csv.DictReader(
        StringIO(serialize_pilot_scores_v3_csv(rows, include_draft_annotations=True))
    )
    metadata = {
        "review_basis": "automated_dev",
        "review_policy_version": REVIEW_POLICY_VERSION,
        "review_rubric_version": selected_rubric,
        "review_references": ";".join(f"{key}:{digest}" for key, digest in references),
        "report_scope": "provisional_dev_not_expert_or_eval",
    }
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[*(base.fieldnames or ()), *metadata])
    writer.writeheader()
    for row in base:
        writer.writerow({**row, **metadata})
    return output.getvalue()
