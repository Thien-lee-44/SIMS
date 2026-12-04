"""Check the saved review before using the expected answers."""

import csv
from collections.abc import Iterable, Mapping, Sequence
from io import StringIO

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.evaluation.case_answer_files import (
    SourceCheckedCaseAnswer,
    case_answer_source_issues,
    load_source_checked_answer_json,
    require_extended_case_set,
)
from incident_platform.evaluation.case_review import (
    _STABLE_ID,
    REVIEW_POLICY,
    ReviewedAnswerSource,
    ReviewInputError,
    _verified_reviews,
)
from incident_platform.evaluation.metrics import ANSWER_SCENARIO_DIGEST, RunToScore
from incident_platform.evaluation.read_expected_answers import InstanceKey
from incident_platform.evaluation.score_case_answers import (
    format_draft_scores_csv,
    score_extended_case_attempt,
)
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, instance_id

CASE_ANSWER_REVIEW_RULE = "sample-case-answer-checks"


def _case_review_sources(
    catalog: ValidatedCatalog,
    answer_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
) -> dict[InstanceKey, SourceCheckedCaseAnswer]:
    require_extended_case_set(catalog)
    expected = {
        (instance_id(seed.base.scenario_id, condition), seed.base.scenario_input_id)
        for seed in catalog
        for condition in EVIDENCE_VARIANTS
    }
    if set(answer_sources) != expected:
        raise ReviewInputError(
            "REVIEW_ANSWER_COVERAGE", "Provide one expected answer for every selected test case."
        )
    if set(scenario_sources) != {
        (seed.base.scenario_id, seed.base.scenario_input_id) for seed in catalog
    }:
        raise ReviewInputError("REVIEW_SCENARIO_COVERAGE", "Provide the original source file for each selected case.")
    for seed in catalog:
        source = load_scenario_base_json(
            scenario_sources[(seed.base.scenario_id, seed.base.scenario_input_id)]
        )
        # Compare declared values including absence, not Pydantic's default-filled view.
        selected = write_stable_json(seed.base.model_dump(mode="json", exclude_unset=True))
        registered_bytes = write_stable_json(source.model_dump(mode="json", exclude_unset=True))
        if selected != registered_bytes:
            raise ReviewInputError(
                "REVIEW_SCENARIO_MISMATCH", "The source file differs from the selected case."
            )
    cases: dict[InstanceKey, SourceCheckedCaseAnswer] = {}
    for key, raw in answer_sources.items():
        case = load_source_checked_answer_json(raw)
        if key != (case.scenario_instance_id, case.scenario_input_id):
            raise ReviewInputError("REVIEW_ANSWER_KEY_MISMATCH", "The expected answer key differs from the saved source.")
        if case_answer_source_issues(case, catalog):
            raise ReviewInputError(
                "REVIEW_ANSWER_SOURCE_MISMATCH", "The expected answer differs from the selected scenario."
            )
        if (
            case.source_scenario_sha256
            != hash_bytes(scenario_sources[(case.scenario_id, case.scenario_input_id)])
        ):
            raise ReviewInputError(
                ANSWER_SCENARIO_DIGEST,
                "The expected answer names a different case file digest.",
            )
        cases[key] = case
    return cases


def format_reviewed_scores_csv(
    attempts: Iterable[RunToScore],
    *,
    catalog: ValidatedCatalog,
    answer_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
    review_ids: Sequence[str],
    review_source: ReviewedAnswerSource,
    content_author_ids: frozenset[str],
) -> str:
    """Score saved answers after a separate automated review.

    Read run facts from verified run and trace records. The automated review covers
    expected decisions for the sample cases, and the original answers remain drafts.
    """
    # Copy the selection and attempts before any installed source callback can mutate
    # collections from the caller. Check ID types without converting them to strings.
    if isinstance(review_ids, (str, bytes)) or not isinstance(review_ids, Sequence):
        raise TypeError("review_ids must be a sequence of stable identities")
    selected_ids = tuple(_STABLE_ID.validate_python(value) for value in review_ids)
    if not isinstance(content_author_ids, (set, frozenset)):
        raise TypeError("content_author_ids must be a set of stable identities")
    selected_authors = frozenset(_STABLE_ID.validate_python(value) for value in content_author_ids)
    selected_rubric = CASE_ANSWER_REVIEW_RULE
    selected_attempts = tuple(attempts)
    # Detach caller mappings before source callbacks; bytes remain immutable.
    answer_bytes, scenario_bytes = dict(answer_sources), dict(scenario_sources)
    if any(type(raw) is not bytes for raw in (*answer_bytes.values(), *scenario_bytes.values())):
        raise TypeError("Supply the original bytes for the reviewed answers and scenarios.")
    cases = _case_review_sources(catalog, answer_bytes, scenario_bytes)
    references = _verified_reviews(
        review_ids=selected_ids,
        source=review_source,
        rubric_id=selected_rubric,
        content_author_ids=selected_authors,
        cases=cases,
        answer_sources=answer_bytes,
        scenario_sources=scenario_bytes,
    )
    rows = []
    run_ids: set[str] = set()
    for attempt in selected_attempts:
        key = (attempt.scenario_instance_id, attempt.scenario_input_id)
        if key not in cases:
            raise ReviewInputError("REVIEW_ATTEMPT_CASE", "attempt is outside the reviewed matrix")
        if attempt.run_id in run_ids:
            raise ReviewInputError("REVIEW_DUPLICATE_RUN", "an attempt must not be counted twice")
        run_ids.add(attempt.run_id)
        rows.append(score_extended_case_attempt(cases[key], attempt, catalog=catalog))
    if not rows:
        raise ReviewInputError("REVIEW_NO_ATTEMPTS", "a report requires executed attempts")
    base = csv.DictReader(
        StringIO(format_draft_scores_csv(rows, include_draft_annotations=True))
    )
    metadata = {
        "review_basis": "automated_case_review",
        "review_policy": REVIEW_POLICY,
        "review_rubric_id": selected_rubric,
        "review_references": ";".join(f"{key}:{digest}" for key, digest in references),
        "report_scope": "sample_case_decisions",
    }
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[*(base.fieldnames or ()), *metadata])
    writer.writeheader()
    for row in base:
        writer.writerow({**row, **metadata})
    return output.getvalue()
