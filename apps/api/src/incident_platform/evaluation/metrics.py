"""Check the inputs to a score and count matching answers."""

from dataclasses import dataclass
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.reply_check_codes import EMPTY_COMPLETION
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.evaluation.read_expected_answers import ExpectedConflict
from incident_platform.experiments.storage.run_records import SELF_RETRY
from incident_platform.output import StructuredOutput
from incident_platform.scenario.model import EvidenceVariant

Configuration = Literal["B1", "B2", "B3", "B4"]


NonNegativeInt = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]


PositiveInt = Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]


VALID_OUTCOME = "valid"


EMPTY_COMPLETION_CODE = EMPTY_COMPLETION


class RunToScore(BaseModel):
    """Trusted facts about one executed attempt, taken from its RunRecord and trace."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    run_id: StableId
    retry_of_run_id: StableId | None
    # The batch and saved configuration the attempt ran under (ExperimentConfig).
    suite_id: StableId
    batch_id: StableId
    config_id: StableId
    configuration: Configuration
    config_hash: StableId | None
    # RunRecord.comparison_inputs_hash: every factor fixed across the batch
    # The hash leaves out a seed that changes by repetition. Use None when unavailable.
    comparison_inputs_hash: StableId | None
    scenario_id: StableId
    scenario_input_id: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    repetition_index: PositiveInt
    incident_id: StableId
    state_version: StateVersion | None
    delivered_evidence_ids: Annotated[frozenset[StableId], Field(strict=True)]
    # RunRecord.failure_class; None for a completed attempt.
    failure_class: StableId | None
    # The completion text as the provider returned it; None when there was none.
    raw_output: StrictStr | None
    # The output size limit from the saved run settings. The
    # scorer re-applies it, because raw output loaded after the run is not proven to
    # be the text the model interface returned.
    max_raw_output_chars: PositiveInt
    # Record run time and provider time separately.
    duration_ms: NonNegativeInt | None
    provider_latency_ms: NonNegativeInt | None
    input_tokens: NonNegativeInt | None
    output_tokens: NonNegativeInt | None
    # Report agent and model call counts measured for the run. They are
    # measured outcomes. Use None when a count was not reported.
    agent_calls: NonNegativeInt | None
    llm_calls: NonNegativeInt | None
    tool_calls: NonNegativeInt | None
    retrieval_calls: NonNegativeInt | None

    @model_validator(mode="after")
    def _check_attempt(self) -> Self:
        violations: list[ContractViolation] = []
        # An invalid_output attempt may have no text (an empty completion).
        if self.failure_class is None and self.raw_output is None:
            violations.append(
                ContractViolation(
                    "MISSING_RAW_OUTPUT", ("raw_output",), "a completed attempt keeps its output"
                )
            )
        if self.retry_of_run_id == self.run_id:
            violations.append(
                ContractViolation(SELF_RETRY, ("retry_of_run_id",), "a run cannot retry itself")
            )
        raise_violations(violations)
        return self


ANSWER_ATTEMPT_MISMATCH: Final = "ANSWER_ATTEMPT_MISMATCH"
ANSWER_SCENARIO_DIGEST: Final = "ANSWER_SCENARIO_DIGEST"
REVIEW_SOURCE_DIGEST: Final = "REVIEW_SOURCE_DIGEST"


class ScoringInputError(ValueError):
    """The scorer's inputs disagree with each other; no score is produced."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class _Scores:
    recommended_decision: str | None = None
    run_status: str | None = None
    decision_correctness: float | None = None
    evidence_grounding_precision: float | None = None
    evidence_grounding_recall: float | None = None
    conflict_precision: float | None = None
    conflict_recall: float | None = None
    missing_information_detected: bool | None = None
    missing_information_detection_correct: float | None = None


def _matched_conflicts(output: StructuredOutput, expected: tuple[ExpectedConflict, ...]) -> int:
    """One-to-one matching by evidence sides (D2): an output conflict can match an expected
    conflict when it cites at least one ID from each side. The size of a maximum
    matching is counted, so neither the order of the output conflicts nor their IDs
    changes the score (a greedy first-fit could miss a pairing)."""
    candidates = [
        [
            index
            for index, expected_answer in enumerate(expected)
            if cited & set(expected_answer.evidence_ids_a) and cited & set(expected_answer.evidence_ids_b)
        ]
        for cited in (
            {citation.evidence_id for citation in conflict.evidence_refs}
            for conflict in output.unresolved_conflicts
        )
    ]
    matched_outputs: dict[int, int] = {}  # expected conflict index to output conflict index

    def augment(output_index: int, seen: set[int]) -> bool:
        # Kuhn's augmenting path; the sizes here are a handful of conflicts.
        for expected_index in candidates[output_index]:
            if expected_index in seen:
                continue
            seen.add(expected_index)
            if expected_index not in matched_outputs or augment(matched_outputs[expected_index], seen):
                matched_outputs[expected_index] = output_index
                return True
        return False

    return sum(augment(index, set()) for index in range(len(candidates)))


def _ratio(hits: int, total: int, *, expected: int) -> float:
    # Precision: an empty answer is right only when nothing was expected.
    if total == 0:
        return 1.0 if expected == 0 else 0.0
    return hits / total


def _recall(hits: int, expected: int) -> float:
    return 1.0 if expected == 0 else hits / expected


def _availability(value: int | None) -> str:
    # Null means not reported; it is never turned into zero.
    return "reported" if value is not None else "not_reported"


def _cell(value: object) -> str:
    # Explicit, locale-independent text: null is empty, booleans are lowercase.
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
