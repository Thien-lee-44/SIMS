"""Build each evidence condition from its timeline, spare evidence and rules.

The repeated delivery rule uses the original evidence ID. The copy rule uses a
different ID with the same evidence content.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Literal, Self, cast, get_args

from pydantic import AfterValidator, Field, StrictInt, ValidationError, model_validator

from incident_platform.contracts.errors import (
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import MAX_STABLE_ID_LENGTH
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.scenario import model as scenario_model
from incident_platform.scenario.model import (
    SCENARIO_SCHEMA_ID,
    Difficulty,
    EvidenceInjectionEvent,
    EvidenceInput,
    EvidenceVariant,
    IncidentFamilies,
    ScenarioDefinition,
    ScenarioRecord,
    Split,
    StableId,
    find_timeline_violations,
    reject_duplicates,
)

SCENARIO_BASE_SCHEMA_ID = "scenario_base"
EVIDENCE_VARIANTS = cast(tuple[EvidenceVariant, ...], get_args(EvidenceVariant))

PositiveMs = Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]
NonNegativeMs = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]
EvidenceIdSet = Annotated[
    tuple[StableId, ...], Field(min_length=1), AfterValidator(reject_duplicates)
]
StaleIrrelevantFlag = Literal["stale", "irrelevant"]

# Build each case ID as `{authored id}.{suffix}`: never truncated or
# hashed. Authored IDs are checked so every generated ID fits the StableId limit, and
# may not end like a re-delivery suffix, so a generated ID never collides with one.
_REPEAT_EVENT_SUFFIX = re.compile(r"\.repeat_[0-9]+$")


def instance_id(scenario_id: str, condition: EvidenceVariant) -> str:
    return f"{scenario_id}.{condition}"


def repeat_event_id(event_id: str, repeat_number: int) -> str:
    return f"{event_id}.repeat_{repeat_number}"


class CleanRule(ScenarioRecord):
    """The clean instance is the authored timeline; no operation is allowed."""


class MissingRule(ScenarioRecord):
    leave_out: EvidenceIdSet


class DelayOperation(ScenarioRecord):
    evidence_id: StableId
    delay_ms: PositiveMs


class DelayedRule(ScenarioRecord):
    delay: Annotated[tuple[DelayOperation, ...], Field(min_length=1)]


class RedeliverOperation(ScenarioRecord):
    evidence_id: StableId
    after_ms: NonNegativeMs


class RepeatDeliveryRule(ScenarioRecord):
    redeliver: Annotated[tuple[RedeliverOperation, ...], Field(min_length=1)]


class DuplicateInjection(ScenarioRecord):
    event_id: StableId
    evidence_id: StableId
    received_offset_ms: NonNegativeMs
    duplicates_evidence_id: StableId


class CopyEvidenceRule(ScenarioRecord):
    inject: Annotated[tuple[DuplicateInjection, ...], Field(min_length=1, max_length=1)]


class ConflictInjection(ScenarioRecord):
    event_id: StableId
    evidence_id: StableId
    received_offset_ms: NonNegativeMs
    conflicts_with: EvidenceIdSet


class ConflictingRule(ScenarioRecord):
    inject: Annotated[tuple[ConflictInjection, ...], Field(min_length=1)]


class StaleIrrelevantInjection(ScenarioRecord):
    event_id: StableId
    evidence_id: StableId
    received_offset_ms: NonNegativeMs
    flag: StaleIrrelevantFlag


class StaleIrrelevantRule(ScenarioRecord):
    inject: Annotated[tuple[StaleIrrelevantInjection, ...], Field(min_length=1)]


class CaseRulesWithRepeats(ScenarioRecord):
    """Require a rule for each evidence condition."""

    clean: CleanRule
    missing: MissingRule
    delayed: DelayedRule
    duplicate: RepeatDeliveryRule
    conflicting: ConflictingRule
    stale_irrelevant: StaleIrrelevantRule


class CaseRulesWithCopies(ScenarioRecord):
    clean: CleanRule
    missing: MissingRule
    delayed: DelayedRule
    duplicate: CopyEvidenceRule
    conflicting: ConflictingRule
    stale_irrelevant: StaleIrrelevantRule


@dataclass(frozen=True)
class ExpectedEvidenceChanges:
    """Record changes for tests to compare with the delivered evidence.

    The rules leave every listed conflict unresolved. The runner uses only the
    resulting evidence stream.
    """

    condition: EvidenceVariant
    missing_evidence_ids: tuple[str, ...] = ()
    delayed_evidence: tuple[tuple[str, int], ...] = ()
    redelivery_events: tuple[tuple[str, str], ...] = ()
    unresolved_conflicts: tuple[tuple[str, tuple[str, ...]], ...] = ()
    flagged_evidence: tuple[tuple[str, StaleIrrelevantFlag], ...] = ()


@dataclass(frozen=True)
class ExpectedEvidenceCopies(ExpectedEvidenceChanges):
    duplicate_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class GeneratedVariant:
    instance: ScenarioDefinition
    expected_changes: ExpectedEvidenceChanges


@dataclass(frozen=True)
class _ScheduledEvent:
    received_offset_ms: int
    # At the same arrival time, keep the original events in their original order.
    # Then add the events created by rules in the order those rules list them.
    origin: int
    order: int
    event_id: str
    evidence_input: EvidenceInput


def _injected(
    injections: Sequence[ConflictInjection | StaleIrrelevantInjection | DuplicateInjection],
    reserve: Mapping[str, EvidenceInput],
) -> list[_ScheduledEvent]:
    return [
        _ScheduledEvent(i.received_offset_ms, 1, index, i.event_id, reserve[i.evidence_id])
        for index, i in enumerate(injections)
    ]


def _build_delivery_events(
    base: "ScenarioBaseArtifact", condition: EvidenceVariant
) -> tuple[list[_ScheduledEvent], ExpectedEvidenceChanges]:
    rules = base.variants
    scheduled = [
        _ScheduledEvent(e.received_offset_ms, 0, e.sequence, e.event_id, e.evidence_input)
        for e in base.events
    ]
    reserve = {e.evidence_id: e for e in base.reserve_evidence}
    expected_changes = ExpectedEvidenceChanges(condition)
    match condition:
        case scenario_model.BASE_REPORTS:
            pass
        case "missing":
            missing_ids = set(rules.missing.leave_out)
            scheduled = [p for p in scheduled if p.evidence_input.evidence_id not in missing_ids]
            expected_changes = replace(expected_changes, missing_evidence_ids=rules.missing.leave_out)
        case "delayed":
            # Only reception moves; the observed time is a fact and stays unchanged.
            delays = {op.evidence_id: op.delay_ms for op in rules.delayed.delay}
            scheduled = [
                replace(
                    p,
                    received_offset_ms=p.received_offset_ms
                    + delays.get(p.evidence_input.evidence_id, 0),
                )
                for p in scheduled
            ]
            expected_changes = replace(
                expected_changes,
                delayed_evidence=tuple((op.evidence_id, op.delay_ms) for op in rules.delayed.delay),
            )
        case "duplicate":
            if isinstance(rules.duplicate, CopyEvidenceRule):
                scheduled += _injected(rules.duplicate.inject, reserve)
                expected_changes = ExpectedEvidenceCopies(
                    condition,
                    duplicate_pairs=tuple(
                        (op.evidence_id, op.duplicates_evidence_id)
                        for op in rules.duplicate.inject
                    ),
                )
            else:
                # The clean timeline delivers each evidence once, so this map is total.
                original = {p.evidence_input.evidence_id: p for p in scheduled}
                counts: dict[str, int] = {}
                redeliveries: list[tuple[str, str]] = []
                # Number repeat deliveries by arrival time and use rule order for ties.
                in_arrival_order = sorted(
                    enumerate(rules.duplicate.redeliver), key=lambda item: (item[1].after_ms, item[0])
                )
                for index, op in in_arrival_order:
                    first = original[op.evidence_id]
                    counts[op.evidence_id] = counts.get(op.evidence_id, 0) + 1
                    event_id = repeat_event_id(first.event_id, counts[op.evidence_id])
                    scheduled.append(
                        _ScheduledEvent(
                            first.received_offset_ms + op.after_ms,
                            1,
                            index,
                            event_id,
                            first.evidence_input,
                        )
                    )
                    redeliveries.append((event_id, op.evidence_id))
                expected_changes = replace(expected_changes, redelivery_events=tuple(redeliveries))
        case "conflicting":
            scheduled += _injected(rules.conflicting.inject, reserve)
            expected_changes = replace(
                expected_changes,
                unresolved_conflicts=tuple(
                    (c.evidence_id, c.conflicts_with) for c in rules.conflicting.inject
                ),
            )
        case "stale_irrelevant":
            scheduled += _injected(rules.stale_irrelevant.inject, reserve)
            expected_changes = replace(
                expected_changes,
                flagged_evidence=tuple(
                    (f.evidence_id, f.flag) for f in rules.stale_irrelevant.inject
                ),
            )
    scheduled.sort(key=lambda p: (p.received_offset_ms, p.origin, p.order))
    return scheduled, expected_changes


def generate_variant(base: "ScenarioBaseArtifact", condition: EvidenceVariant) -> GeneratedVariant:
    """Apply the condition rules. The same base and condition give the same instance."""
    scheduled, expected_changes = _build_delivery_events(base, condition)
    document = {
        "schema_id": SCENARIO_SCHEMA_ID,
        "scenario_id": base.scenario_id,
        "scenario_input_id": base.scenario_input_id,
        "scenario_instance_id": instance_id(base.scenario_id, condition),
        "evidence_variant": condition,
        "incident_families": list(base.incident_families),
        "difficulty": base.difficulty,
        "split": base.split,
        "events": [
            {
                "event_id": p.event_id,
                "sequence": index + 1,
                "event_type": "evidence_injection",
                "received_offset_ms": p.received_offset_ms,
                "evidence_input": p.evidence_input.model_dump(mode="json", exclude_unset=True),
            }
            for index, p in enumerate(scheduled)
        ],
    }
    return GeneratedVariant(ScenarioDefinition.model_validate(document), expected_changes)


Injection = ConflictInjection | StaleIrrelevantInjection | DuplicateInjection


def _condition_injections(
    base: "ScenarioBaseArtifact",
) -> tuple[tuple[str, Sequence[Injection]], ...]:
    injections: tuple[tuple[str, Sequence[Injection]], ...] = (
        ("conflicting", base.variants.conflicting.inject),
        ("stale_irrelevant", base.variants.stale_irrelevant.inject),
    )
    if isinstance(base.variants.duplicate, CopyEvidenceRule):
        injections += (("duplicate", base.variants.duplicate.inject),)
    return injections


def find_generated_id_violations(base: "ScenarioBaseArtifact") -> list[ContractViolation]:
    """Check the length of new event IDs and reserve their endings."""
    violations: list[ContractViolation] = []
    longest = max(EVIDENCE_VARIANTS, key=len)
    if len(instance_id(base.scenario_id, longest)) > MAX_STABLE_ID_LENGTH:
        violations.append(
            ContractViolation(
                "GENERATED_ID_TOO_LONG",
                ("scenario_id",),
                f"scenario_id may have at most {MAX_STABLE_ID_LENGTH - len(longest) - 1} "
                f"characters so that {instance_id('<id>', longest)!r} fits",
            )
        )
    redeliveries: dict[str, int] = {}
    if isinstance(base.variants.duplicate, RepeatDeliveryRule):
        for op in base.variants.duplicate.redeliver:
            redeliveries[op.evidence_id] = redeliveries.get(op.evidence_id, 0) + 1
    for i, event in enumerate(base.events):
        loc: tuple[str | int, ...] = ("events", i, "event_id")
        if _REPEAT_EVENT_SUFFIX.search(event.event_id):
            violations.append(
                ContractViolation(
                    "RESERVED_ID_SUFFIX", loc, "The .repeat_ ending with a number is used for repeat deliveries."
                )
            )
        count = redeliveries.get(event.evidence_input.evidence_id, 0)
        if count and len(repeat_event_id(event.event_id, count)) > MAX_STABLE_ID_LENGTH:
            violations.append(
                ContractViolation(
                    "GENERATED_ID_TOO_LONG",
                    loc,
                    f"{repeat_event_id('<id>', count)!r} would exceed "
                    f"{MAX_STABLE_ID_LENGTH} characters",
                )
            )
    injections = _condition_injections(base)
    for condition, injected in injections:
        for j, injection in enumerate(injected):
            if _REPEAT_EVENT_SUFFIX.search(injection.event_id):
                violations.append(
                    ContractViolation(
                        "RESERVED_ID_SUFFIX",
                        ("variants", condition, "inject", j, "event_id"),
                        "The .repeat_ ending with a number is used for repeat deliveries.",
                    )
                )
    return violations


def find_reference_violations(base: "ScenarioBaseArtifact") -> list[ContractViolation]:
    """Rules may only point at authored evidence; nothing is resolved by guessing."""
    violations: list[ContractViolation] = []
    timeline_ids: set[str] = set()
    for i, event in enumerate(base.events):
        evidence_id = event.evidence_input.evidence_id
        if evidence_id in timeline_ids:
            violations.append(
                ContractViolation(
                    "CLEAN_REDELIVERY",
                    ("events", i, "evidence_input", "evidence_id"),
                    f"{evidence_id!r} is delivered twice; re-delivery belongs to the "
                    "duplicate condition",
                )
            )
        timeline_ids.add(evidence_id)

    reserve_index: dict[str, int] = {}
    for i, evidence in enumerate(base.reserve_evidence):
        loc: tuple[str | int, ...] = ("reserve_evidence", i, "evidence_id")
        if evidence.evidence_id in timeline_ids:
            violations.append(
                ContractViolation(
                    "RESERVE_SHADOWS_TIMELINE",
                    loc,
                    f"{evidence.evidence_id!r} is already a timeline evidence id",
                )
            )
        elif evidence.evidence_id in reserve_index:
            violations.append(
                ContractViolation(
                    "DUPLICATE_RESERVE_EVIDENCE", loc, f"duplicate {evidence.evidence_id!r}"
                )
            )
        else:
            reserve_index[evidence.evidence_id] = i

    def check_timeline_ref(evidence_id: str, at: tuple[str | int, ...]) -> None:
        if evidence_id not in timeline_ids:
            violations.append(
                ContractViolation(
                    "UNKNOWN_EVIDENCE_REF", at, f"{evidence_id!r} is not in the clean timeline"
                )
            )

    rules = base.variants
    for j, evidence_id in enumerate(rules.missing.leave_out):
        check_timeline_ref(evidence_id, ("variants", "missing", "leave_out", j))

    delayed: set[str] = set()
    for j, delay in enumerate(rules.delayed.delay):
        at: tuple[str | int, ...] = ("variants", "delayed", "delay", j, "evidence_id")
        check_timeline_ref(delay.evidence_id, at)
        if delay.evidence_id in delayed:
            violations.append(
                ContractViolation("DUPLICATE_RULE_TARGET", at, f"{delay.evidence_id!r} delayed twice")
            )
        delayed.add(delay.evidence_id)

    if isinstance(rules.duplicate, RepeatDeliveryRule):
        for j, redelivery in enumerate(rules.duplicate.redeliver):
            check_timeline_ref(
                redelivery.evidence_id, ("variants", "duplicate", "redeliver", j, "evidence_id")
            )
    else:
        for j, copy_injection in enumerate(rules.duplicate.inject):
            at = ("variants", "duplicate", "inject", j)
            check_timeline_ref(copy_injection.duplicates_evidence_id, (*at, "duplicates_evidence_id"))
            original = next(
                (e.evidence_input for e in base.events
                 if e.evidence_input.evidence_id == copy_injection.duplicates_evidence_id), None
            )
            for condition, other_injections in _condition_injections(base):
                if condition == "duplicate":
                    continue
                for other_index, other_injection in enumerate(other_injections):
                    if other_injection.evidence_id == copy_injection.evidence_id:
                        violations.append(ContractViolation(
                            "DUPLICATE_COPY_REUSED",
                            ("variants", condition, "inject", other_index, "evidence_id"),
                            "the authored copy may only be delivered by the duplicate condition",
                        ))
            copy_index = reserve_index.get(copy_injection.evidence_id)
            if original is not None and copy_index is not None:
                copy = base.reserve_evidence[copy_index]
                if original.identity_content(include_evidence_id=False) != (
                    copy.identity_content(include_evidence_id=False)
                ):
                    violations.append(ContractViolation(
                        "NON_IDENTICAL_DUPLICATE", (*at, "evidence_id"),
                        "copy must equal its original except for evidence_id",
                    ))

    used_reserve: set[str] = set()
    injections = _condition_injections(base)
    for condition, injected in injections:
        seen: set[str] = set()
        for j, injection in enumerate(injected):
            at = ("variants", condition, "inject", j, "evidence_id")
            if injection.evidence_id not in reserve_index:
                violations.append(
                    ContractViolation(
                        "UNKNOWN_EVIDENCE_REF",
                        at,
                        f"{injection.evidence_id!r} is not in reserve_evidence",
                    )
                )
            elif injection.evidence_id in seen:
                violations.append(
                    ContractViolation(
                        "DUPLICATE_RULE_TARGET", at, f"{injection.evidence_id!r} injected twice"
                    )
                )
            seen.add(injection.evidence_id)
            used_reserve.add(injection.evidence_id)

    # A conflict may only name evidence that is delivered in the conflicting instance.
    present = timeline_ids | {c.evidence_id for c in rules.conflicting.inject}
    for j, conflict in enumerate(rules.conflicting.inject):
        for m, other in enumerate(conflict.conflicts_with):
            at = ("variants", "conflicting", "inject", j, "conflicts_with", m)
            if other == conflict.evidence_id:
                violations.append(
                    ContractViolation("SELF_CONFLICT", at, f"{other!r} cannot conflict with itself")
                )
            elif other not in present:
                violations.append(
                    ContractViolation(
                        "UNKNOWN_EVIDENCE_REF",
                        at,
                        f"{other!r} is not delivered in the conflicting instance",
                    )
                )

    for evidence_id, i in reserve_index.items():
        if evidence_id not in used_reserve:
            violations.append(
                ContractViolation(
                    "UNUSED_RESERVE_EVIDENCE",
                    ("reserve_evidence", i),
                    f"{evidence_id!r} is not injected by any condition",
                )
            )
    return violations


def find_generation_violations(base: "ScenarioBaseArtifact") -> list[ContractViolation]:
    """Every generated instance must itself satisfy scenario_definition."""
    violations: list[ContractViolation] = []
    for condition in EVIDENCE_VARIANTS:
        try:
            generate_variant(base, condition)
        except ValidationError as exc:
            violations.extend(
                violations_from_pydantic(exc, ("variants", condition, "generated"))
            )
    return violations


def _check_scenario_rules(base: "ScenarioBaseArtifact") -> None:
    # Generation sorts and renumbers events, so check the original order first.
    raise_violations(find_timeline_violations(base.events))
    # Generation needs valid references and usable IDs.
    raise_violations(find_reference_violations(base) + find_generated_id_violations(base))
    raise_violations(find_generation_violations(base))


class ScenarioWithRepeatRule(ScenarioRecord):
    schema_id: Literal["scenario_base"]
    scenario_id: StableId
    scenario_input_id: StableId
    incident_families: IncidentFamilies
    difficulty: Difficulty
    # Every evidence condition has the same split as its input set.
    split: Split
    events: Annotated[tuple[EvidenceInjectionEvent, ...], Field(min_length=1)]
    reserve_evidence: tuple[EvidenceInput, ...]
    variants: CaseRulesWithRepeats

    @model_validator(mode="after")
    def _check_rules(self) -> Self:
        _check_scenario_rules(self)
        return self


class ScenarioWithCopyRule(ScenarioRecord):
    schema_id: Literal["scenario_base"]
    scenario_id: StableId
    scenario_input_id: StableId
    incident_families: IncidentFamilies
    difficulty: Difficulty
    # Every evidence condition has the same split as its input set.
    split: Split
    events: Annotated[tuple[EvidenceInjectionEvent, ...], Field(min_length=1)]
    reserve_evidence: tuple[EvidenceInput, ...]
    variants: CaseRulesWithCopies

    @model_validator(mode="after")
    def _check_rules(self) -> Self:
        _check_scenario_rules(self)
        return self


ScenarioBaseArtifact = ScenarioWithRepeatRule | ScenarioWithCopyRule
