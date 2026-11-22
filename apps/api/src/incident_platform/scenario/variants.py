"""Exact v1/v2 scenario bases and deterministic generation of the six evidence conditions.

A base holds the authored clean timeline, authored reserve evidence and one explicit
rule per condition. `generate_variant` derives a `scenario_definition` instance from
it without creating evidence content: every delivered `evidence_input` is copied
unchanged from the timeline or the reserve (docs/architecture/scenario-contract.md §7).
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Annotated, Literal, Self, cast, get_args

from pydantic import AfterValidator, Field, StrictInt, ValidationError, model_validator

from incident_platform.contracts.errors import (
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.scenario.model import (
    MAX_STABLE_ID_LENGTH,
    SCENARIO_SCHEMA_ID,
    SCENARIO_SCHEMA_VERSION,
    Difficulty,
    EvidenceInjectionEvent,
    EvidenceInput,
    EvidenceVariant,
    FrozenContract,
    IncidentFamilies,
    ScenarioDefinition,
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

# Derived identifiers (§7) are always `{authored id}.{suffix}`: never truncated or
# hashed. Authored IDs are checked so every derived ID fits the StableId limit, and
# may not end like a re-delivery suffix, so a derived ID never collides with one.
_RESERVED_SUFFIX = re.compile(r"\.dup[0-9]+$")


def instance_id(scenario_id: str, condition: EvidenceVariant) -> str:
    return f"{scenario_id}.{condition}"


def redelivery_event_id(event_id: str, n: int) -> str:
    return f"{event_id}.dup{n}"


class CleanRule(FrozenContract):
    """The clean instance is the authored timeline; no operation is allowed."""


class MissingRule(FrozenContract):
    omit: EvidenceIdSet


class DelayOperation(FrozenContract):
    evidence_id: StableId
    delay_ms: PositiveMs


class DelayedRule(FrozenContract):
    delay: Annotated[tuple[DelayOperation, ...], Field(min_length=1)]


class RedeliverOperation(FrozenContract):
    evidence_id: StableId
    after_ms: NonNegativeMs


class DuplicateRule(FrozenContract):
    redeliver: Annotated[tuple[RedeliverOperation, ...], Field(min_length=1)]


class DuplicateInjection(FrozenContract):
    event_id: StableId
    evidence_id: StableId
    received_offset_ms: NonNegativeMs
    duplicates_evidence_id: StableId


class DuplicateRuleV2(FrozenContract):
    inject: Annotated[tuple[DuplicateInjection, ...], Field(min_length=1, max_length=1)]


class ConflictInjection(FrozenContract):
    event_id: StableId
    evidence_id: StableId
    received_offset_ms: NonNegativeMs
    conflicts_with: EvidenceIdSet


class ConflictingRule(FrozenContract):
    inject: Annotated[tuple[ConflictInjection, ...], Field(min_length=1)]


class StaleIrrelevantInjection(FrozenContract):
    event_id: StableId
    evidence_id: StableId
    received_offset_ms: NonNegativeMs
    flag: StaleIrrelevantFlag


class StaleIrrelevantRule(FrozenContract):
    inject: Annotated[tuple[StaleIrrelevantInjection, ...], Field(min_length=1)]


class VariantRules(FrozenContract):
    """Exactly one explicit rule per SDP v1.1 condition (WP10 criterion 2)."""

    clean: CleanRule
    missing: MissingRule
    delayed: DelayedRule
    duplicate: DuplicateRule
    conflicting: ConflictingRule
    stale_irrelevant: StaleIrrelevantRule


class VariantRulesV2(FrozenContract):
    clean: CleanRule
    missing: MissingRule
    delayed: DelayedRule
    duplicate: DuplicateRuleV2
    conflicting: ConflictingRule
    stale_irrelevant: StaleIrrelevantRule


@dataclass(frozen=True)
class VariantOracle:
    """Expected degradations of one generated instance.

    For tests and Data fixture guidance only; it is never runner, ingestion or agent
    input, and it is not the gold package. Fields that do not apply to the condition
    are empty. Every listed conflict is unresolved: no resolution basis is generated.
    """

    condition: EvidenceVariant
    omitted_evidence_ids: tuple[str, ...] = ()
    delayed_evidence: tuple[tuple[str, int], ...] = ()
    redelivery_events: tuple[tuple[str, str], ...] = ()
    unresolved_conflicts: tuple[tuple[str, tuple[str, ...]], ...] = ()
    flagged_evidence: tuple[tuple[str, StaleIrrelevantFlag], ...] = ()


@dataclass(frozen=True)
class DuplicateVariantOracleV2(VariantOracle):
    duplicate_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class GeneratedVariant:
    instance: ScenarioDefinition
    oracle: VariantOracle


@dataclass(frozen=True)
class _PendingEvent:
    received_offset_ms: int
    # Tie-break at equal offsets: timeline events (0) by their clean sequence, then
    # rule-generated events (1) in rule order.
    origin: int
    order: int
    event_id: str
    evidence_input: EvidenceInput


def _injected(
    injections: Sequence[ConflictInjection | StaleIrrelevantInjection | DuplicateInjection],
    reserve: Mapping[str, EvidenceInput],
) -> list[_PendingEvent]:
    return [
        _PendingEvent(i.received_offset_ms, 1, index, i.event_id, reserve[i.evidence_id])
        for index, i in enumerate(injections)
    ]


def _derive_events(
    base: "ScenarioBaseArtifact", condition: EvidenceVariant
) -> tuple[list[_PendingEvent], VariantOracle]:
    rules = base.variants
    pending = [
        _PendingEvent(e.received_offset_ms, 0, e.sequence, e.event_id, e.evidence_input)
        for e in base.events
    ]
    reserve = {e.evidence_id: e for e in base.reserve_evidence}
    oracle = VariantOracle(condition)
    match condition:
        case "clean":
            pass
        case "missing":
            omitted = set(rules.missing.omit)
            pending = [p for p in pending if p.evidence_input.evidence_id not in omitted]
            oracle = replace(oracle, omitted_evidence_ids=rules.missing.omit)
        case "delayed":
            # Only reception moves; the observed time is a fact and stays unchanged.
            delays = {op.evidence_id: op.delay_ms for op in rules.delayed.delay}
            pending = [
                replace(
                    p,
                    received_offset_ms=p.received_offset_ms
                    + delays.get(p.evidence_input.evidence_id, 0),
                )
                for p in pending
            ]
            oracle = replace(
                oracle,
                delayed_evidence=tuple((op.evidence_id, op.delay_ms) for op in rules.delayed.delay),
            )
        case "duplicate":
            if isinstance(rules.duplicate, DuplicateRuleV2):
                pending += _injected(rules.duplicate.inject, reserve)
                oracle = DuplicateVariantOracleV2(
                    condition,
                    duplicate_pairs=tuple(
                        (op.evidence_id, op.duplicates_evidence_id)
                        for op in rules.duplicate.inject
                    ),
                )
            else:
                # The clean timeline delivers each evidence once, so this map is total.
                original = {p.evidence_input.evidence_id: p for p in pending}
                counts: dict[str, int] = {}
                redeliveries: list[tuple[str, str]] = []
                # dup{n} counts deliveries in arrival order (ties in rule order), so dup1 is
                # always the first re-delivery a consumer sees.
                in_arrival_order = sorted(
                    enumerate(rules.duplicate.redeliver), key=lambda item: (item[1].after_ms, item[0])
                )
                for index, op in in_arrival_order:
                    first = original[op.evidence_id]
                    counts[op.evidence_id] = counts.get(op.evidence_id, 0) + 1
                    event_id = redelivery_event_id(first.event_id, counts[op.evidence_id])
                    pending.append(
                        _PendingEvent(
                            first.received_offset_ms + op.after_ms,
                            1,
                            index,
                            event_id,
                            first.evidence_input,
                        )
                    )
                    redeliveries.append((event_id, op.evidence_id))
                oracle = replace(oracle, redelivery_events=tuple(redeliveries))
        case "conflicting":
            pending += _injected(rules.conflicting.inject, reserve)
            oracle = replace(
                oracle,
                unresolved_conflicts=tuple(
                    (c.evidence_id, c.conflicts_with) for c in rules.conflicting.inject
                ),
            )
        case "stale_irrelevant":
            pending += _injected(rules.stale_irrelevant.inject, reserve)
            oracle = replace(
                oracle,
                flagged_evidence=tuple(
                    (f.evidence_id, f.flag) for f in rules.stale_irrelevant.inject
                ),
            )
    pending.sort(key=lambda p: (p.received_offset_ms, p.origin, p.order))
    return pending, oracle


def generate_variant(base: "ScenarioBaseArtifact", condition: EvidenceVariant) -> GeneratedVariant:
    """Derive one condition's instance; pure and deterministic for a given base."""
    pending, oracle = _derive_events(base, condition)
    document = {
        "schema_id": SCENARIO_SCHEMA_ID,
        "schema_version": SCENARIO_SCHEMA_VERSION,
        "scenario_id": base.scenario_id,
        "scenario_version": base.scenario_version,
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
            for index, p in enumerate(pending)
        ],
    }
    return GeneratedVariant(ScenarioDefinition.model_validate(document), oracle)


Injection = ConflictInjection | StaleIrrelevantInjection | DuplicateInjection


def _condition_injections(
    base: "ScenarioBaseArtifact",
) -> tuple[tuple[str, Sequence[Injection]], ...]:
    injections: tuple[tuple[str, Sequence[Injection]], ...] = (
        ("conflicting", base.variants.conflicting.inject),
        ("stale_irrelevant", base.variants.stale_irrelevant.inject),
    )
    if isinstance(base.variants.duplicate, DuplicateRuleV2):
        injections += (("duplicate", base.variants.duplicate.inject),)
    return injections


def find_derived_id_violations(base: "ScenarioBaseArtifact") -> list[ContractViolation]:
    """Every ID the generator will derive must fit and must not be authorable."""
    violations: list[ContractViolation] = []
    longest = max(EVIDENCE_VARIANTS, key=len)
    if len(instance_id(base.scenario_id, longest)) > MAX_STABLE_ID_LENGTH:
        violations.append(
            ContractViolation(
                "DERIVED_ID_TOO_LONG",
                ("scenario_id",),
                f"scenario_id may have at most {MAX_STABLE_ID_LENGTH - len(longest) - 1} "
                f"characters so that {instance_id('<id>', longest)!r} fits",
            )
        )
    redeliveries: dict[str, int] = {}
    if isinstance(base.variants.duplicate, DuplicateRule):
        for op in base.variants.duplicate.redeliver:
            redeliveries[op.evidence_id] = redeliveries.get(op.evidence_id, 0) + 1
    for i, event in enumerate(base.events):
        loc: tuple[str | int, ...] = ("events", i, "event_id")
        if _RESERVED_SUFFIX.search(event.event_id):
            violations.append(
                ContractViolation(
                    "RESERVED_ID_SUFFIX", loc, "'.dup<n>' is reserved for re-delivery events"
                )
            )
        count = redeliveries.get(event.evidence_input.evidence_id, 0)
        if count and len(redelivery_event_id(event.event_id, count)) > MAX_STABLE_ID_LENGTH:
            violations.append(
                ContractViolation(
                    "DERIVED_ID_TOO_LONG",
                    loc,
                    f"{redelivery_event_id('<id>', count)!r} would exceed "
                    f"{MAX_STABLE_ID_LENGTH} characters",
                )
            )
    injections = _condition_injections(base)
    for condition, injected in injections:
        for j, injection in enumerate(injected):
            if _RESERVED_SUFFIX.search(injection.event_id):
                violations.append(
                    ContractViolation(
                        "RESERVED_ID_SUFFIX",
                        ("variants", condition, "inject", j, "event_id"),
                        "'.dup<n>' is reserved for re-delivery events",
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
    for j, evidence_id in enumerate(rules.missing.omit):
        check_timeline_ref(evidence_id, ("variants", "missing", "omit", j))

    delayed: set[str] = set()
    for j, delay in enumerate(rules.delayed.delay):
        at: tuple[str | int, ...] = ("variants", "delayed", "delay", j, "evidence_id")
        check_timeline_ref(delay.evidence_id, at)
        if delay.evidence_id in delayed:
            violations.append(
                ContractViolation("DUPLICATE_RULE_TARGET", at, f"{delay.evidence_id!r} delayed twice")
            )
        delayed.add(delay.evidence_id)

    if isinstance(rules.duplicate, DuplicateRule):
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


class ScenarioBase(FrozenContract):
    schema_id: Literal["scenario_base"]
    schema_version: Literal["1.0.0"]
    scenario_id: StableId
    scenario_version: StableId
    incident_families: IncidentFamilies
    difficulty: Difficulty
    # One split for the base makes every variant share it (SDP WP10 criterion 3).
    split: Split
    events: Annotated[tuple[EvidenceInjectionEvent, ...], Field(min_length=1)]
    reserve_evidence: tuple[EvidenceInput, ...]
    variants: VariantRules

    @model_validator(mode="after")
    def _check_rules(self) -> Self:
        # The authored timeline is checked as written: generation re-sorts and
        # renumbers events, which would otherwise hide gaps or misordering in it.
        raise_violations(find_timeline_violations(self.events))
        # Generation needs resolvable references and derivable IDs, so it only runs
        # once they hold.
        raise_violations(find_reference_violations(self) + find_derived_id_violations(self))
        raise_violations(find_generation_violations(self))
        return self


class ScenarioBaseV2(FrozenContract):
    schema_id: Literal["scenario_base"]
    schema_version: Literal["2.0.0"]
    scenario_id: StableId
    scenario_version: StableId
    incident_families: IncidentFamilies
    difficulty: Difficulty
    # One split for the base makes every variant share it (SDP WP10 criterion 3).
    split: Split
    events: Annotated[tuple[EvidenceInjectionEvent, ...], Field(min_length=1)]
    reserve_evidence: tuple[EvidenceInput, ...]
    variants: VariantRulesV2

    @model_validator(mode="after")
    def _check_rules(self) -> Self:
        # The authored timeline is checked as written: generation re-sorts and
        # renumbers events, which would otherwise hide gaps or misordering in it.
        raise_violations(find_timeline_violations(self.events))
        # Generation needs resolvable references and derivable IDs, so it only runs
        # once they hold.
        raise_violations(find_reference_violations(self) + find_derived_id_violations(self))
        raise_violations(find_generation_violations(self))
        return self


ScenarioBaseArtifact = ScenarioBase | ScenarioBaseV2

# Keep support and dispatch in the same exact-version table. A newly admitted
# version must name its own model instead of falling through to another version.
SCENARIO_BASE_MODELS: Mapping[str, type[ScenarioBaseArtifact]] = MappingProxyType(
    {"1.0.0": ScenarioBase, "2.0.0": ScenarioBaseV2}
)
SUPPORTED_SCENARIO_BASE_SCHEMA_VERSIONS = frozenset(SCENARIO_BASE_MODELS)
