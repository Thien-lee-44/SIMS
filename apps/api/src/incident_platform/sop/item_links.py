"""Check links between SOP requirements and open questions against saved evaluations."""

from collections.abc import Mapping

from incident_platform.contracts.artifact_references import ArtifactHash
from incident_platform.contracts.errors import INPUT_IDENTITY_MISMATCH
from incident_platform.contracts.procedure_check_codes import (
    INVALID_MISSING_ITEM_LINK,
    UNTRUSTED_SOURCE_CONTEXT,
)
from incident_platform.sop.definition_model import RequirementRef, SopRequirement
from incident_platform.sop.evaluation import hash_sop_evaluation, load_sop_evaluation_json
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    ExistingItemBinding,
    ItemBinding,
)
from incident_platform.sop.source_interfaces import SavedEvaluationHistory, read_source, reject
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState


class _HistoryIndex:
    def __init__(
        self, view: SavedEvaluationHistory, state: IncidentState, evaluation_id: str
    ) -> None:
        self.view = view
        self.state = state
        self.evaluation_id = evaluation_id
        self.state_binding = bind_incident_state(state)
        self.by_requirement: dict[RequirementRef, str] = {}
        self.by_id: dict[str, RequirementRef] = {}
        self._checked_history: dict[bytes, SopEvaluation] = {}
        self._identities: dict[str, ArtifactHash] = {}
        self._bindings: dict[str, dict[RequirementRef, str]] = {}
        self._links: dict[str, dict[RequirementRef, str]] = {}
        self._item_ids: dict[str, frozenset[str]] = {}

    def read(self, raw: bytes | None) -> SopEvaluation:
        if isinstance(raw, bytes) and raw in self._checked_history:
            return self._checked_history[raw]
        artifact = read_source(raw, load_sop_evaluation_json, ("history",))
        evaluation_state = artifact.input.state
        if (evaluation_state.run_id, evaluation_state.incident_id) != (self.state.run_id, self.state.incident_id):
            reject(
                INPUT_IDENTITY_MISMATCH,
                ("history",),
                "saved evaluation crosses run/incident namespace",
            )
        if evaluation_state.state_version > self.state.state_version:
            reject(
                INVALID_MISSING_ITEM_LINK,
                ("history",),
                "saved evaluation is at a future state revision",
            )
        if evaluation_state.state_version == self.state.state_version and evaluation_state != self.state_binding:
            reject(
                INPUT_IDENTITY_MISMATCH,
                ("history",),
                "one state revision cannot have different saved content",
            )
        artifact_hash = hash_sop_evaluation(artifact)
        if (
            artifact.evaluation_id in self._identities
            and self._identities[artifact.evaluation_id] != artifact_hash
        ):
            reject(
                INPUT_IDENTITY_MISMATCH,
                ("history",),
                "one saved evaluation identity has different content",
            )
        if artifact.evaluation_id not in self._identities:
            for binding in artifact.input.item_bindings:
                ref, item_id = binding.requirement_ref, binding.missing_information_id
                if (ref in self.by_requirement and self.by_requirement[ref] != item_id) or (
                    item_id in self.by_id and self.by_id[item_id] != ref
                ):
                    reject(
                        INVALID_MISSING_ITEM_LINK,
                        ("history",),
                        "historical requirement/item identities are not one-to-one",
                    )
                self.by_requirement[ref] = item_id
                self.by_id[item_id] = ref
            self._identities[artifact.evaluation_id] = artifact_hash
            self._bindings[artifact.evaluation_id] = {
                b.requirement_ref: b.missing_information_id for b in artifact.input.item_bindings
            }
            self._item_ids[artifact.evaluation_id] = frozenset(
                self._bindings[artifact.evaluation_id].values()
            )
            self._links[artifact.evaluation_id] = {
                b.requirement_ref: b.missing_information_id for b in artifact.missing_item_links
            }
        if isinstance(raw, bytes):
            self._checked_history[raw] = artifact
        return artifact

    def query(self, binding: ItemBinding) -> None:
        for raw in self.view.for_requirement(binding.requirement_ref):
            artifact = self.read(raw)
            if binding.requirement_ref not in self._bindings[artifact.evaluation_id]:
                reject(
                    UNTRUSTED_SOURCE_CONTEXT,
                    ("history",),
                    "history requirement index returned an unrelated artifact",
                )
        for raw in self.view.for_missing_id(binding.missing_information_id):
            artifact = self.read(raw)
            if binding.missing_information_id not in self._item_ids[artifact.evaluation_id]:
                reject(
                    UNTRUSTED_SOURCE_CONTEXT,
                    ("history",),
                    "history item index returned an unrelated artifact",
                )
        if isinstance(binding, ExistingItemBinding):
            if binding.prior_evaluation.evaluation_id == self.evaluation_id:
                reject(
                    INVALID_MISSING_ITEM_LINK,
                    ("history",),
                    "an explicit prior evaluation must have a different identity",
                )
            prior = self.read(self.view.evaluation_json(binding.prior_evaluation))
            if (
                prior.evaluation_id != binding.prior_evaluation.evaluation_id
                or self._identities[prior.evaluation_id] != binding.prior_evaluation.artifact_hash
            ):
                reject(
                    INPUT_IDENTITY_MISMATCH,
                    ("history",),
                    "prior reference does not match its saved artifact",
                )
            if (
                self._links[prior.evaluation_id].get(binding.requirement_ref)
                != binding.missing_information_id
            ):
                reject(
                    INVALID_MISSING_ITEM_LINK,
                    ("history",),
                    "prior evaluation has no matching emitted item link",
                )


def check_item_bindings(
    inp: EvaluationInput,
    state: IncidentState,
    requirements: Mapping[RequirementRef, SopRequirement],
    history: SavedEvaluationHistory,
    evaluation_id: str,
) -> ArtifactHash | None:
    mandatory = {ref for ref, declaration in requirements.items() if declaration.mandatory}
    supplied = {b.requirement_ref for b in inp.item_bindings}
    if supplied != mandatory or len(supplied) != len(inp.item_bindings):
        reject(
            INVALID_MISSING_ITEM_LINK,
            ("input", "item_bindings"),
            "item bindings must match every targeted mandatory declaration exactly",
        )
    ids = {b.missing_information_id for b in inp.item_bindings}
    if len(ids) != len(inp.item_bindings):
        reject(
            INVALID_MISSING_ITEM_LINK,
            ("input", "item_bindings"),
            "one item identity cannot represent two requirements",
        )
    index = _HistoryIndex(history, state, evaluation_id)
    for binding in inp.item_bindings:
        index.query(binding)
    open_ids = {item.missing_information_id for item in state.mandatory_missing_information}
    for position, binding in enumerate(inp.item_bindings):
        ref, item_id = binding.requirement_ref, binding.missing_information_id
        if (ref in index.by_requirement and index.by_requirement[ref] != item_id) or (
            item_id in index.by_id and index.by_id[item_id] != ref
        ):
            reject(
                INVALID_MISSING_ITEM_LINK,
                ("input", "item_bindings", position),
                "binding changes a historical requirement/item identity",
            )
        if isinstance(binding, ExistingItemBinding):
            if item_id not in open_ids:
                reject(
                    INVALID_MISSING_ITEM_LINK,
                    ("input", "item_bindings", position),
                    "existing typed item is not open in the supplied State",
                )
        elif item_id in open_ids:
            reject(
                INVALID_MISSING_ITEM_LINK,
                ("input", "item_bindings", position),
                "a proposed item identity is already open; exact existing linkage is required",
            )

    return index._identities.get(evaluation_id)
