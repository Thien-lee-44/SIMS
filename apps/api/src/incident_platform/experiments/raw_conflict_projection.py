"""Bind raw evidence conflict annotations only to independently selected SOP findings.

This is a loss-of-authority boundary: no model-authored conflict is promoted into
IncidentState. A raw output instead retains independently computed raw findings,
while the original model annotation remains in the captured payload for audit.
"""

from collections.abc import Mapping, Sequence


def project_raw_conflicts(
    *,
    model_conflicts: Sequence[Mapping[str, object]],
    model_raw_findings: Sequence[Mapping[str, object]],
    selected_raw_findings: Sequence[Mapping[str, object]],
    run_id: str,
) -> list[object]:
    """Return no State conflicts only after verifying *every* raw annotation.

    The caller must invoke this for a raw-evidence basis only and use the
    source-verified raw findings as the sole accepted conflict representation.
    No model proposition, conflict ID or evidence selector grants authority.
    """
    if not model_conflicts:
        return []
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("original source run scope is required")
    cited = set()
    for item in model_raw_findings:
        if not isinstance(item, Mapping):
            raise ValueError("invalid raw finding selector")
        key = item.get("evaluation_id"), item.get("step_id"), item.get("requirement_id")
        if not all(isinstance(value, str) and value for value in key):
            raise ValueError("invalid raw finding identity")
        cited.add(key)
    verified_source_sets: list[frozenset[str]] = []
    for item in selected_raw_findings:
        if not isinstance(item, Mapping):
            raise ValueError("invalid selected raw finding")
        evaluation, finding = item.get("evaluation"), item.get("finding")
        if not isinstance(evaluation, Mapping) or not isinstance(finding, Mapping):
            raise ValueError("missing source-verified raw finding")
        key = evaluation.get("evaluation_id"), item.get("step_id"), finding.get("requirement_id")
        if key not in cited:
            continue
        if finding.get("status") != "conflicted" or finding.get("reason_code") != "SOURCE_CONFLICT":
            continue
        sources = finding.get("source_refs")
        if not isinstance(sources, list) or len(sources) < 2:
            continue
        ids: list[str] = []
        for ref in sources:
            if not isinstance(ref, Mapping) or ref.get("kind") != "evidence_field":
                break
            evidence = ref.get("evidence")
            if (not isinstance(evidence, Mapping)
                or evidence.get("run_id") != run_id
                or not isinstance(evidence.get("evidence_id"), str)
                or not evidence["evidence_id"]):
                break
            ids.append(evidence["evidence_id"])
        else:
            if len(set(ids)) == len(ids) and len(ids) >= 2:
                verified_source_sets.append(frozenset(ids))
    seen: set[str] = set()
    used_source_sets: set[frozenset[str]] = set()
    for conflict in model_conflicts:
        if not isinstance(conflict, Mapping):
            raise ValueError("invalid raw conflict annotation")
        identifier, keys = conflict.get("conflict_id"), conflict.get("evidence_ids")
        if (not isinstance(identifier, str) or not identifier or identifier in seen
            or not isinstance(keys, list) or len(keys) < 2
            or any(not isinstance(key, str) or not key for key in keys)
            or len(set(keys)) != len(keys)):
            raise ValueError("raw conflict has ambiguous or invented source IDs")
        seen.add(identifier)
        source_set = frozenset(keys)
        if source_set in used_source_sets or verified_source_sets.count(source_set) != 1:
            raise ValueError("raw conflict is not exactly backed by a unique, selected SOURCE_CONFLICT")
        used_source_sets.add(source_set)
    return []
