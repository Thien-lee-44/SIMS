"""Scoped Gemini tool exposure for application-owned source episodes (opt-in r4).

This is transport admission, not decision policy: no scenario names, expected
terminals, model responses, or gold labels are inspected. The application's SOP
and DT tools still evaluate evidence and enforce source/State permissions.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolExposure:
    """Wire declarations permitted on this call, and optional provider call mode."""

    aliases: tuple[str, ...]
    force_alias: str | None = None


def _complete_current_sop(document: Mapping[str, object]) -> bool:
    """True only if every installed SOP has a current-State evaluation.

    A stale or differently scoped evaluation cannot substitute for a fresh one.
    Evaluation content is not interpreted as permission or step applicability.
    """
    material = document.get("source_material")
    if not isinstance(material, dict):
        return False
    selection = material.get("selection")
    if not isinstance(selection, dict) or not isinstance(selection.get("state"), dict):
        return False
    current = selection["state"]
    sops = material.get("sops")
    evaluations = material.get("evaluations")
    if not isinstance(sops, list) or not sops or not isinstance(evaluations, list):
        return False
    required: set[tuple[str, str]] = set()
    for sop in sops:
        if not isinstance(sop, dict) or not isinstance(sop.get("sop_id"), str) or not isinstance(sop.get("sop_data_version"), str):
            return False
        required.add((sop["sop_id"], sop["sop_data_version"]))
    covered: set[tuple[str, str]] = set()
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            continue
        inp = evaluation.get("input")
        if not isinstance(inp, dict) or inp.get("state") != current:
            continue
        sources = inp.get("sop_sources")
        if not isinstance(sources, list):
            continue
        # A DT-aware SOP result must actually reference the current selected
        # DT contexts. A pre-DT evaluation cannot silently become DT-grounded.
        contexts = material.get("contexts", [])
        if not isinstance(contexts, list):
            continue
        expected_contexts = {item["context_id"] for item in contexts
                             if isinstance(item, dict) and isinstance(item.get("context_id"), str)}
        if len(expected_contexts) != len(contexts):
            continue
        seen_contexts = inp.get("dt_contexts")
        if expected_contexts and (not isinstance(seen_contexts, list)
                or not expected_contexts.issubset({item.get("context_id") for item in seen_contexts
                                                   if isinstance(item, dict)})):
            continue
        for ref in sources:
            if isinstance(ref, dict) and isinstance(ref.get("sop_id"), str) and isinstance(ref.get("sop_data_version"), str):
                covered.add((ref["sop_id"], ref["sop_data_version"]))
    return bool(required) and required.issubset(covered)


def exposed_tools(
    *, document: Mapping[str, object], role: str | None,
    allowed_tools: Sequence[tuple[str, str]], has_source_denial: bool = False,
) -> ToolExposure:
    """Expose ordered source prerequisites within application-owned budgets.

    DT (if selected) is read BEFORE SOP so the current SOP evaluation can
    consume the DT context. SOP is always evaluated from actual controlled
    sources; DT never supplies operator authority. No scenario name or expected
    answer is consulted. This is one-attempt per prerequisite, not a retry loop.
    """
    ordered = sorted(allowed_tools)
    names = {identity: f"tool_{index}" for index, identity in enumerate(ordered)}
    aliases = tuple(names[v] for v in ordered)
    dt = ("source.dt.retrieve", "1.0.0")
    sop = ("source.sop.evaluate", "1.0.0")
    if has_source_denial:
        return ToolExposure(())
    budget = document.get("owned_role_budget")
    if budget is not None:
        if not isinstance(budget, dict):
            return ToolExposure(())
        rounds = budget.get("consumed_tool_rounds")
        maximum = budget.get("maximum_tool_rounds")
        remaining = budget.get("remaining_model_calls")
        if (type(rounds) is not int or type(maximum) is not int
                or type(remaining) is not int or maximum <= 0
                or remaining <= 0 or rounds < 0 or rounds >= maximum):
            return ToolExposure(())
    if role == "sop_context_retrieval" and isinstance(budget, dict):
        resources = document.get("source_resources")
        material = document.get("source_material")
        if not isinstance(resources, dict) or not isinstance(material, dict):
            return ToolExposure(())
        if _complete_current_sop(document):
            return ToolExposure(())  # No redundant reads, stale findings still fail gates.
        rounds = budget["consumed_tool_rounds"]
        wants_dt = bool(resources.get("dt")) and dt in names
        if wants_dt and material.get("contexts") == [] and rounds == 0:
            # The SOP evaluator must see any selected DT context, rather than
            # evaluating first and receiving DT only after the decision is made.
            return ToolExposure((names[dt],), names[dt])
        if resources.get("sop") and sop in names and rounds == (1 if wants_dt else 0):
            return ToolExposure((names[sop],), names[sop])
        return ToolExposure(())  # Bounded attempt exhausted or stale source.
    if role is None:
        scope = document.get("current_source_scope")
        inp = document.get("reasoning_input")
        resources = inp.get("source_resources") if isinstance(inp, dict) else None
        if not isinstance(scope, dict) or not isinstance(resources, dict):
            # An unscoped B1/B2 source call is never an authorization.
            return ToolExposure(tuple(alias for ident, alias in names.items()
                                      if not ident[0].startswith("source.")))
        source_keys = {"source.dt.retrieve": "dt", "source.sop.evaluate": "sop",
                       "source.sop.missing": "sop"}
        remaining = {ident[0]: _remaining_source_ids(document, role, ident[0],
                      resources.get(source_keys[ident[0]]))
                     for ident in ordered if ident[0] in source_keys}
        visible = tuple(names[ident] for ident in ordered
                        if ident[0] not in source_keys or remaining.get(ident[0]))
        transcript = document.get("within_run_tool_transcript")
        if not isinstance(transcript, list):
            return ToolExposure(tuple(alias for ident, alias in names.items()
                                      if ident[0] not in source_keys))
        visited, uncertain = _single_agent_source_attempts(document)
        if (len(transcript) < 8 and remaining.get(dt[0])
                and scope.get("digital_twin_contexts") == []
                and not visited.get(sop[0]) and sop[0] not in uncertain):
            return ToolExposure(visible, names[dt])
        if (len(transcript) < 8 and remaining.get(sop[0])
                and not remaining.get(dt[0])
                and document.get("available_sop_steps") == []):
            return ToolExposure(visible, names[sop])
        return ToolExposure(visible)
    return ToolExposure(aliases)



def constrain_source_resource_ids(
    *, document: Mapping[str, object], role: str | None,
    functions: list[dict[str, object]], aliases: Mapping[str, tuple[str, str]],
) -> list[dict[str, object]]:
    """Narrow provider function-call IDs to application-selected source resources.

    This changes wire schema, not tool permission, source results, SOP judgment
    or State acceptance. Invalid or unscoped declarations fail closed.
    """
    selected: object = document.get("source_resources")
    if role is None:
        reasoning = document.get("reasoning_input")
        selected = reasoning.get("source_resources") if isinstance(reasoning, dict) else None
    scope = selected if isinstance(selected, dict) else {}
    safe: list[dict[str, object]] = []
    source_ids = {"source.dt.retrieve": "dt", "source.sop.evaluate": "sop", "source.sop.missing": "sop"}
    for func in functions:
        alias = func.get("name")
        identity = aliases.get(alias) if isinstance(alias, str) else None
        key = source_ids.get(identity[0]) if identity else None
        if key is None:
            safe.append(func)
            continue
        values = _remaining_source_ids(document, role, identity[0], scope.get(key))
        if not values:
            continue
        schema = func.get("parametersJsonSchema")
        if not isinstance(schema, dict):
            continue
        properties = schema.get("properties")
        required = schema.get("required")
        if (schema.get("type") != "object" or not isinstance(properties, dict)
                or not isinstance(required, list) or "resource_id" not in required
                or not isinstance(properties.get("resource_id"), dict)
                or properties["resource_id"].get("type") != "string"):
            continue
        existing = properties["resource_id"].get("enum")
        permitted = (list(values) if existing is None else
                     [v for v in values if isinstance(existing, list) and v in existing])
        if not permitted:
            continue
        selected_property = dict(properties["resource_id"])
        selected_property["enum"] = permitted
        constrained = dict(func)
        constrained["parametersJsonSchema"] = dict(schema)
        constrained["parametersJsonSchema"]["properties"] = dict(properties)
        constrained["parametersJsonSchema"]["properties"]["resource_id"] = selected_property
        safe.append(constrained)
    return safe


def _single_agent_source_attempts(document: Mapping[str, object]) -> tuple[dict[str, set[str]], set[str]]:
    """Read actual owned source attempts, never model self-report.

    A source ID is attempted at most once in one B1/B2 episode. An explicit
    new episode is needed to retry or work from an independently new scope.
    """
    import json

    events = document.get("within_run_tool_transcript")
    if not isinstance(events, list):
        # Source-identifier scoping is independently testable without history;
        # dispatch admission refuses missing history.
        return {}, set()
    visited: dict[str, set[str]] = {}
    uncertain: set[str] = set()
    tracked = {"source.dt.retrieve", "source.sop.evaluate", "source.sop.missing"}
    for event in events:
        if not isinstance(event, dict):
            uncertain.update(tracked)
            continue
        tool = event.get("tool")
        if not isinstance(tool, dict):
            continue  # App update observation, not a separate source dispatch.
        name = tool.get("name")
        if name not in tracked:
            continue
        try:
            args = json.loads(tool["arguments_json"])
        except (KeyError, TypeError, ValueError):
            uncertain.add(name)
            continue
        identifier = args.get("resource_id") if isinstance(args, dict) else None
        if not isinstance(identifier, str) or not identifier.strip():
            uncertain.add(name)
            continue
        visited.setdefault(name, set()).add(identifier)
    return visited, uncertain


def _remaining_source_ids(document: Mapping[str, object], role: str | None,
                          name: str, resources: object) -> list[str]:
    if not isinstance(resources, list) or not resources or len(resources) > 8:
        return []
    if any(not isinstance(v, str) or not v.strip() or len(v) > 128 for v in resources):
        return []
    if len(set(resources)) != len(resources):
        return []
    if role is not None:
        return list(resources)  # B3/B4 use separate owned role tool rounds.
    visited, uncertain = _single_agent_source_attempts(document)
    if name in uncertain:
        return []
    return [value for value in resources if value not in visited.get(name, set())]
