"""Scoped source-ordering experiment; does not create authority or receipts."""

import re

from pydantic import JsonValue

from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.dev30_reported_location_coverage import build_reported_location_coverage
from incident_platform.experiments.dev30_source_observations import (
    Dev30ObservedSources, Dev30SourceReadReceipt, _state_context_reference,
)
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.observed_role_records import ObservedRoleRound
from incident_platform.sop.location_models import SopEvaluationV2
from incident_platform.state.binding import StateBinding

VERSION = "b4-deferred-sop-r1"
MARKER = "-ds"
FIELD = "b4_deferred_sop"
_SUITE = re.compile(r"^dev30-b4-diagnostic-plan-r1-(?:[0-9a-f]{21}-ds|[0-9a-f]{18}-ds-c1)(?:-|$)")


def enabled(suite: str) -> bool:
    return _SUITE.match(suite) is not None


def eligible_resources(
    records: tuple[AnyEvidenceRecord, ...], sources: Dev30ObservedSources, *, capacity: int,
) -> tuple[str, ...]:
    profile = sources.source_profile
    coverage = build_reported_location_coverage(
        records, tuple((row.resource_id, row.query) for row in profile.digital_twin), (),
        dt_mode=sources.binding.dt_mode, planning_lookup_slots=0,
    )
    rows = coverage["reported_locations"]
    assert isinstance(rows, list)
    if not 1 < len(rows) <= capacity or coverage["invalid_or_unspecified_reported_location_count"]:
        return ()
    ids = tuple(row["unqueried_resource"] for row in rows if isinstance(row, dict))
    if len(ids) != len(rows) or any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids):
        return ()
    return tuple(item for item in ids if isinstance(item, str))


def guidance(role: str, resources: tuple[str, ...]) -> dict[str, JsonValue] | None:
    if not resources:
        return None
    if role == "sop_context_retrieval":
        hint = (
            "Retrieve all listed independently reported DT resources, once each, before completing this role. "
            "SOP is deferred to planning on this scoped route. Return an ordinary role response with zero "
            "proposals so the authenticated State and tool receipts remain current."
        )
    elif role == "planning":
        hint = (
            "If the delivered owned SOP evaluation does not yet include all these DT resources, "
            "call source.sop.evaluate on sop-main before returning a plan. Do not substitute a repeated DT query. "
            "Report unknowns and handoff normally. DT confirms topology, not occurrence."
        )
    else:
        return None
    return {"version": VERSION, "resources": list(resources), "guidance": hint}


def captured_deferral(round_: ObservedRoleRound) -> tuple[str, ...]:
    if not round_.calls or len(round_.calls[0].request.messages) != 2:
        return ()
    message = round_.calls[0].request.messages[1]
    if message.role != "user":
        return ()
    try:
        doc = strict_json_loads(message.content)
    except InvalidJsonError:
        return ()
    marked = doc.get(FIELD) if isinstance(doc, dict) else None
    ids = marked.get("resources") if isinstance(marked, dict) and marked.get("version") == VERSION else None
    if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
        return ()
    return tuple(ids)


def matches_owned_call(
    receipt: Dev30SourceReadReceipt, *, sources: Dev30ObservedSources, basis: StateBinding,
    trace_id: str, rounds: tuple[ObservedRoleRound, ...], role: str, tool_name: str,
) -> bool:
    ctx = receipt.context
    bound = sources.binding
    if receipt.receipt_id not in sources.delivered_receipt_ids or receipt.basis != StateOutputBasis(kind="state", state=basis):
        return False
    if (ctx.run_id, ctx.incident_id, ctx.trace_id, ctx.state_version, ctx.role) != (
        basis.run_id, basis.incident_id, trace_id, basis.state_version, role,
    ) or (receipt.case_id, receipt.dt_mode, receipt.source_profile_sha256) != (
        bound.case_id, bound.dt_mode, bound.source_profile_sha256,
    ):
        return False
    for round_ in rounds:
        if round_.role_id != role or round_.after != basis:
            continue
        for capture in round_.calls:
            if capture.request.context != ctx or capture.result is None or capture.result.status != "completed":
                continue
            for tool in capture.result.tool_requests:
                if (tool.name, tool.version) != (tool_name, "2.0.0"):
                    continue
                try:
                    if strict_json_loads(tool.arguments_json) == {"resource_id": receipt.observation.resource_id}:
                        return True
                except InvalidJsonError:
                    continue
    return False


def evaluation_includes(evaluation: SopEvaluationV2, contexts: tuple[DtContext, ...]) -> bool:
    selected = tuple((claim.context, claim.query) for claim in evaluation.selection.contexts)
    return bool(contexts) and all((_state_context_reference(item), item.query.to_graph_query()) in selected for item in contexts)


async def authenticated_contexts(
    sources: Dev30ObservedSources, basis: StateBinding, trace_id: str,
    retrieval_rounds: tuple[ObservedRoleRound, ...], ids: tuple[str, ...],
) -> tuple[DtContext, ...]:
    matched = {}
    queries = {row.resource_id: row.query for row in sources.source_profile.digital_twin}
    for receipt in sources.source_receipts:
        observation = receipt.observation
        value = observation.artifact
        key = observation.resource_id
        if (key not in ids or observation.operation != "dt_retrieve" or not isinstance(value, DtContext)
                or value.query.to_graph_query() != queries.get(key)
                or not matches_owned_call(receipt, sources=sources, basis=basis, trace_id=trace_id,
                                          rounds=retrieval_rounds, role="sop_context_retrieval",
                                          tool_name="source.dt.retrieve")):
            continue
        if key in matched or await sources.verify_receipt(receipt.receipt_id) != receipt:
            return ()
        matched[key] = value
    return tuple(matched[key] for key in ids) if set(matched) == set(ids) else ()


async def authenticated_sop(
    sources: Dev30ObservedSources, basis: StateBinding, trace_id: str,
    rounds: tuple[ObservedRoleRound, ...], contexts: tuple[DtContext, ...],
) -> bool:
    for receipt in sources.source_receipts:
        observation = receipt.observation
        value = observation.artifact
        if (observation.operation == "sop_evaluate" and isinstance(value, SopEvaluationV2)
                and evaluation_includes(value, contexts)
                and matches_owned_call(receipt, sources=sources, basis=basis, trace_id=trace_id,
                                       rounds=rounds, role="planning", tool_name="source.sop.evaluate")
                and await sources.verify_receipt(receipt.receipt_id) == receipt):
            return True
    return False
