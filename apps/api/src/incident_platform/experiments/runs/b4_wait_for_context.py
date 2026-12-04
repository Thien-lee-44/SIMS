"""Choose when B4 should read incident context."""

import re

from pydantic import JsonValue

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.contracts.run_names import b4_suite_suffix
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.runs.check_reported_locations import (
    build_reported_location_coverage,
)
from incident_platform.experiments.sources.source_reads import (
    CaseSourceRead,
    CaseSourceReader,
    _state_map_reference,
)
from incident_platform.inference.model import CALL_COMPLETED, SourceToolKind
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.roles.source_role_records import ObservedRoleRound
from incident_platform.sop.location_models import StateCaseSopEvaluation
from incident_platform.state.binding import StateBinding

VERSION = "read-locations-before-sop"
MARKER = "-ds"
FIELD = "b4_deferred_sop"
_SUITE = re.compile(r"^(?:[0-9a-f]{21}-ds|[0-9a-f]{18}-ds-c1)(?:-|$)")


def enabled(suite: str) -> bool:
    return _SUITE.match(b4_suite_suffix(suite)) is not None


def eligible_resources(
    records: tuple[AnyEvidenceRecord, ...], sources: CaseSourceReader, *, capacity: int,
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
    if role == ROLE_SOP_CONTEXT_RETRIEVAL:
        hint = (
            "Look up each listed Digital Twin source once before finishing this role. "
            "The planning role will check the SOP. Return a role response with an empty "
            "proposals list so that the current incident state and saved tool results still match."
        )
    elif role == ROLE_PLANNING:
        hint = (
            "If the SOP tool result does not include all the listed Digital Twin sources, "
            "call source.sop.evaluate on sop-main before returning a plan. Repeating a Digital Twin search does not check the SOP. "
            "Report missing facts and hand off as usual. The Digital Twin shows how places and equipment are connected. Use incident evidence to check what happened."
        )
    else:
        return None
    return {"version": VERSION, "resources": list(resources), "guidance": hint}


def read_deferred_resources(round_: ObservedRoleRound) -> tuple[str, ...]:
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


def matches_saved_call(
    receipt: CaseSourceRead, *, sources: CaseSourceReader, basis: StateBinding,
    trace_id: str, rounds: tuple[ObservedRoleRound, ...], role: str, tool_name: str,
) -> bool:
    ctx = receipt.context
    source_details = sources.binding
    if receipt.receipt_id not in sources.delivered_receipt_ids or receipt.basis != StateOutputBasis(kind="state", state=basis):
        return False
    if (ctx.run_id, ctx.incident_id, ctx.trace_id, ctx.state_version, ctx.role) != (
        basis.run_id, basis.incident_id, trace_id, basis.state_version, role,
    ) or (receipt.case_id, receipt.dt_mode, receipt.source_profile_sha256) != (
        source_details.case_id, source_details.dt_mode, source_details.source_profile_sha256,
    ):
        return False
    for round_ in rounds:
        if round_.role_id != role or round_.after != basis:
            continue
        for call_record in round_.calls:
            if call_record.request.context != ctx or call_record.result is None or call_record.result.status != CALL_COMPLETED:
                continue
            for tool in call_record.result.tool_requests:
                if tool.declaration.key != (tool_name, SourceToolKind.CASE):
                    continue
                try:
                    if strict_json_loads(tool.arguments_json) == {"resource_id": receipt.observation.resource_id}:
                        return True
                except InvalidJsonError:
                    continue
    return False


def evaluation_includes(evaluation: StateCaseSopEvaluation, contexts: tuple[DtContext, ...]) -> bool:
    selected = tuple((claim.context, claim.query) for claim in evaluation.selection.contexts)
    return bool(contexts) and all((_state_map_reference(item), item.query.to_graph_query()) in selected for item in contexts)


async def authenticated_contexts(
    sources: CaseSourceReader, basis: StateBinding, trace_id: str,
    retrieval_rounds: tuple[ObservedRoleRound, ...], ids: tuple[str, ...],
) -> tuple[DtContext, ...]:
    matched = {}
    queries = {row.resource_id: row.query for row in sources.source_profile.digital_twin}
    for receipt in sources.source_receipts:
        observation = receipt.observation
        value = observation.artifact
        key = observation.resource_id
        if (key not in ids or observation.operation != READ_DIGITAL_TWIN or not isinstance(value, DtContext)
                or value.query.to_graph_query() != queries.get(key)
                or not matches_saved_call(receipt, sources=sources, basis=basis, trace_id=trace_id,
                                          rounds=retrieval_rounds, role=ROLE_SOP_CONTEXT_RETRIEVAL,
                                          tool_name=DIGITAL_TWIN_SOURCE_TOOL)):
            continue
        if key in matched or await sources.verify_receipt(receipt.receipt_id) != receipt:
            return ()
        matched[key] = value
    return tuple(matched[key] for key in ids) if set(matched) == set(ids) else ()


async def authenticated_sop(
    sources: CaseSourceReader, basis: StateBinding, trace_id: str,
    rounds: tuple[ObservedRoleRound, ...], contexts: tuple[DtContext, ...],
) -> bool:
    for receipt in sources.source_receipts:
        observation = receipt.observation
        value = observation.artifact
        if (observation.operation == CHECK_SOP and isinstance(value, StateCaseSopEvaluation)
                and evaluation_includes(value, contexts)
                and matches_saved_call(receipt, sources=sources, basis=basis, trace_id=trace_id,
                                       rounds=rounds, role=ROLE_PLANNING, tool_name=SOP_CHECK_TOOL)
                and await sources.verify_receipt(receipt.receipt_id) == receipt):
            return True
    return False
