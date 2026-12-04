from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.inference.model import SourceToolKind
from incident_platform.tools.source_contracts import (
    SOURCE_TOOL_DECLARATIONS,
    source_tool_operation,
    source_tool_resource_kind,
)


def test_catalog_keeps_exact_declaration_order_and_source_mapping() -> None:
    assert [
        (
            tool.name,
            tool.source_kind,
            source_tool_operation(tool.name),
            source_tool_resource_kind(tool.name),
        )
        for tool in SOURCE_TOOL_DECLARATIONS
    ] == [
        (DIGITAL_TWIN_SOURCE_TOOL, SourceToolKind.INCIDENT, READ_DIGITAL_TWIN, "dt"),
        (SOP_CHECK_TOOL, SourceToolKind.INCIDENT, CHECK_SOP, "sop"),
        (SOP_MISSING_FACTS_TOOL, SourceToolKind.INCIDENT, "sop_missing", "sop"),
    ]


def test_unknown_name_has_no_source_operation_or_family() -> None:
    assert source_tool_operation("source.sop.other") is None
    assert source_tool_resource_kind("source.sop.other") is None
