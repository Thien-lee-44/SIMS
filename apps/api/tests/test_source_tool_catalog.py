from incident_platform.experiments.source_tool_model import (
    SOURCE_TOOL_DECLARATIONS,
    source_tool_operation,
    source_tool_resource_kind,
)


def test_catalog_keeps_exact_declaration_order_and_source_mapping() -> None:
    assert [
        (
            tool.name,
            tool.version,
            source_tool_operation(tool.name),
            source_tool_resource_kind(tool.name),
        )
        for tool in SOURCE_TOOL_DECLARATIONS
    ] == [
        ("source.dt.retrieve", "1.0.0", "dt_retrieve", "dt"),
        ("source.sop.evaluate", "1.0.0", "sop_evaluate", "sop"),
        ("source.sop.missing", "1.0.0", "sop_missing", "sop"),
    ]


def test_unknown_name_has_no_source_operation_or_family() -> None:
    assert source_tool_operation("source.sop.other") is None
    assert source_tool_resource_kind("source.sop.other") is None
