"""Non-operational source-contract fixtures: no real SOP, grant or building facts."""

# Malformed wire values are deliberate in boundary tests, so fixture dictionaries use Any.
from typing import Any

Doc = dict[str, Any]


def synthetic_sop_document() -> Doc:
    """Exercise declarations/AST shapes without claiming an accepted SOP corpus."""
    return {
        "schema_id": "sop_definition",
        "schema_version": "1.0.0",
        "sop_id": "synthetic-sop",
        "sop_data_version": "synthetic-r1",
        "incident_family": "fire_smoke",
        "title": "NON-OPERATIONAL synthetic source contract",
        "description": "Only schema references and canonical identity are under test.",
        "provenance": [
            {"source_id": "synthetic-author", "source_revision": "r1", "record_ref": "test:a"},
            {"source_id": "synthetic-review", "source_revision": "r1", "record_ref": "test:b"},
        ],
        "steps": [
            {
                "step_id": "step-a",
                "description": "A synthetic predicate container, not an operating instruction.",
                "requirements": [
                    {
                        "requirement_id": "req-boolean",
                        "kind": "evidence",
                        "question": "What is the synthetic boolean value?",
                        "required_by": "Synthetic schema validation only.",
                        "mandatory": False,
                        "value_type": {"kind": "boolean"},
                        "source_specs": [
                            {
                                "kind": "evidence_field",
                                "source_id": "synthetic-a",
                                "payload_path": ["samples", 0, "flag"],
                                "value_encoding": "scalar",
                            },
                            {
                                "kind": "evidence_field",
                                "source_id": "synthetic-b",
                                "payload_path": ["flag"],
                                "value_encoding": "tagged_fact",
                            },
                        ],
                        "candidate_source_or_tool_ids": ["synthetic-tool-b", "synthetic-tool-a"],
                    },
                    {
                        "requirement_id": "req-enum",
                        "kind": "context",
                        "question": "What is the synthetic enum value?",
                        "required_by": "Synthetic enum declaration only.",
                        "mandatory": True,
                        "value_type": {"kind": "enum", "allowed_values": ["beta", "alpha"]},
                        "source_specs": [
                            {
                                "kind": "dt_attribute",
                                "entity_id": "synthetic-entity",
                                "attribute_id": "synthetic-mode",
                            }
                        ],
                        "candidate_source_or_tool_ids": [],
                    },
                    {
                        "requirement_id": "req-authority",
                        "kind": "authority",
                        "question": "Is the synthetic authority declaration present?",
                        "required_by": "No grant is supplied or verified by this fixture.",
                        "mandatory": True,
                        "value_type": {"kind": "boolean"},
                        "source_specs": [
                            {"kind": "operator_grant", "authority_id": "synthetic-authority"}
                        ],
                        "candidate_source_or_tool_ids": [],
                    },
                ],
                "applicability": {
                    "op": "all",
                    "operands": [
                        {"op": "equals", "requirement_id": "req-boolean", "expected": False},
                        {
                            "op": "any",
                            "operands": [
                                {"op": "literal", "value": True},
                                {
                                    "op": "not",
                                    "operand": {
                                        "op": "equals",
                                        "requirement_id": "req-enum",
                                        "expected": "alpha",
                                    },
                                },
                            ],
                        },
                        {"op": "equals", "requirement_id": "req-authority", "expected": True},
                    ],
                },
                "action_templates": [
                    {"action_template_id": "template-b", "description": "Synthetic template B."},
                    {"action_template_id": "template-a", "description": "Synthetic template A."},
                ],
                "transitions": [
                    {
                        "transition_id": "transition-b",
                        "target_step_id": "step-b",
                        "condition": {
                            "op": "equals",
                            "requirement_id": "req-boolean",
                            "expected": False,
                        },
                    },
                    {
                        "transition_id": "transition-a",
                        "target_step_id": "step-a",
                        "condition": {"op": "literal", "value": True},
                    },
                ],
            },
            {
                "step_id": "step-b",
                "description": "A synthetic unconditional step, not a procedure action.",
                "requirements": [],
                "applicability": {"op": "literal", "value": False},
                "action_templates": [],
                "transitions": [
                    {
                        "transition_id": "back",
                        "target_step_id": "step-a",
                        "condition": {"op": "literal", "value": True},
                    }
                ],
            },
        ],
    }


def minimal_sop_document() -> Doc:
    return {
        "schema_id": "sop_definition",
        "schema_version": "1.0.0",
        "sop_id": "synthetic-minimal",
        "sop_data_version": "r1",
        "incident_family": "equipment_utility",
        "title": "Non-operational",
        "description": "Synthetic.",
        "provenance": [{"source_id": "test", "source_revision": "r1", "record_ref": "test:source"}],
        "steps": [
            {
                "step_id": "step",
                "description": "Synthetic.",
                "requirements": [],
                "applicability": {"op": "literal", "value": True},
                "action_templates": [],
                "transitions": [],
            }
        ],
    }


def synthetic_requirement_ref(
    requirement_id: str = "req-boolean", step_id: str = "step-a"
) -> Doc:
    return {
        "kind": "sop_requirement",
        "sop_id": "synthetic-sop",
        "sop_data_version": "synthetic-r1",
        "step_id": step_id,
        "requirement_id": requirement_id,
    }
