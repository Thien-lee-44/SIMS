"""Check verifier source selections against the exact reviewed claims."""

import json
from copy import deepcopy

import pytest
from output_test_data import make_test_output
from pydantic import ValidationError

from incident_platform.agents.verification_source_choices import (
    checked_claim_sources,
    load_verification_source_reply,
)


def _example():
    example = make_test_output()
    basis = example.output["basis"]["state"]
    actions = example.output["proposed_actions"]
    original = actions[0]
    source_material = json.dumps({
        "claims": json.dumps([
            {"claim_id": "action", "original": original},
            {"claim_id": "summary", "original": original},
        ]),
    })
    return source_material, original, {
        "schema_id": "role_reply_with_source_ids",
        "role_id": "verification",
        "role_profile": "fixed_roles_with_source_tools",
        "basis": basis,
        "reason": "The checked sources support the measured claim.",
        "proposals": [],
        "payload": None,
        "claim_checks": [
            {"claim_id": claim, "status": "supported", "reason": "The cited source supports it.",
             "source_ids": [source["source_id"] for source in sources]}
            for claim, sources in checked_claim_sources(source_material).items()
        ],
    }


def test_verifier_selects_original_sop_and_evidence_without_rewriting() -> None:
    material, original, reply = _example()
    checked = load_verification_source_reply(json.dumps(reply), material)
    for check in checked.claim_checks:
        references = check.model_dump(mode="json")
        assert references["evidence_refs"] == original["evidence_refs"]
        assert references["sop_refs"] == original["sop_refs"]
        assert references["digital_twin_refs"] == original["digital_twin_refs"]
    assert original["sop_refs"]
    assert checked.basis.model_dump(mode="json") == reply["basis"]


@pytest.mark.parametrize("fault", ["duplicate_source", "other_claim", "unknown_source",
                                    "repeated_claim", "absent_claim", "full_reference", "evidence_id_as_selector"])
def test_verifier_refuses_invalid_or_unscoped_selections(fault: str) -> None:
    material, original, reply = _example()
    first, second = reply["claim_checks"]
    if fault == "duplicate_source":
        first["source_ids"].append(first["source_ids"][0])
    elif fault == "other_claim":
        first["source_ids"] = deepcopy(second["source_ids"])
    elif fault == "unknown_source":
        first["source_ids"] = ["not_supplied"]
    elif fault == "repeated_claim":
        second["claim_id"] = first["claim_id"]
    elif fault == "absent_claim":
        reply["claim_checks"].pop()
    elif fault == "evidence_id_as_selector":
        first["source_ids"] = [original["evidence_refs"][0]["evidence_id"]]
    elif fault == "full_reference":
        first["sop_refs"] = original["sop_refs"]
    with pytest.raises((ValueError, ValidationError)):
        load_verification_source_reply(json.dumps(reply), material)
