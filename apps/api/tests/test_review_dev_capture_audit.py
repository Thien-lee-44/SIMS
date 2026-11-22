"""Offline smoke checks for DEV capture audit; no real HTTP or DB."""
import importlib.util
import json
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review_dev_capture_audit.py"


def test_retained_capture_audit_reports_contract_not_accuracy(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("review_dev_capture_audit", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    name = "campaign/clean/cell-02-B1-without_dt/http/call-a"
    archive = tmp_path / "campaign.zip"
    files = {
        "campaign/comparison-final.json": {"overall": {"planned_cells": 24, "valid_terminal_cells": 11}},
        "campaign/provisional-final.json": {
            "overall": {"provisional_contract_agreement_count": 0},
            "approved_gold": False, "semantic_accuracy": None,
        },
        name + "/capture.json": {"status_code": 200},
        name + "/inference-request.json": {"context": {"role": None}},
        name + "/provider-request.json": {"contents": [{"parts": [{"text": "{}"}]}]},
        name + "/provider-response.bin": {
            "candidates": [{"content": {"parts": [{"text": "```json\n" + json.dumps({"ok": True}) + "\n```"}]}}]
        },
    }
    with zipfile.ZipFile(archive, "w") as z:
        for path, value in files.items():
            z.writestr(path, json.dumps(value))
    with zipfile.ZipFile(archive) as z:
        result = module.audit(z)
    assert result["provider_calls"] == 0 and result["database_access"] is False
    assert result["planned_cells"] == 24 and result["valid_terminal_cells"] == 11
    assert result["approved_gold"] is False and result["semantic_accuracy"] is None
    assert result["capture_counts"]["fenced_responses"] == 1
    assert result["capture_counts"].get("invalid_json_responses", 0) == 0
