"""Read-only diagnostic summary of retained review DEV HTTP capture ZIPs.

This tool never dispatches, connects to a database, or reads API keys. It does not
turn valid JSON, a 200 response or a terminal handoff into semantic accuracy.
"""
import argparse
import json
import re
import zipfile
from collections import Counter

def audit(archive: zipfile.ZipFile) -> dict[str, object]:
    summary = json.loads(archive.read("campaign/comparison-final.json"))
    provisional = json.loads(archive.read("campaign/provisional-final.json"))
    names = set(archive.namelist())
    counts: Counter[str] = Counter()
    failures: list[dict[str, object]] = []
    for name in sorted(names):
        if not name.endswith("/provider-response.bin") or "/http/" not in name:
            continue
        parent = name.rsplit("/", 1)[0]
        counts["captured_calls"] += 1
        response = json.loads(archive.read(name))
        capture = json.loads(archive.read(parent + "/capture.json"))
        request = json.loads(archive.read(parent + "/inference-request.json"))
        provider_request = json.loads(archive.read(parent + "/provider-request.json"))
        if capture.get("status_code") != 200:
            counts["non_200_calls"] += 1
        parts = response.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        if any(isinstance(part, dict) and "functionCall" in part for part in parts):
            counts["native_tool_call_responses"] += 1
            continue
        raw = "".join(part["text"] for part in parts if isinstance(part, dict)
                      and isinstance(part.get("text"), str) and not part.get("thought"))
        raw = raw.strip()
        if raw.startswith("```"):
            counts["fenced_responses"] += 1
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
            raw = re.sub(r"\s*```\s*$", "", raw).strip()
        try:
            document = json.loads(raw)
        except (TypeError, ValueError):
            counts["invalid_json_responses"] += 1
            failures.append({"capture":parent, "kind":"invalid_json"})
            continue
        role = request.get("context", {}).get("role")
        if role and role != "verification" and isinstance(document, dict) and document.get("schema_id") == "neutral_verifier_judgments":
            counts["wrong_role_envelopes"] += 1
            failures.append({"capture":parent, "kind":"wrong_role"})
        try:
            projected = json.loads(provider_request["contents"][0]["parts"][0]["text"])
            schema = projected.get("response_body_schema")
        except (ValueError, KeyError, IndexError, TypeError):
            schema = None
        if schema:
            try:
                from jsonschema import Draft202012Validator
            except ImportError:
                counts["schema_checks_skipped"] += 1
                continue
            errors = list(Draft202012Validator(schema).iter_errors(document))
            if errors:
                counts["schema_invalid_responses"] += 1
                failures.append({"capture":parent, "kind":"schema_invalid",
                                 "violations":[{"path":"/".join(map(str, error.absolute_path)) or "$",
                                                "keyword":error.validator} for error in errors[:10]]})
    return {
        "read_only": True, "provider_calls": 0, "database_access": False,
        "planned_cells":summary["overall"]["planned_cells"],
        "valid_terminal_cells":summary["overall"]["valid_terminal_cells"],
        "provisional_contract_agreements":provisional["overall"]["provisional_contract_agreement_count"],
        "approved_gold":provisional["approved_gold"], "semantic_accuracy":provisional["semantic_accuracy"],
        "capture_counts":dict(counts), "failures":failures,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Path to a retained campaign ZIP")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        print(json.dumps(audit(z), indent=2))

if __name__ == "__main__":
    main()
