"""Write a side-by-side report from saved model responses."""

import html
import json
import os
from argparse import ArgumentParser
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from incident_platform.evaluation.response_review import RESPONSE_REVIEW_SCHEMA
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)

type RunRow = dict[str, Any]
type RunKey = tuple[str, str, int]
type ResultKey = tuple[str, str, int, str] | tuple[str, str, int, str, str]


def read_rows(lines: Iterable[str]) -> Iterator[RunRow]:
    for line in lines:
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict):
                yield value


def run_key(row: RunRow) -> RunKey:
    return (row["baseline"], row["case_id"], row["repetition"])


def index_rows(rows: Iterable[RunRow], *, private: bool) -> dict[ResultKey, RunRow]:
    indexed: dict[ResultKey, RunRow] = {}
    for row in rows:
        key: ResultKey
        if private:
            if row.get("schema_id") != RESPONSE_REVIEW_SCHEMA or "schema_version" in row:
                raise ValueError("Use a supported saved response format.")
            key = (*run_key(row), row["scenario_input_id"], row["condition"])
        else:
            if row.get("kind") != "case_result":
                continue
            key = (*run_key(row), row["condition"])
        if row["condition"] not in (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF) or key in indexed:
            raise ValueError("Unexpected or duplicate result identity; use one original run")
        indexed[key] = row
    return indexed


def show_json(value: object) -> str:
    return "<pre>" + html.escape(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"


def show_result(condition: str, private: RunRow | None, public: RunRow | None) -> str:
    blocks = [f"<h3>Digital Twin {condition}</h3>"]
    if public:
        metrics = {k: public[k] for k in (
            "status", "final_outcome", "failure_code", "decision_type_agreement",
            "decision_type_unavailable_reason", "wall_duration_ms", "input_tokens", "output_tokens",
        ) if k in public}
        blocks.extend(["<h4>Run result</h4>", show_json(metrics)])
    if private is None:
        blocks.append("<p>No response was saved for this setting.</p>")
    else:
        for key, title in (
            ("accepted_output", "Accepted structured output"),
            ("unaccepted_structured_candidate", "Draft output for review"),
            ("grounded_handoff_summary", "Handoff summary with sources"),
            ("recorded_source_observations", "Verified source observations"),
        ):
            if private.get(key) is not None:
                blocks.extend(["<h4>" + title + "</h4>", show_json(private[key])])
        for key in ("structured_output_unavailable_reason", "grounded_handoff_unavailable_reason"):
            if private.get(key):
                blocks.append("<p>" + html.escape(private[key]) + "</p>")
    return "<article>" + "".join(blocks) + "</article>"


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("recorded_responses", type=Path)
    parser.add_argument("public_results", type=Path, nargs="?")
    arguments = parser.parse_args(argv)
    path = arguments.recorded_responses
    with path.open(encoding="utf-8") as source:
        private = index_rows(read_rows(source), private=True)
    public = {}
    if arguments.public_results is not None:
        with arguments.public_results.open(encoding="utf-8") as source:
            public = index_rows(read_rows(source), private=False)
    versions: dict[RunKey, set[str]] = {}
    for key in private:
        versions.setdefault(key[:3], set()).add(key[3])
    keys = {key[:4] for key in private}
    for key in public:
        known = versions.get(key[:3], set())
        if len(known) == 1:
            keys.add((*key[:3], next(iter(known))))
        elif not known:
            keys.add((*key[:3], "version unavailable in result"))
    cards = []
    for key in sorted(keys):
        baseline, cid, repetition, version = key
        use_public = len(versions.get(key[:3], ())) <= 1
        label = html.escape(f"{baseline} | {cid} | {version} | repetition {repetition}")
        columns = "".join(
            show_result(arm, private.get((*key, arm)), public.get((*key[:3], arm)) if use_public else None)
            for arm in (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF)
        )
        cards.append(f"<details><summary>{label}</summary><div class='pair'>{columns}</div></details>")
    target = path.with_name("side-by-side.html")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Private response review</title><style>
body{font:16px system-ui;margin:1rem}details{padding:.6rem;border-bottom:1px solid #aaa}
.pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:1rem}
article{padding:.75rem;background:#f5f5f5}pre{white-space:pre-wrap;overflow-wrap:anywhere}
</style><h1>Private response review</h1>
<p>Accepted outputs, unaccepted candidates, grounded handoffs, and source observations checked against the original records are separate. Missing arms are not scored here.</p>""")
        out.writelines(cards)
    print(target)


if __name__ == "__main__":
    main()
