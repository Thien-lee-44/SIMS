"""Usage: python -m incident_platform.experiments.dev30_response_comparison PRIVATE_CASES [SANITIZED_RESULTS]"""
import html
import json
import os
from pathlib import Path
import sys


def lines(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    yield value


def short_key(row):
    return (row["baseline"], row["case_id"], row["repetition"])


def index_rows(rows, *, private):
    indexed = {}
    for row in rows:
        if private:
            if row.get("schema_version") != "dev30-response-review-r1":
                raise ValueError("Unsupported private response row")
            key = (*short_key(row), row["scenario_version"], row["condition"])
        else:
            if row.get("kind") != "case_result":
                continue
            key = (*short_key(row), row["condition"])
        if row["condition"] not in ("on", "off") or key in indexed:
            raise ValueError("Unexpected or duplicate result identity; use one original run")
        indexed[key] = row
    return indexed


def pre(value):
    return "<pre>" + html.escape(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"


def panel(condition, private, public):
    blocks = [f"<h3>DT-{condition}</h3>"]
    if public:
        metrics = {k: public[k] for k in (
            "status", "terminal_outcome", "failure_code", "pilot_decision_agreement",
            "pilot_decision_unavailable_reason", "wall_duration_ms", "input_tokens", "output_tokens",
        ) if k in public}
        blocks.extend(["<h4>Run result</h4>", pre(metrics)])
    if private is None:
        blocks.append("<p>No retained response for this arm.</p>")
    else:
        for key, title in (
            ("accepted_output", "Accepted structured output"),
            ("unaccepted_structured_candidate", "Unaccepted structured candidate (not a decision)"),
            ("grounded_handoff_summary", "Grounded handoff summary (separate from model acceptance)"),
            ("owned_observation_summary", "Owner-verified source observations (not scored as model output)"),
        ):
            if private.get(key) is not None:
                blocks.extend(["<h4>" + title + "</h4>", pre(private[key])])
        for key in ("structured_output_unavailable_reason", "grounded_handoff_unavailable_reason"):
            if private.get(key):
                blocks.append("<p>" + html.escape(private[key]) + "</p>")
    return "<article>" + "".join(blocks) + "</article>"


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    path = Path(sys.argv[1])
    private = index_rows(lines(path), private=True)
    public = index_rows(lines(Path(sys.argv[2])), private=False) if len(sys.argv) == 3 else {}
    versions = {}
    for k in private:
        versions.setdefault(k[:3], set()).add(k[3])
    keys = set(k[:-1] for k in private)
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
            panel(arm, private.get((*key, arm)), public.get((*key[:3], arm)) if use_public else None)
            for arm in ("on", "off")
        )
        cards.append(f"<details><summary>{label}</summary><div class='pair'>{columns}</div></details>")
    target = path.with_name("side-by-side.html")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Private DEV10 response review</title><style>
body{font:16px system-ui;margin:1rem}details{padding:.6rem;border-bottom:1px solid #aaa}
.pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:1rem}
article{padding:.75rem;background:#f5f5f5}pre{white-space:pre-wrap;overflow-wrap:anywhere}
</style><h1>Private DEV10 response review</h1>
<p>Accepted outputs, unaccepted candidates, grounded handoffs, and owner-verified source observations are separate. Missing arms are not scored here.</p>""")
        out.writelines(cards)
    print(target)


if __name__ == "__main__":
    main()
