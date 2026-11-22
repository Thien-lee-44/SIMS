# DEV8 source compatibility profile

Synthetic source readiness only. **Not model quality, an operational SOP, operator authorization, full-oracle scoring or EVAL acceptance.** Independent content review remains pending.

`profile.json` freezes one case-specific intake/location pair and all six downstream steps for every DEV base. It contains no condition/gold/model-dependent selector. Both original SOP r1 and new SOP r2 bytes are bound; downstream questions must be preserved exactly. The DT source stays r1 without invented attributes.

## Intended observations

- Original smoke-room intake: native `sd-201.signal/state`; stale/test and alarm are contradictory same-property observations under the existing all-retained-evidence rule.
- Original AHU intake: native controller `signal/state`; normal airflow from a different source/property is not a controller-state contradiction.
- Six additions: original tagged smoke/fault intake fields; contradictory tagged values remain conflicted.
- Every configured topology target is reviewed. Camera corridor and room location are distinct; ambiguous sensor room201/room301 remains unresolved.
- Occupancy, notification, safe route, impact and operator permission are not established by topology. All six downstream questions remain selected and unresolved when their sources are absent.

The complete profile has 384 selected source steps (48 cases × 8), not 48 independent experimental bases. Only eight bases exist. No statistical or superiority claim is made.

## Reproduce

From the repository root, with its normal API dependencies installed:

```bash
PYTHONPATH=apps/api/src python -m incident_platform.sop.development_replay \
  --repository . --output /path/to/new-source-report.json
```

The output path must not exist. The program performs real ingestion and v2 source evaluation in both representations; it does not invoke inference, a database, operator decisions, or gold readers. It preserves failed/unavailable rows, reports parity, and exits unsuccessfully if any row is unavailable or differs. Replay timing is not represented as a performance measurement.

## Retained execution and provenance

Producer code/data were committed before execution at `eb82814293aee80778ffff48dd45429333079a19`. Two fresh-process CLI invocations of that exact producer produced byte-identical `source-compatibility.json`; this document and retained report are a later artifact-only addition. The report is not attributed to that later commit or to an older uncommitted implementation.

- Original profile SHA256: `0acea409a13cc0c0e624539a097197b7eb88a5626df2db02bcf04f66fd0573e8`.
- Retained report SHA256: `f50a36587b0f701a987d6339ed0e38db135e4b0829dd96452f5482a1d0425f01`.
- Runtime: Python 3.12.14, Linux x86_64; Pydantic 2.14.1 and rfc8785 0.1.4, normal API dependencies. No optional model runtime is imported.
- Each invocation used the reproduction command above with a new output path. Exact readers and original on-disk scenario/SOP/DT SHA256 bindings were checked separately. Both representations ingested the original generated events, including duplicate/delayed/conflicting/irrelevant inputs.
- All 48 planned cases completed with equal typed source findings and equal canonical evidence digest sequences across raw/State paths. No missing/unexecuted case, retry, repaired result or model call is hidden.

| DEV base | Applicable steps across six conditions | Unknown steps | Topology targets per condition |
|---|---:|---:|---:|
| equipment-ahu-fan-fault-01 | 12 | 36 | 4 |
| equipment-cooling-degradation-01 | 11 | 37 | 6 |
| equipment-coupled-power-cooling-01 | 11 | 37 | 5 |
| equipment-ups-power-01 | 11 | 37 | 2 |
| fire-corridor-smoke-01 | 11 | 37 | 3 |
| fire-multiarea-smoke-01 | 5 | 43 | 5 |
| fire-panel-smoke-01 | 11 | 37 | 2 |
| fire-smoke-room-01 | 11 | 37 | 3 |
| **Total** | **83** | **301** | **30** |

None of the 384 selected steps is `not_applicable`. The 288 downstream step assessments all remain unknown. Intake contributes 41 applicable/7 unknown; location contributes 42 applicable/6 unknown. For either representation, across 180 location questions, 174 have a known owned location and six remain unknown (`CONTEXT_UNUSABLE`) because the retained graph has ambiguous candidates. This is not a recommendation, safe-route or human-authority finding.

Earlier WIP diagnostics remain separate from this retained packet. Native source applicability can differ from the immutable pilot Gold3 decision task; no pilot labels were changed and no model-quality inference follows from these counts.
