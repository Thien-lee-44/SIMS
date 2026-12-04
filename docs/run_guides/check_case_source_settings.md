# Check the case source settings

This check uses sample data to see whether two code paths read and use their sources in the same way. It records source findings before any recommendation or operator decision. The findings still need an independent review.

[`selected_sources.json`](../../run_data/source_profiles/selected_sources.json) names the source profile and its SHA-256. It also lists which cases run in each comparison. Supply this file as part of the trusted setup for the repository. Each [source profile](../../run_data/source_profiles/case_source_settings.json) lists the case reports, SOPs and Digital Twin map with their checksums. Use the same fields for another profile. Each comparison case keeps its intake and location steps across all report conditions.

Check the new source checksums before approving a real run. B4 checks a separate approval for the exact plan, and scoring checks the two independent reviews of the case answers.

To check a new set of cases separately, set `"purpose": "source_check"` in its source profile. In its selection file, list each case once, include each scenario, and set `standard` and `b4_check` to false. Use separate source files and a separate run directory. These cases can go through the campaign with the usual B4 plan approval. The research scorer and the separate B4 routing check use the research cases.

## What the check covers

- In the case with smoke in a room, old or test readings can conflict with an alarm when both describe `sd-201.signal/state`.
- In the air handler case, normal airflow and a controller fault describe different facts. They do not conflict about the controller state.
- In the six added cases, opposite values tagged as the same intake property remain in conflict.
- The location questions distinguish a camera's corridor from an incident room. The sensor with both `room201` and `room301` links remains unresolved.
- The map of locations and links cannot show who was in the room, whether notice was sent, which route is safe, what the impact is, or who has authority. Keep each later question open when its source is missing.

## Run the check again

From the repository root, with Python and the API dependencies installed:

```bash
PYTHONPATH=apps/api/src python -m incident_platform.experiments.sources.source_check \
  --repository . --output /path/to/new-source-report.json
```

Use a new output file. The command runs intake and checks the procedures and Digital Twin links in both code paths. It leaves unavailable and differing rows in the output and returns a nonzero exit code if any appear. The command uses no model, database, operator decision, or reference answers. Its report does not measure run time.

## Saved run and results

Code and data were committed at `eb82814293aee80778ffff48dd45429333079a19` before the run. Two processes used that commit and separate output paths. Both produced the same [saved case source check results](https://github.com/Thien-lee-44/smart-incident-management-system/blob/d16e7418e6306ff210699061c7dbfb696669137c/run_data/measurements/case_source_check_results.json) bytes. The report and this guide were added later. The original scenario, SOP, and Digital Twin file hashes were also checked.

- Profile SHA-256: `0acea409a13cc0c0e624539a097197b7eb88a5626df2db02bcf04f66fd0573e8`.
- Report SHA-256: `f50a36587b0f701a987d6339ed0e38db135e4b0829dd96452f5482a1d0425f01`.
- Environment: Python 3.12.14, Linux x86_64, Pydantic 2.14.1, and rfc8785 0.1.4. No model package loaded.
- All 48 variants completed with the same findings and evidence hash order in both paths. There were no retries or repairs. The variants share eight base incidents.

| Case | Applicable steps across six conditions | Unknown steps | Location targets per condition |
|---|---:|---:|---:|
| Air handler fan fault | 12 | 36 | 4 |
| Weak cooling | 11 | 37 | 6 |
| Power and cooling faults | 11 | 37 | 5 |
| Backup power fault | 11 | 37 | 2 |
| Smoke in the corridor | 11 | 37 | 3 |
| Smoke in several areas | 5 | 43 | 5 |
| Smoke near the power panel | 11 | 37 | 2 |
| Smoke in the room | 11 | 37 | 3 |
| **Total** | **83** | **301** | **30** |

Of 384 step checks, 288 later checks were all unknown. Intake returned 41 applicable and seven unknown results. The location step returned 42 applicable and six unknown results. No step returned `not_applicable`. Within either code path, 174 of 180 location questions had a known location. The six other questions returned `CONTEXT_UNUSABLE` because the original graph gave more than one possible answer.

These counts show how the two paths read case sources. Assess routes, authority and model replies through their separate reviews.
