# Compare two ways to answer Digital Twin questions

This optional check asks one selected model the same questions using two inputs. One input gives the model the relevant graph facts as JSON. The other asks the model to pick a fixed query type, runs `select_graph()`, and gives the result back to the model. Both inputs use the same synthetic building data. The check covers retrieval questions.

## Set up the query check

From the repository root, use the Python environment from [Run SIMS and its checks](../operations/run_sims.md):

```bash
python -B -m incident_platform.experiments compare-digital-twin --help
```

The last command lists options without making model calls. The check reads two committed Digital Twin data files. It needs no database.

## Run an approved comparison

Use the same model and settings for both inputs. The commands send sample graph data or questions to a model and can incur charges. After approval of the model, endpoint, and budget, use `--key-env SIMS_BENCHMARK_API_KEY` to read the key from the shell. Leave out the flag to enter a key at the hidden prompt. The command needs a key before it sends a request.

For an OpenAI-compatible Chat Completions endpoint:

```bash
python -B -m incident_platform.experiments compare-digital-twin \
  --repo "$PWD" --call-model-api --protocol openai-chat \
  --endpoint 'https://YOUR-HOST/v1/chat/completions' --model 'YOUR-MODEL-ID' \
  --key-env SIMS_BENCHMARK_API_KEY
```

Use the provider's exact URL and model ID. Add `--chat-token-field max_completion_tokens` if your endpoint requires that field. Use `--no-key` only for an OpenAI-compatible endpoint on the same machine and leave out `--key-env` in that case. The script rejects redirects.

For Gemini:

```bash
python -B -m incident_platform.experiments compare-digital-twin \
  --repo "$PWD" --call-model-api --protocol gemini --model 'YOUR-GEMINI-MODEL-ID' \
  --key-env SIMS_BENCHMARK_API_KEY
```

The full check can make up to 300 first requests for 100 pairs. It retries temporary failures up to two times by default. Set `--transient-retries 0` to turn those retries off. Each run creates a new folder. Use `--batch-size N` for the first N cases or repeat `--case CASE_ID` to select specific cases from the suite. After an interruption, look up case IDs where `pair_scored` is false in `score.json` and pass those IDs with `--case` in a new run. Both inputs are checked again for each selected case. For a hard stop before the score is written, use `manifest.json` to see the planned case IDs and `arm-observations.jsonl` to see which inputs have a saved score. Keep the folders private and outside the repository.

## Read the results

The 100 cases include 13 original examples and 87 added questions with answers checked independently in SQLite. They cover 60 locations, 23 parent lookups, 12 direct-link lookups, and five dependency queries. There are 91 cases with one resolved answer and nine edge cases. Inputs leave out expected answers and graph facts outside the allowed scope. The cases share one synthetic building graph.

Read `score.json` with `manifest.json`, `requests.jsonl`, `arm-observations.jsonl`, and the original replies. The report checks exact agreement on all output fields and gives entity and edge micro-F1, a single score based on the total correct, extra, and missed matches. It also reports each step, answer status, location, check details, incomplete coverage, and any detected model version change. Requests that fail HTTP remain visible without a score. Compare completed pairs only. A detected version change prevents a fair comparison. An absent version report leaves model identity unconfirmed.

This check is separate from SIMS runtime, B1–B4, incident-decision scores, the fixed Digital Twin benchmark, and held-out evaluation. It uses parts of [Graph-DT-GPT §4.3](https://api.repository.cam.ac.uk/server/api/core/bitstreams/ef19620c-2190-4f89-bb44-768826464ed0/content#page=11) and [BuildingQA §4.2](https://doi.org/10.1145/3736425.3770097), with fixed query types and no BuildingQA column-matching steps.
