# Run the Digital Twin context comparison

This guide runs six ways of providing building context through one incident decision loop. The model, task evidence, operating procedures, measurement tools, limits and answer checks stay the same. The context interface is the part being compared.

The experiment uses generated research cases. It does not run BOPTEST, repeat the four Ho Chi Minh City cases, or deploy the B1–B4 application workflows. This page describes code, inputs and commands; measured outcomes belong in the saved run outputs.

## Methods and sources

| Method | Input name | Implementation |
|---|---|---|
| No DT context | `dt_off` | Give the model the common task evidence and tools, without building context or a context lookup. This is the experiment's context-removal comparison. |
| Flat JSON | `flat_json` | Supply every permitted entity, attribute and relation as compact JSON rows in the initial context. [RFC 8259][json] defines the format; it does not define a diagnostic method called Flat JSON. |
| Hybrid RAG | `text_rag` | Retrieve complete entity documents using BM25, MiniLM sentence vectors and exact identifiers. Combine the three rankings with equal-weight reciprocal rank fusion. See [RAG][rag], [BM25][bm25], [MiniLM][minilm], the [pinned sentence model][encoder] and [RRF][rrf]. |
| SQL | `sql` | Load the same facts into SQLite and allow read-only `SELECT` queries, including joins and recursive common table expressions. See [SEQUEL][sequel] for the language background and [SQLite][sqlite] for the implementation. |
| SPARQL | `sparql` | Build an RDF graph from the same facts and allow read-only `SELECT` queries and property paths through RDFLib. Remote `SERVICE` and `FROM` clauses are rejected. See the [SPARQL 1.1 specification][sparql]. |
| DT | `typed_dt` | Call the SIMS query core with entity types, relation types, access scope and source checks. The adapter adds explicit helpers for affected rooms, sensors in a room and entity-name lookup. See [Digital Twin data and access](../architecture/digital_twin_data.md). |

These references identify the methods' foundations and components. Hybrid RAG is a comparison adapter built from those components; it does not reproduce the original RAG paper's joint DPR–BART training or marginalization. SQL and SPARQL are query interfaces, and Flat JSON is an input representation. None is presented as a complete diagnostic system from a cited paper.

The query core imports come from the installed `incident_platform` package. [The core manifest](../../evaluation/digital_twin/core_sources.json) records the evaluated source commit `15396d3df2c292c861c0069bd779f76d42eb147b` and the checked repository revision `44475572810921c2fecb315616d799e89f971cad`. Its 19 nonempty core source files have the same bytes at both revisions. The integrity test checks those imported files; empty package markers are excluded, and the experiment carries no second copy of the core.

## 1. Install on Linux or WSL

Use Python 3.12. From Windows PowerShell, enter an installed WSL distribution first:

```powershell
wsl.exe
```

Run the remaining commands in the Linux shell, from the repository root. Native Windows execution is not supported by this guide: the spending ledger uses POSIX file locks.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r evaluation/digital_twin/requirements.lock
python -m pip install -e './apps/api[digital-twin,checks]'
```

The [dependency lock](../../evaluation/digital_twin/requirements.lock) pins the experiment libraries. The editable install makes the repository's `incident_platform` package available to the CLI. Keep that checkout available while using the experiment commands.

## 2. Generate and check the supplied inputs

Choose a new output directory outside the repository. The command rejects an output directory inside the checkout and will not replace an existing `data` or `configs` directory.

```bash
export DT_BENCHMARK_DIR="$HOME/sims-runs/digital-twin-comparison"

python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" generate
```

`generate` uses [the input plan](../../evaluation/digital_twin/) by default. An explicit equivalent is `generate --inputs evaluation/digital_twin` when run from the repository root. It copies the plan, generates the corpus and compares the generated file bytes with `input_checks.json`. No model request is made.

The corpus has **300 cases: 60 calibration cases and 240 evaluation cases**, across 16 generated buildings with 20, 80, 200 or 500 rooms. Its six task groups cover complete evidence, dependency impact, measurement selection, unclear context, normal or unrelated observations, and changed or missing relations. Expected answers are stored separately from model-visible inputs.

The default `configs/protocol.json` selects all 240 evaluation cases once for each of the six methods: **1,440 planned case/method entries**. The selection file keeps the recorded order of the initial 48 evaluation cases and the remaining 192. A combined run joins those two schedules without reshuffling them. The 48-case evaluation selection is distinct from the 60-case calibration split.

## 3. Set the provider and spending limit

```bash
cp .env.example "$DT_BENCHMARK_DIR/.env"
cp "$DT_BENCHMARK_DIR/configs/budget.example.json" \
   "$DT_BENCHMARK_DIR/configs/budget.json"
```

Edit the copied `.env` in an editor. The comparison reads these settings; the other application settings in the example are not needed for this experiment:

```dotenv
API_KEY=
API_BASE_URL=https://api.openai.com/v1/responses
MODEL=gpt-6-luna
API_FORMAT=responses
REQUEST_TIMEOUT_SECONDS=90
MAX_RETRIES=2
RUN_CONCURRENCY=1
```

Enter your key in `API_KEY` and confirm the endpoint and model available to your account. This experiment does not read `OPENAI_API_KEY`. Process environment variables with the names above override the copied file. There is no model fallback; the requested provider and model must match the returned identity and the saved settings.

This guide uses the Responses adapter with its spending ledger. In `configs/budget.json`, check that `model`, `endpoint` and `api_format` match `.env`. The sample cap is USD 5.00; it is a spending limit, not an estimate that the full comparison will cost USD 5.00. Fill in these fields using rates you have checked for the selected provider and account:

- `input_usd_per_million_upper`: a positive upper input-token rate.
- `output_usd_per_million_upper`: a positive upper output-token rate.
- `other_per_attempt_usd_upper`: an upper estimate of other request charges; use zero only when no such charge applies.

The sample leaves those rates as `null`. Requests are blocked until the Responses budget is complete and matches the selected provider. The ledger reserves spending before a request and keeps a conservative charge when usage is unknown. It is not a provider invoice. Keep the declared token limits, serial execution and `service_tier` fixed during a comparison. Paid comparison commands require `API_FORMAT=responses`. One workspace permits only one paid command at a time, including runs with different output directories. The Chat Completions adapter remains for offline transport and integration checks.

## 4. Prepare without calling the language model

```bash
python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" doctor

python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" prepare

python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" validate

python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" self-test
```

`doctor` checks the Python version, installed packages, required files and provider settings without sending an API request. `prepare` downloads and hash-checks the pinned MiniLM encoder, then builds indexes from public building inputs. It uses network access for those model files but does not call the language model API or load expected answers into retrieval. A missing or corrupt encoder stops preparation; there is no lexical-only fallback. `validate` checks the cases and answers. `self-test` runs the focused tests with fixed replies and test encoders. It also passes the prepared encoder cache to the integration check so that all six context adapters can be exercised without a paid model call. That integration check is skipped if the encoder has not been prepared; the tests do not download it automatically.

The same tests can be run directly from the repository root:

```bash
DT_BENCHMARK_TEST_CACHE="$DT_BENCHMARK_DIR/cache" \
  python -m pytest apps/api/tests/experiment_runs/digital_twin -q
```

## 5. Check the API and run the comparison

The commands in this section can make paid API requests. Set the key and spending profile before running them.

```bash
python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" check-api

python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" run --out results/comparison
```

`check-api` sends one small logical request with the configured retry limit. A matching saved successful Responses check can be reused. `run` saves the entire schedule before processing entries, then uses the same model and decision loop for every method. Relative paths such as `results/comparison` are resolved under `--root`; the default configuration is `configs/protocol.json` under that same root. To select another configuration explicitly, put `--config` before the command.

An optional calibration flow check is available:

```bash
python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" smoke --cases 24 --out results/calibration
```

`smoke` also calls the paid API. Its case count must be a multiple of six within the calibration split. The supplied protocol does not require a calibration run before evaluation; calibration outputs are not evaluation evidence.

After interruption, continue the existing run instead of starting over:

```bash
python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" resume --run-dir results/comparison
```

`resume` checks the saved inputs, settings and schedule, keeps prior attempts, and continues unfinished entries. It can make further paid requests. Do not replace saved records or reset the spending ledger to get past a limit. Changes to code, inputs or model settings invalidate the relevant preparation checks; use the reported error to identify the check that must be repeated.

## 6. Score, combine and export saved runs

These commands use saved files and do not call the model:

```bash
python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" score --run-dir results/comparison

python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" export --run-dir results/comparison
```

The scorer keeps the planned schedule, including missing decisions, invalid replies and API failures. It does not remove a case because a method answered incorrectly. `export` writes tables, figures and `sims-dt-benchmark-results.zip` under the run directory. The export uses an allowlist, redacts credentials and excludes `.env`.

For two existing run directories under the same experiment root, score each directory first, then combine the saved outputs with repeated `--run-dir` arguments. Their case IDs must be disjoint, and the checked inputs and available shared settings must match. Repeated runs of the same cases cannot be pooled by this command. Replace the two example paths with the directories you actually have:

```bash
python -m incident_platform.experiments.digital_twin \
  --root "$DT_BENCHMARK_DIR" summarize \
  --run-dir results/first-run \
  --run-dir results/second-run \
  --out summary
```

The combined summary uses the same cases across all six methods and records why a case cannot enter a comparison. A valid but wrong answer stays in the quality comparison. Resource summaries additionally require the relevant resource records to be complete. These filtered summaries are separate from the scorer's full schedule and attempt accounting. The summary module produces descriptive comparisons; it does not add confidence intervals or significance tests.

## Saved files

All generated inputs, credentials, caches and outputs stay under the experiment root outside Git.

| Path under the experiment root | Purpose |
|---|---|
| `configs/` | Copied protocol, selection, input checks and the user-completed spending profile. |
| `data/inputs/`, `data/answers/` | Model-visible research inputs and separate expected answers. |
| `cache/` | Pinned encoder files, text vectors and context preparation data. |
| `.state/` | Input/preparation/API checks and the spending ledger. |
| `results/comparison/run.json` | Saved model, runtime, settings and run status. |
| `results/comparison/schedule.jsonl` | The complete declared case/method order. |
| `results/comparison/records.jsonl` | Started and finished case/method records, including failures. |
| `results/comparison/decisions.jsonl` | Timestamped decision proposals and associated trace records. |
| `results/comparison/attempts.jsonl` | Transport attempts, retries and available usage. |
| `results/comparison/analysis/` | Per-case scores, summaries, group tables and file hashes. |
| `summary/` | Combined descriptive outputs when `summarize --out summary` is used. |

The implementation is in [the experiment package](../../apps/api/src/incident_platform/experiments/digital_twin/); tests are in [the focused test directory](../../apps/api/tests/experiment_runs/digital_twin/). Keep generated runs and report artifacts out of source-code pull requests.

## Reference details

- Bray, T., editor. *The JavaScript Object Notation (JSON) Data Interchange Format*. RFC 8259, IETF, 2017. [Official specification][json].
- Lewis, P., et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS, 2020. [Conference paper][rag].
- Robertson, S., and Zaragoza, H. *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389, 2009. [Author copy][bm25]; [DOI](https://doi.org/10.1561/1500000019). The adapter uses `k1=1.2`, `b=0.75` and positive IDF.
- Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., and Zhou, M. *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. NeurIPS, 2020. [Conference paper][minilm]. The actual sentence encoder is [Sentence Transformers' all-MiniLM-L6-v2][encoder], revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, using 384-dimensional vectors, attention-mask mean pooling and L2 normalization.
- Cormack, G. V., Clarke, C. L. A., and Büttcher, S. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR, 758–759, 2009. [Author copy][rrf]; [DOI](https://doi.org/10.1145/1571941.1572114). The adapter uses a rank constant of 60 and equal weights for its three retrieval channels.
- Chamberlin, D. D., and Boyce, R. F. *SEQUEL: A Structured English Query Language*. ACM SIGFIDET Workshop on Data Description, Access and Control, 249–264, 1974. [Original publication information][sequel]; [DOI](https://doi.org/10.1145/800296.811515). SQLite's [WITH-clause documentation][sqlite] describes the recursive queries used here.
- Harris, S., and Seaborne, A., editors. *SPARQL 1.1 Query Language*. W3C Recommendation, 21 March 2013. [Official specification][sparql].

[json]: https://www.rfc-editor.org/rfc/rfc8259.html
[rag]: https://proceedings.neurips.cc/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf
[bm25]: https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
[minilm]: https://proceedings.neurips.cc/paper/2020/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf
[encoder]: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md
[rrf]: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
[sequel]: https://research.ibm.com/publications/sequel-a-struciured-english-query-language
[sqlite]: https://www.sqlite.org/lang_with.html
[sparql]: https://www.w3.org/TR/2013/REC-sparql11-query-20130321/
