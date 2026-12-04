# Check a model on your computer

Use the small text test in the model installation decision
to check that the chosen model and runtime work together. The check makes two
model calls on your computer without paid services. It tests loading, execution and output
shape. The saved first run
records both calls, validation results and usage.

Set up a separate Python 3.12.14 environment with the packages in
`inference/_transformers_worker.py::RUNTIME` and the exact model files listed in
`MODEL_FILES`. The ADR links to the model files and license. Downloading the
runtime and files may need a network connection.

From the repository root, use the [project Python environment](../operations/run_sims.md) and choose a new output directory:

```sh
python -m incident_platform.experiments check-model-installation --run-installed-model \
  --scenarios ./scenarios --python /path/to/isolated/runtime/bin/python \
  --model-files /path/to/exact-model-files --output /tmp/model-installation-check
```

The command runs the clean case for each of the two original test cases,
in order, with no retries. It saves the plan before calling the model. The
published bundle includes `bundle/final-result.json`, the run list at
`bundle/manifest.json`, each run record, and the original output. The command
keeps errors, cancelled calls and missing cases in the bundle.
`check_evidence_run_archive` checks both the saved file list and the B1 records.

The saved worker details include a settings ID. SIMS calculates it from the
model file checksums, Python and package requirements, and the worker and
adapter code checksums. The adapter checks the worker kind in each reply.

Each call hashes about 1 GB of model weights and loads the model within a
60-second deadline. The worker uses two CPU threads and 32-bit floating point.
Allow enough RAM for the weights and the model's working data. The saved result
records startup failures and invalid replies. The worker stops when the time
limit passes or the call is canceled.

Generation time excludes startup. Total run time includes startup. Token counts
cover the actual chat input and generated output. Provider cost stays null.
The fixed handoff prompt tests output format and avoids physical actions.

The fake-response tests in `apps/api/tests/inference/test_transformers_worker.py` check worker cleanup, time limits and cancellation without loading a model.

To count tokens in requests saved by the tool tests, use
`python -m incident_platform.experiments check-model-input-size --help`.
Run it from the repository root or set `--repository` to that folder. The
command checks the selected source profile and counts tokens with the tokenizer.
