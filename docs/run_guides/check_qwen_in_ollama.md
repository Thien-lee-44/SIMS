# Check Qwen with Ollama

Optional Ollama adapter proposal proposes this transport.
Use the commands here to check the installed runtime. Model calls require a separate
approval. Report installation checks separately from any measurement of model
behavior or permission to act.

## Proposed Ollama settings

- Ollama: `0.40.11`
- Model tag: `qwen3.5:9b-q4_K_M`
- Manifest digest:
  `sha256:56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90`
- Format/family/size/quantization: `gguf` / `qwen35` / `9.0B` / `Q4_K_M`
- Endpoint: `http://127.0.0.1:11434`

The tag can point to different model files over time. The digest identifies
the proposed file set. Leave the installed model in place while checking it.
A different digest or Ollama version requires a revised proposal and a new
`settings_id`.

Check the installed runtime without calling the model:

```sh
ollama --version
ollama list
curl --fail --silent --show-error http://127.0.0.1:11434/api/version
curl --fail --silent --show-error http://127.0.0.1:11434/api/tags
curl --fail --silent --show-error http://127.0.0.1:11434/api/show \
  --header 'Content-Type: application/json' --data '{"model":"qwen3.5:9b-q4_K_M"}'
```

The adapter repeats the relevant checks before and after each chat call and
withholds the completion when either check detects drift. It accepts only a loopback address such as `127.0.0.1`. Follow the [Ollama connection note](../operations/run_sims.md#reach-an-existing-ollama-service) if the service runs outside your shell.

## Test the adapter with fake responses

From `apps/api`:

```sh
python -m pytest -q tests/inference/test_ollama_chat.py
python -m ruff check src tests
python -m mypy src
```

Those tests use `httpx.MockTransport`; they never contact Ollama or consume a model
call. The ordinary CI suite has no option to call a running model.

## What a proposed one-call check needs

No issue comment, accepted ADR or kept approval currently authorizes an Ollama call.
The mutable-tag race recorded in the unresolved question about admitting a model is
also a technical blocker: checking the digest before a tag-based chat request is not
proof of the manifest that executed. Before approving a short check, review a
selection or locking rule that can prove which model files the server uses. An
approved one-call text check uses
`OllamaChatAdapter` through
`InferencePort`, explicit temperature/top-p/seed/output limit, and a content-addressed
`settings_id`. It must not call `/api/chat` directly, execute tools, use kept
incident data, or claim quality from a syntactically successful response.

Record only the sanitized `InferenceResult`: status, exact resolved model identity,
effective-setting statuses, usage, finish reason and the reply within its size limit. Do not
keep server environment, model files, raw `/api/show` content or unrelated installed
model inventory. A failure would be the smoke result; do not change the profile or
retry. This guide records the setup and the checks still needed.

## Read the recorded result

The port trace records whether the adapter was invoked, exact pinned model identity,
reported token use and provider latency. Ollama does not echo applied generation
options, so their effective status remains `provider_managed` with reason
`not-reported-by-ollama`. Cost remains unavailable; compute on your machine has no assigned
fabricated price. Tool calls, when enabled in a future separately approved run,
remain untrusted proposals and require the normal central executor.
