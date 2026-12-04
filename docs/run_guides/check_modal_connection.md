# Check your connection to Modal

Check that an existing Modal text endpoint accepts your key and returns a
short answer. Use made-up text. A successful call checks the connection.
Review the settings and limits before starting a B1–B4 comparison.

See the Modal guides for [Endpoints](https://modal.com/docs/guide/endpoints), [Proxy Tokens](https://modal.com/docs/guide/webhook-proxy-auth), [Shared Endpoints](https://modal.com/docs/guide/shared-endpoints), [Dedicated Endpoints](https://modal.com/docs/guide/dedicated-endpoints).

## What you need

- An existing, ready Modal **Shared** or **Dedicated** text-generation Endpoint and its **exact URL** from the Modal dashboard's request example. Do not assume that a generic Modal domain is your Endpoint URL.
- Its exact model name from the dashboard or `GET /v1/models`. Dedicated Endpoint names may become the model name accepted by its API.
- A **Modal Proxy Token** permitted for that Endpoint's environment. Modal uses a pair with `wk-` (token ID) and `ws-` (secret) prefixes, joined as `wk-...ws-...` with a single period for the HTTP Bearer value. Do **not** use a Modal workspace API token (`ak-` / `as-`) in place of a Proxy Token. Shared Endpoints require proxy authentication; Dedicated Endpoints require it by default.
- A shell with `curl`, access to the Endpoint over HTTPS, and approval to incur any applicable model-inference charges. Use sample text for this check.

If an authorized Proxy Token has not already been issued, an authorized workspace operator can create one with `modal workspace proxy-tokens create`. Protect the secret shown at creation time; do not add it to source files, GitHub issues, PRs, screenshots, traces, logs, or experiment exports.

## Set the endpoint and token

In your project shell, enter the base URL from your Modal dashboard. Enter the token after
`Bearer` when the prompt asks for it.

```bash
set +x
read -r -p "Modal base URL: " MODAL_ENDPOINT_URL
MODAL_ENDPOINT_URL=${MODAL_ENDPOINT_URL%/}
MODAL_ENDPOINT_URL=${MODAL_ENDPOINT_URL%/v1}
read -r -s -p "Modal proxy Bearer token: " MODAL_BEARER_TOKEN
printf '\n'
: "${MODAL_ENDPOINT_URL:?Enter the base URL}" "${MODAL_BEARER_TOKEN:?Enter the proxy token}"
```

Join a separate token ID and token secret with one period. Use an approved
secret manager for deployments.

## Check access and find the model

```bash
printf 'Authorization: Bearer %s\n' "$MODAL_BEARER_TOKEN" |
  curl --silent --show-error --fail --proto '=https' \
  --connect-timeout 10 --max-time 60 \
  "${MODAL_ENDPOINT_URL%/}/v1/models" \
  --header @- \
  -H "Accept: application/json"
```

An HTTP 2xx response with the model list confirms that the URL and token work
for this route. Enter the exact `id` from the list or dashboard.

```bash
read -r -p "Model ID: " MODAL_MODEL_ID
: "${MODAL_MODEL_ID:?Enter the model ID}"
export MODAL_MODEL_ID
```

Do not guess the model ID or confuse the Hugging Face model path used to **create** an Endpoint with the name the deployed Endpoint expects.

## Send one short text request

This request uses Modal's **Chat Completions** route and the model ID you entered.

```bash
printf 'Authorization: Bearer %s\n' "$MODAL_BEARER_TOKEN" |
  curl --silent --show-error --fail --proto '=https' \
  --connect-timeout 10 --max-time 120 \
  "${MODAL_ENDPOINT_URL%/}/v1/chat/completions" \
  --header @- \
  -H "Content-Type: application/json" \
  --data-binary "$(python3 -c 'import json, os; print(json.dumps({
    "model": os.environ["MODAL_MODEL_ID"],
    "messages": [{"role": "user", "content": "Reply with CONNECTED."}]
  }))')"
```

Check for HTTP 2xx and a message in `choices[].message.content`. Record the HTTP
status, reported model name, time and reported token use. Leave keys and raw
prompts out. This checks access and one text response. The provider can charge
for the call.

Modal also documents a `/v1/responses` route for text models, but test it separately if you intend to use the Responses protocol. **Do not** assume every supported inference feature, generation parameter, tool schema, or response shape is identical across models or serving recipes.

## Read errors safely

| Symptom | Check |
|---|---|
| `401` or `403` | Proxy Token ID/secret and Bearer formatting, active permissions, and environment scoping; do not paste the header into logs or tickets. |
| `404` | Exact Endpoint URL, readiness, and API route; a generic Modal Web Function is not automatically an OpenAI-compatible Endpoint. |
| `400` or schema error | Use the exact model name; confirm the serving API and request fields supported by the deployed model. |
| `429` | Endpoint concurrency/rate limits. Stop the connection check; any retry requires an explicit budget/retry policy. |
| `5xx`, timeout, or connection failure | Inspect endpoint readiness and dashboard metrics, network settings and time limit. Check the cause before deciding whether to retry. |
| HTTP 2xx but invalid/empty assistant output | Treat as an incompatible/unsupported response until its shape and semantics are verified. |

Clear the token variable when you finish:

```bash
unset MODAL_BEARER_TOKEN
```

Avoid `set -x`, printing authorization headers, checking tokens into `.env` files, or copying raw request logs to issue trackers. Keep model prompts synthetic during troubleshooting.

## Use the connection in SIMS

The app's `ModalChatAdapter` in `inference/modal_chat.py` uses Chat Completions.
It checks the chosen URL and response model, limits request and response size,
and keeps the key out of errors and saved runs. The OpenAI Responses adapter
uses the fixed endpoint and protocol for the selected adapter.

Use the Modal readiness guide for the current settings
and verifier requirements. For the narrow loopback-only B1 check, use the
separate B1 guide.
