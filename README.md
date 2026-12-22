# AI Systems Copilot

[![CI](https://github.com/Arsala5/ai-systems-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Arsala5/ai-systems-copilot/actions/workflows/ci.yml)

A FastAPI backend that puts **one clean chat API in front of different language models**: OpenAI's hosted models, a local model running on your own machine through [Ollama](https://ollama.com), or a built-in mock for development. Switching between them is a config change, not a code change.

It handles the parts that make LLM calls unreliable in practice: retries with backoff on rate limits and server errors, timeouts, input limits, and clear error codes when the model is down or misconfigured.

## How it works

```mermaid
flowchart LR
    C[Client] -->|POST /chat| R[Chat route<br/>validation + history]
    R --> P{{LLMProvider}}
    P --> M[Mock<br/>no network]
    P --> O[OpenAI-compatible client<br/>retries, backoff, timeouts]
    O --> A[OpenAI API]
    O --> L[Ollama<br/>local model]
```

- The route builds the conversation (system prompt, earlier turns, new message) and only talks to the `LLMProvider` interface.
- OpenAI and Ollama both speak the same `/chat/completions` format, so **one HTTP client covers both**. Only the base URL, model and key differ.
- The provider is created once at startup and reused, so requests share one connection pool.

## Quick start

```bash
cp .env.example .env          # defaults to the mock provider: no key needed
docker compose up --build
```

Or without Docker:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.api.main:app --reload
```

Interactive API docs: http://localhost:8000/docs

## Using a real model

| Provider | Set in `.env` |
|---|---|
| OpenAI | `MODEL_PROVIDER=openai`, `OPENAI_API_KEY=...`, optionally `OPENAI_MODEL` |
| Local (Ollama) | Run `ollama pull llama3.2`, then `MODEL_PROVIDER=local`. From Docker, set `LOCAL_BASE_URL=http://host.docker.internal:11434/v1` |
| Mock | `MODEL_PROVIDER=mock` (default) |

If the chosen provider is missing something, such as an API key, the app still starts: `/config` shows `"provider_ready": false` and `/chat` returns `503` with the reason.

## API

### `POST /chat`

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{
  "message": "What does FastAPI do?",
  "history": [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"}
  ]
}'
```

```json
{
  "reply": "FastAPI is a Python framework for building APIs...",
  "provider": "local",
  "model": "llama3.2",
  "latency_ms": 412,
  "usage": { "prompt_tokens": 21, "completion_tokens": 38 }
}
```

| Field | Rules |
|---|---|
| `message` | required, 1–4000 characters, not blank |
| `history` | optional, up to 20 turns, roles `user` or `assistant` only |
| `system_prompt` | optional, overrides the default |

| Status | Meaning |
|---|---|
| `200` | Reply from the model |
| `422` | Invalid input. The model is never called. |
| `502` | Model backend failed or returned something unusable |
| `503` | Provider not configured, such as a missing or rejected API key |
| `504` | Model backend timed out, after retries |

### `GET /health` · `GET /config`

`/health` is used by Docker's health check. `/config` shows the active provider and whether a key is set, **never the key itself**.

## Reliability

- **Retries:** `429` and `5xx` responses and timeouts are retried with exponential backoff and jitter (`MAX_RETRIES`, default 2). Client errors like `400` are not retried, because sending the same bad request again won't help.
- **Timeouts:** every model call has a limit (`REQUEST_TIMEOUT_S`, default 30s).
- **Validation:** input limits are enforced before any model call, so bad requests cost nothing.
- **Container:** runs as a non-root user, with a health check.

## Tests

```bash
pytest --cov=app
```

36 tests, about 98% coverage. The OpenAI-compatible client is tested against a fake HTTP transport, covering the request format, auth headers, retries, give-up behaviour, timeouts, connection failures and malformed responses, so **no tests need a network connection or an API key**. CI runs lint, formatting checks and tests on Python 3.11–3.13, then builds the Docker image and sends it a real request.

## Project structure

```
app/
├── api/
│   ├── main.py               # app setup, startup/shutdown, /health, /config
│   └── routes/chat.py        # /chat: validation, conversation, error mapping
├── core/config.py            # typed settings from env / .env
└── llm/
    ├── base.py               # Message, Completion, LLMProvider, errors
    ├── openai_compatible.py  # OpenAI + Ollama client with retries
    ├── mock.py               # offline provider
    └── factory.py            # picks the provider from settings
tests/                        # API, client and factory tests
```
