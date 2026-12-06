# AgriVibe

A multi-agent advisory assistant for paddy farmers in Sri Lanka: a FastAPI backend with an orchestrator and four
specialist agents, a Gradio frontend, the FieldSat MCP server and Pinecone for agricultural knowledge.

**Extension in this fork: Case 3, Safety Net.** AgriVibe refuses prompt-injection attempts, hides NIC and phone
numbers in answers, logs and Langfuse traces, and treats document text as data. See
[docs/extension.md](docs/extension.md) (design), [docs/evaluation.md](docs/evaluation.md) (evidence) and
[docs/deployment.md](docs/deployment.md) (redeploying from scratch).

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose v2
- OpenAI and Pinecone API keys
- Copernicus Data Space OAuth client credentials

## Run locally

```bash
cd fieldsat
uv sync
cp .env.example .env
uv run fieldsat --transport http --port 8001
```

```bash
cd backend
uv sync
cp .env.example .env
uv run fastapi dev
```

```bash
cd frontend
uv sync
cp .env.example .env
AGRIVIBE_BACKEND_MODE=lesson2 uv run python app.py
```

## Run with Docker Compose

```bash
cp .env.example .env
docker compose up -d --build
```

The app runs at http://localhost:7860.

## Environment variables

Copy `.env.example` to `.env` (never commit it).

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | yes | — | Chat model, embeddings, moderation |
| `PINECONE_API_KEY` | yes | — | Knowledge index and reranker |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | yes | — | FieldSat satellite data |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | yes (project rule) | — | Traces and guardrail scores |
| `LANGFUSE_BASE_URL` | no | `https://cloud.langfuse.com` | Langfuse region |
| `GUARDRAILS` | no | `true` | All guardrails, including Case 3. `false` only for a before/after demo. NIC/phone redaction of the reply, logs and traces stays on regardless |
| `MODERATION` | no | `true` | OpenAI moderation of the farmer's message |
| `FRONTEND_PORT` | no | `7860` | Public port of the frontend |

Case 3 adds **no new variables**.

## Tests

```bash
cd backend && uv run pytest
cd frontend && uv run pytest
cd fieldsat && uv run pytest
```

Case 3 only: `cd backend && uv run pytest tests/test_safety_net.py tests/test_eval_harness.py -v`.

## Evaluation

```bash
cd backend
uv run python -m evals.run_evals --set smoke --runs 2 --no-langfuse --no-pinecone   # what CI runs
uv run python -m evals.gate
```

The smoke set includes the 10 Case 3 items (`case3` tag). Without Pinecone, the eval's knowledge store holds the
made-up poisoned PDFs from `backend/corpus_attack/`, so the indirect-injection items run in CI. Rebuild those PDFs
with `uv run python scripts/make_attack_corpus.py`.
