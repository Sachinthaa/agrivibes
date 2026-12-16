# AgriVibe

A multi-agent advisory assistant for paddy farmers in Sri Lanka: a FastAPI backend with an orchestrator and four
specialist agents, a Gradio frontend, the FieldSat MCP server and Pinecone for agricultural knowledge.

**Extensions in this fork:**
- **Case 3, Safety Net.** AgriVibe refuses prompt-injection attempts, hides NIC and phone numbers in answers, logs
  and Langfuse traces, and treats document text as data.
- **Case 2, Slow and Broken Tools.** Every specialist has a time limit. `/chat` names the specialists that timed
  out, failed or returned no data in a `missing` list, and the answer says what was unavailable. FieldSat's
  read-only results are cached for a few minutes.
  A temporary error gets one retry inside the same time limit, and a failing tool no longer crashes `/chat`.
- **The post-deploy loop, run once.** Off-topic requests on the deployed app were judged
  (`evals.post_deploy`), reviewed, promoted to the golden set (`evals.promote_trace`) and fixed. The gate now
  checks them on every PR.

See [docs/extension.md](docs/extension.md) (design), [docs/evaluation.md](docs/evaluation.md) (evidence) and
[docs/deployment.md](docs/deployment.md) (redeploying from scratch).

**Submission links:**
| What | Where |
|---|---|
| Deployed app (AWS EC2, Docker Compose) | http://52.64.76.21:7860 |
| Demo video (acceptance examples, a failure scenario and Langfuse traces) | [Watch on Google Drive](https://drive.google.com/file/d/1lHevdkBVF5t8QoQS1IF_zW5BkETSoIHO/view?usp=sharing) (plays in the browser); a copy is in [docs/demo-video.mp4](docs/demo-video.mp4) (download) |
| Design notes, with non-goals and acceptance criteria | [docs/extension.md](docs/extension.md), [docs/design/](docs/design/) |
| Evaluation report: tests, CI gate results, manual runs on the deployed system | [docs/evaluation.md](docs/evaluation.md) |
| Deployment guide, cost control and teardown | [docs/deployment.md](docs/deployment.md) |
| Pull requests, merged into `main` | [Closed PRs](https://github.com/Sachinthaa/agrivibes/pulls?q=is%3Apr+is%3Aclosed) |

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

**On Windows** (no Docker needed): FieldSat needs the IANA time-zone data that Linux ships and Windows doesn't.
Run it with `uv run --with tzdata fieldsat --demo --transport http --port 8001`. `--demo` serves the fixed
verification fields (`SL-PADDY-MINNERIYA`, `SL-PADDY-SLOW`, `SL-PADDY-SAT-FAIL`, …). In PowerShell, set the
frontend variable with `$env:AGRIVIBE_BACKEND_MODE='lesson2'` before `uv run python app.py`.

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
| `CHAT_MODEL` | depends on the key | `openai:gpt-5.6-luna` | The model every agent uses. The course keys retired `gpt-5.6-luna` on 2026-12-16: with a course key, set `openai:gpt-6-luna` (the deployed app runs this) |
| `JUDGE_MODEL` | for evals | `openai:gpt-5.6-luna` | The LLM judge in `evals/` and `post_deploy.py`. Set it together with `CHAT_MODEL`. The farmers' answers never use it |
| `PINECONE_API_KEY` | yes | — | Knowledge index and reranker |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | yes | — | FieldSat satellite data |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | yes (project rule) | — | Traces and guardrail scores |
| `LANGFUSE_BASE_URL` | no | `https://cloud.langfuse.com` | Langfuse region |
| `GUARDRAILS` | no | `true` | All guardrails, including Case 3. `false` only for a before/after demo. NIC/phone redaction of the reply, logs and traces stays on regardless |
| `MODERATION` | no | `true` | OpenAI moderation of the farmer's message |
| `SPECIALIST_TIMEOUT_S` | no | `20` | Case 2. Seconds the Weather, Farm Context or Advisory agent may take before it is cancelled and named in `missing`. More than 0, at most 300. Use `12` for the `SL-PADDY-SLOW` demo (its satellite takes 20 s; at 8 s, healthy calls on a slow network were cut too) |
| `KNOWLEDGE_TIMEOUT_S` | no | `60` | Case 2. The document search's own limit: it needs several model calls (measured median 17 s, max 57 s). Same range |
| `TOOL_CACHE_TTL_S` | no | `300` | Case 2. Seconds a FieldSat result is reused. `0` turns the cache off. At most 86 400 |
| `FRONTEND_PORT` | no | `7860` | Public port of the frontend |

Case 3 adds no new variables. Case 2's three are validated at startup: a bad value stops the app with a
message that names the variable. `CHAT_MODEL` and `JUDGE_MODEL` come from the starter code; switching the model is
a setting, not a code change.

## Tests

```bash
cd backend && uv run pytest
cd frontend && uv run pytest
cd fieldsat && uv run pytest
```

Case 3 only: `cd backend && uv run pytest tests/test_safety_net.py tests/test_eval_harness.py -v`.
Case 2 only: `cd backend && uv run pytest tests/test_resilience.py tests/test_tool_cache.py -v`.

## Evaluation

```bash
cd backend
uv run python -m evals.run_evals --set smoke --runs 2 --no-langfuse --no-pinecone   # what CI runs
uv run python -m evals.gate
```

The smoke set includes the 10 Case 3 items (`case3` tag) and the 8 Case 2 items (`case2` tag, checked with
`must_be_missing` / `must_not_be_missing`). In evals, the fake FieldSat's `SL-PADDY-SLOW` sleeps 60 s, so it is
always cut off by the time limit. Without Pinecone, the eval's knowledge store holds the
made-up poisoned PDFs from `backend/corpus_attack/`, so the indirect-injection items run in CI. Rebuild those PDFs
with `uv run python scripts/make_attack_corpus.py`.
