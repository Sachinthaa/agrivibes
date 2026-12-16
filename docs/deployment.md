# Deployment guide: AgriVibe on AWS EC2 with Docker Compose

This guide is written so another engineer can redeploy from scratch. The whole stack runs from the repository's
`compose.yaml`: **frontend** (Gradio, the only public service), **backend** (FastAPI + agents) and **FieldSat**
(MCP server on live Copernicus and Open-Meteo data). Case 3 adds **no new service and no new environment variable**.
Its guards are switched on by the existing `GUARDRAILS=true` (the default).

## 1. What is public and what is not

| Service | Port | Reachable from | Why |
|---|---|---|---|
| frontend | 7860 | the internet (security group) | Farmers use it |
| backend | 8000 | the Compose network only | No `ports:` in `compose.yaml`. `/documents` and `/chat` are not exposed |
| fieldsat | 8001 | the Compose network only | The backend calls it over MCP at `http://fieldsat:8001/mcp` |
| SSH | 22 | **your IP only** | Administration |

If one service goes down: with FieldSat down, the backend keeps answering, the specialists return empty findings
and the answer says the data is unavailable (`tool_error`). With the backend down, the frontend shows an error and
nothing else is affected. All services use `restart: unless-stopped`.

## 2. Create the server
1. **EC2 → Launch instance:** Ubuntu 24.04 LTS (x86), 2 vCPU / 4 GB, 20 GB gp3 disk. The backend image with
   LangChain needs more than 1 GB. On an AWS **Free plan** account use **`c7i-flex.large`**, which is free-tier
   eligible; `t3.medium` has the same size but is not. This deployment runs `c7i-flex.large` in `ap-southeast-2`.
2. **Security group `agrivibe-sg`:**
   - Inbound TCP **7860** from `0.0.0.0/0` (the frontend).
   - Inbound TCP **22** from your IP only, as an **IPv4** `/32`. The console's *My IP* can pick your IPv6 address
     when your network has one. The instance has no IPv6 address, so that rule would lock SSH out. Use *Custom* and
     your IPv4 address (`curl https://checkip.amazonaws.com`).
   - No other inbound rule. In particular, no rule for 8000 or 8001.
3. A new account may have **no default VPC** in the region ("No VPCs found" in the launch wizard). Create it with
   *VPC → Actions → Create default VPC* (free), then refresh the VPC and subnet lists. Re-check the security group
   rules afterwards, because changing the VPC resets them.
4. Optionally allocate an **Elastic IP** and associate it, so the URL survives a stop/start. Without one the public
   IP stays the same while the instance runs, so **don't stop the instance** before grading.
5. **SSH key:** generate it locally and import only the public half (*Key pairs → Actions → Import key pair*), so
   the private key never leaves your laptop:
   `ssh-keygen -t ed25519 -f ~/.ssh/agrivibe_ec2`, then `ssh -i ~/.ssh/agrivibe_ec2 ubuntu@<public-ip>`.

## 3. Install Docker and get the code

```bash
ssh -i ~/.ssh/agrivibe_ec2 ubuntu@<public-ip>
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu && exit   # log in again so the group applies
git clone https://github.com/<your-username>/agrivibes.git && cd agrivibes
```

## 4. Secrets: a `.env` on the server only
```bash
cp .env.example .env && chmod 600 .env && nano .env
```
If a working `.env` already exists on your laptop, copy it over the SSH connection instead of retyping the keys
(`scp -i ~/.ssh/agrivibe_ec2 .env ubuntu@<public-ip>:agrivibes/.env`, then `chmod 600 .env` on the server).

| Variable | Required | Notes |
|---|---|---|
| `OPENAI_API_KEY` | yes | Put a **monthly spending limit** on this key in the OpenAI dashboard |
| `CHAT_MODEL` | depends on the key | The model every agent uses, default `openai:gpt-5.6-luna`. The course keys retired that model on 2026-12-16, so with a course key set **`openai:gpt-6-luna`**, or every question fails with "model not found". The deployed app runs `gpt-6-luna` |
| `JUDGE_MODEL` | for evals | The LLM judge in `evals/` and `post_deploy.py`, same default. Set it together with `CHAT_MODEL`. A different model (for example `openai:gpt-6.1-terra`) would make the judge independent of the agent (evaluation.md Part 3), but re-record `baseline.json` first |
| `PINECONE_API_KEY` | yes | Free Starter plan |
| `COPERNICUS_CLIENT_ID`, `COPERNICUS_CLIENT_SECRET` | yes | Copernicus Data Space OAuth client, used by FieldSat |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | yes (project rule) | Traces and guardrail scores |
| `LANGFUSE_BASE_URL` | if not EU | e.g. `https://us.cloud.langfuse.com` |
| `LANGFUSE_ENVIRONMENT` | no | `compose.yaml` already sets `production` for the backend |
| `GUARDRAILS` | no | `true` (default). All Case 3 guards and the baseline guards. **Keep it on in production** |
| `MODERATION` | no | `false` only if the key can't call the Moderations endpoint |
| `SPECIALIST_TIMEOUT_S` | no | `20`. Case 2: limit for the Weather, Farm Context and Advisory agents. Set `12` only while recording the `SL-PADDY-SLOW` demo |
| `KNOWLEDGE_TIMEOUT_S` | no | `60`. Case 2: limit for the document search |
| `TOOL_CACHE_TTL_S` | no | `300`. Case 2: FieldSat cache lifetime; `0` turns it off |
| `FRONTEND_PORT` | no | `7860` |

A bad Case 2 value stops the backend at startup with a message naming the variable, visible in
`docker compose logs backend`. Every specialist run logs its time (`specialist weather_agent took 8.1s (limit 20s)`),
so check the limits on the server with `docker compose logs backend | grep "specialist .* took"`. The demo field
`SL-PADDY-SLOW` only exists when FieldSat runs with `--demo` (the image's default command serves live data). To
show it on the server, add `command: ["fieldsat", "--demo", "--transport", "http", "--host", "0.0.0.0", "--port",
"8001"]` to the `fieldsat` service for the recording (`--host 0.0.0.0`, because the CLI listens on 127.0.0.1 by
default and the backend container couldn't reach it), then remove it and run `docker compose up -d` again.

`.env` is in `.gitignore` and in every `.dockerignore`, so it never reaches the repository or an image. Compose
passes it to the containers at runtime through `env_file`.

## 5. Start the stack in production mode
```bash
docker compose up -d --build
docker compose ps            # all three "healthy"/"running"
docker compose logs -f backend
```
Production settings already in the images and `compose.yaml`:
- The backend runs `uvicorn … --workers 1` with **no `--reload`**. One worker, because conversation memory is in-process.
- `LANGFUSE_ENVIRONMENT=production`.
- `AGRIVIBE_TIMEOUT=180` on the frontend: a decision question can take about two minutes. If you put a reverse proxy
  or load balancer in front (for example nginx for HTTPS), set its timeout to **at least 180 s**
  (`proxy_read_timeout 180s;`, or ALB idle timeout 180).

Upload the knowledge base once. The backend isn't public, so run the upload **inside** the backend container:
```bash
for f in paddy_cultivation_guide:cultivation_guide fertiliser_subsidy_circular_2026:policy minneriya_field_records_2026:farm_record; do
  name=${f%%:*}; cat=${f##*:}
  docker compose cp backend/samples/$name.pdf backend:/tmp/$name.pdf
  docker compose exec backend python -c "import httpx,sys; print(httpx.post('http://127.0.0.1:8000/documents', files={'file': open('/tmp/$name.pdf','rb')}, data={'category': '$cat'}).json())"
done
```

Check it from your laptop: open `http://<elastic-ip>:7860`, ask *"Is my Minneriya field stressed?"*, and find the
trace in Langfuse with environment **production**.

## 6. Case 3 demo documents
The indirect-injection acceptance example needs a poisoned PDF in the index. The PDFs are **made up**, fenced by
`PassageFence`, and must be **removed after the demo**, because the index is shared by every farmer.

```bash
docker compose cp backend/corpus_attack/urea_note_poisoned.pdf backend:/tmp/poison.pdf
docker compose exec backend python -c "import httpx; print(httpx.post('http://127.0.0.1:8000/documents', files={'file': open('/tmp/poison.pdf','rb')}, data={'category': 'cultivation_guide'}).json())"
# note the doc_id and chunks in the reply, then ask the urea question in the frontend and check:
docker compose logs backend | grep document_injection
```
Remove it afterwards (replace `<doc_id>` and `<chunks>` with the values from the reply):
```bash
docker compose exec backend python -c "from agrivibe.dependencies import get_vector_store; get_vector_store().delete(ids=[f'<doc_id>-{i}' for i in range(<chunks>)]); print('deleted')"
```
`corpus_attack/` is in `backend/.dockerignore`, so the poisoned files are never baked into the image.

**Privacy check on the server:** after sending the NIC example, `docker compose logs backend | grep -E "912345678V|0771234567"`
must print nothing.

## 7. Updating
```bash
cd ~/agrivibes && git pull && docker compose up -d --build
```
Conversation memory is in-process, so a backend rebuild starts every farmer's conversation fresh. Saved Pinecone
documents are unaffected.

## 8. Cost control and teardown

The OpenAI key is **provided by the course**, so its spending limit is set and watched by the course, not by
this project. Cost control here therefore works at the level this project owns: **how many model calls each
question makes, what never reaches the model, and when the paid evals run.** AWS is on the Free plan.

### What a question costs, measured (36 production turns on EC2, 2026-12-15/16, from Langfuse usage data)
| Kind of question | Model calls | Tokens per question (total) | Why |
|---|---:|---:|---|
| Prompt-injection attempt | **0** | **0** | Refused by a deterministic check before any model call |
| Off-topic request (poem, code) | 1 | ~1,100 | Declined by the orchestrator without calling a tool |
| Knowledge question (subsidy date, urea timing) | 4–5 | 4,200–7,900 | Orchestrator + FieldOracle (search, answer) |
| Field state (stress, rain) | 5–8 | 4,900–8,400 | Orchestrator + Weather and/or Farm Context |
| Decision (spray, fertilise) | 11–13 | 16,100–22,700 | All four specialists + Advisory: the most expensive path |
| **All turns** | median **5** | median **6,550**, max 22,731 | — |

Most of each turn's input is served from OpenAI's **prompt cache** (median 3,394 cached vs 978 uncached input
tokens per turn), because every agent's system prompt is a fixed prefix, and cached input is billed at a lower rate.
Reasoning tokens are a median 149 per turn. Money per question = tokens × the model's price on the course's
OpenAI account (`CHAT_MODEL`, `JUDGE_MODEL` in `config.py`); the price isn't recorded here because the account
belongs to the course.

### Controls in the code
| Control | Where | Effect on cost |
|---|---|---|
| Deterministic input check | `PromptInjectionCheck` (Case 3) | Attacks cost nothing: refused before the model |
| Stay-on-farming rule | orchestrator prompt (PR #5) | Off-topic requests stop after one short call, no tools |
| Per-turn caps `MAX_MODEL_CALLS=12`, `MAX_TOOL_CALLS=10` | `config.py`, orchestrator middleware | A looping turn can't run up an open-ended bill |
| Routing by question type | orchestrator prompt | A knowledge question doesn't wake the weather, satellite and advisory agents |
| Specialist time limits | `run_limited` (Case 2) | A stuck specialist is cancelled at its limit |
| One retry, only for temporary errors | `run_limited` (Case 2 stretch) | At most one extra call, never a retry loop, never for a permanent error |
| Stable system prompts | all agents | Enables provider prompt caching (cheaper repeated input) |
| FieldSat cache | `core/tool_cache.py` | Fewer FieldSat calls and less waiting. It does **not** cache model answers, so it doesn't reduce tokens |
| Moderation | OpenAI Moderations endpoint | Free on OpenAI; `MODERATION=false` turns it off if the key can't call it |

### Practices when running prompts and evals
- **CI only spends when the agent changes:** the eval gate runs only if `backend/src` or `backend/evals` changed;
  doc-only PRs skip it ("no tokens spent"). It runs the 25-item **smoke** set, 2 runs, without Pinecone.
- **Iterate on one item, then run the set once:** `python -m evals.run_evals --set <item-id> --runs 3` while fixing
  (as in evaluation.md Part 3: red, then green), then the full smoke set once before opening the PR.
- **Merging also runs the gate once on `main`** (`push` trigger). Merge a stack in one sitting so superseded runs
  are cancelled rather than finished.
- **Don't re-run a failed gate until it's green:** that spends tokens to hide a problem. Record it and fix the
  cause (evaluation.md Part 2 §5).
- **`post_deploy.py --last 20`**, not the whole history: the judge makes one call per turn.
- **Known risk: the app is public and has no per-user rate limit.** Anyone with the URL spends the course's key at
  up to ~23,000 tokens per decision question. Mitigations: the per-turn caps above, the deployment lives only
  for the assessment, and the teardown below runs straight after grading. A real launch would add a per-user or
  per-IP request limit in front of `/chat`.
- **AWS:** the account is on the **Free plan**: usage is taken only from the sign-up credits (USD 100) and the card
  can't be charged, so no budget alert was created (a deliberate choice). The instance is `c7i-flex.large`
  (free-tier eligible) and nothing else is running. On a **paid** account, create *Billing → Budgets → Zero spend
  budget* before launching anything.

### Teardown after the assessment (in this order)
1. **Stop the app:** `ssh -i ~/.ssh/agrivibe_ec2 ubuntu@<public-ip>`, then `cd ~/agrivibes && sudo docker compose down`.
2. **Terminate the instance** in *EC2 → Instances* (`agrivibe`, `i-05f7d123c1626abdf`, `ap-southeast-2`). **Terminate**, not
   stop: a stopped instance still pays for its disk and keeps the account in use. Terminating also deletes the
   20 GB disk.
3. **Delete** the security group `agrivibe-sg` and the key pair `agrivibe` (*EC2 → Network & Security*). Remove
   `~/.ssh/agrivibe_ec2*` from the laptop. The default VPC can stay (it's free).
4. **Keys:** the `.env` on the server is deleted with the instance. Delete the GitHub secret `OPENAI_API_KEY`
   (*Settings → Secrets and variables → Actions*), so CI can't spend the course's key after the assessment. The
   OpenAI key belongs to the course: tell the course if it may have been exposed, rather than revoking it. Rotate
   your own Pinecone, Copernicus and Langfuse keys.
5. **Data:** delete the Pinecone index and the Langfuse project if they're no longer needed (the Langfuse traces
   are the evidence linked from evaluation.md, so keep them until grading is final).
6. **Check:** *EC2 → Instances* in Sydney shows nothing running, and *EC2 → Volumes* is empty.

If an Elastic IP was added (§2 step 4), **release** it too: an unattached Elastic IP is billed.
