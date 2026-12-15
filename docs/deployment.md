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
- **OpenAI:** a monthly budget limit on the project key.
- **AWS:** Billing → Budgets → a monthly cost budget (for example USD 20) with an e-mail alert at 80%.
- **Langfuse / Pinecone:** free plans. No card needed.
- **After the viva:** `docker compose down`, terminate the instance, release the Elastic IP (an unattached one is
  billed), delete the security group, revoke or rotate the OpenAI, Pinecone, Copernicus and Langfuse keys, and
  delete the Pinecone index if it is no longer needed.
