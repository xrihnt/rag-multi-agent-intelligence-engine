# RAG Multi-Agent Intelligence Engine

> A production-shaped Retrieval-Augmented Generation engine built with **LangChain**, **LangGraph**, **Qdrant**, and local/open-source models served through **Ollama** — with a self-correcting multi-agent workflow, hybrid retrieval, neural reranking, per-claim citation grounding, caching, observability, and a Next.js dashboard.

[![CI](https://github.com/xrihnt/rag-multi-agent-intelligence-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/xrihnt/rag-multi-agent-intelligence-engine/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js 15](https://img.shields.io/badge/Dashboard-Next.js%2015-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Author](https://img.shields.io/badge/Author-Arihant%20Jain-blue?logo=github)](https://github.com/xrihnt)

---

## Table of Contents

- [Overview](#overview)
- [Feature Highlights](#feature-highlights)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
  - [Option A — Docker Compose (recommended)](#option-a--docker-compose-recommended)
  - [Option B — Local Python](#option-b--local-python)
  - [Optional Web Dashboard](#optional-web-dashboard)
- [How to Use](#how-to-use)
  - [Ingest documents](#ingest-documents)
  - [Ask a question](#ask-a-question)
  - [Run an evaluation](#run-an-evaluation)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Answer Grounding & Safety](#answer-grounding--safety)
- [Evaluation & CI](#evaluation--ci)
- [Web Dashboard](#web-dashboard)
- [Development](#development)
- [Deployment Notes](#deployment-notes)
- [Author](#author)
- [License](#license)

---

## Overview

This project implements a full RAG pipeline that goes beyond "embed → retrieve → generate":

1. **Ingests** PDFs, Markdown, text, CSV, and JSON with content-hash deduplication.
2. **Chunks** documents semantically or recursively, preserving metadata.
3. **Indexes** chunks both in Qdrant (dense vectors) and a persisted BM25 index (sparse).
4. **Orchestrates** a LangGraph multi-agent workflow: planner → hybrid retriever → cross-encoder reranker → answer agent → critic.
5. **Self-corrects**: if grounding is weak and retry budget remains, a rewrite node expands the query and retries retrieval.
6. **Refuses gracefully**: if grounding still fails, it exits with a structured `insufficient_evidence` response instead of fabricating an answer.
7. **Verifies every sentence**: per-claim citations are checked against the cited chunks, and answers with too many unsupported sentences are rejected.
8. **Caches and observes**: SQLite-backed caches for embeddings, reranker scores, and answers; JSON logs, trace IDs, counters, latency percentiles, and a `/metrics` endpoint.
9. **Ships a dashboard**: a Next.js 15 UI for querying, inspecting citations/traces, uploading documents, browsing the corpus, running evals, and watching metrics.

> **Provider policy:** this project intentionally uses **no Claude or OpenAI SDKs**. LLM calls go through Ollama, and embeddings run locally through Sentence Transformers.

---

## Feature Highlights

| Area | Capabilities |
|------|--------------|
| **Ingestion** | PDF / Markdown / TXT / CSV / JSON loaders, metadata preservation, SHA-256 content-hash deduplication, multipart upload endpoint |
| **Chunking** | Recursive splitting or semantic chunking (embedding-based breakpoints), configurable size/overlap |
| **Retrieval** | Dense Qdrant search, BM25 sparse index, Reciprocal Rank Fusion (`RRF_K=60`), two-stage retrieve → rerank |
| **Reranking** | Neural cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), keyword heuristic fallback, or disabled |
| **Source confidence** | Multiplies reranker score by freshness (half-life decay) × trust (glob weights) × dense/BM25 agreement |
| **Multi-agent graph** | Planner, retriever, answer agent, critic, query rewriter, fallback node, finalizer (LangGraph) |
| **Grounding** | Answer-level grounding score + per-claim citation verification (term-overlap or NLI verifier), structured answers mode |
| **Evaluation** | JSONL eval harness, happy-path + adversarial datasets, captured fixtures for offline replay, CI regression gate |
| **Caching** | One SQLite database with embedding / cross-encoder / answer namespaces and TTL |
| **Observability** | JSON structured logs with per-query trace IDs, counters, p50/p95/p99 latency samples, `/metrics`, optional LangSmith |
| **API** | FastAPI with SSE streaming, optional API-key auth, per-identity token-bucket rate limiting, concurrency backpressure |
| **Dashboard** | Next.js 15 + Tailwind 4 UI with dark mode: query, ingest, eval, corpus, metrics, trace sidebar, source inspector |
| **Infrastructure** | Docker multi-stage build, Docker Compose (API + Qdrant + Ollama), Makefile, GitHub Actions CI |

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest[Ingestion Pipeline]
        A[Documents] --> B[Loaders + Dedup]
        B --> C[Chunking]
        C --> D[Embeddings]
        D --> E[(Qdrant)]
        B --> F[BM25 Index]
    end

    subgraph Query[Query Workflow]
        Q[Question] --> P[Planner]
        P --> R[Hybrid Retriever]
        E -.dense.-> R
        F -.sparse.-> R
        R --> RR[Reranker + Source Confidence]
        RR --> ANS[Answer Agent - Ollama]
        ANS --> CR[Critic: Grounding + Claim Check]
        CR -->|pass| FIN[Finalize]
        CR -->|fail, retries left| RW[Rewrite Query]
        RW --> R
        CR -->|fail, budget exhausted| FB[Insufficient Evidence Fallback]
    end
```

### Runtime Flow

1. **Ingestion** loads source files into LangChain `Document` objects, normalizes metadata, and removes duplicate chunks by content hash.
2. **Chunking** produces retrieval-sized units (recursive or semantic).
3. **Embeddings** are generated locally with Sentence Transformers and upserted into **Qdrant**.
4. A **BM25 index** is persisted alongside (for hybrid search).
5. The user question enters the **LangGraph workflow**. The planner decides the path; the retriever pulls a candidate pool (`RETRIEVE_K=20`).
6. **Hybrid retrieval** fuses dense and BM25 lists with Reciprocal Rank Fusion.
7. The **reranker** narrows candidates to `TOP_K=6`, adjusted by source-confidence signals.
8. The **answer agent** drafts a grounded answer using an Ollama model, requiring `[n]` citations.
9. The **critic** checks overall grounding and per-claim support.
10. On failure with retry budget left, the **rewrite node** appends high-signal terms from retrieved context and loops back to retrieval.
11. On exhausted retries, the **fallback node** emits a structured refusal (`status: "insufficient_evidence"`) with a reason.
12. **Observability** records timings, counters, trace IDs, and grounding scores throughout.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the deep dive.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Language** | Python 3.11+ |
| **Orchestration** | LangChain, LangGraph |
| **Vector database** | Qdrant (`qdrant-client`) |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2` by default) |
| **LLM runtime** | Ollama (`mistral:7b`, `llama3.1:8b`) |
| **Sparse retrieval** | BM25 (`rank-bm25`) |
| **API** | FastAPI + Uvicorn, Pydantic v2, SSE streaming |
| **Caching** | SQLite |
| **Evaluation** | Custom harness, pytest, fixture replay |
| **Frontend** | Next.js 15, React 19, Tailwind CSS 4, TypeScript |
| **Infra** | Docker, Docker Compose, GitHub Actions |
| **Tooling** | Ruff, pytest, pytest-asyncio, Make |

---

## Project Structure

```text
.
├── .github/workflows/ci.yml      # Lint, test, eval gate, Docker build
├── data/
│   ├── raw/                      # Source documents (drop files here)
│   ├── processed/                # Generated BM25 index, caches
│   └── eval/
│       ├── seed_cases.jsonl      # Happy-path evaluation cases
│       ├── adversarial_cases.jsonl # Cases the engine must refuse
│       └── fixtures/             # Captured outputs for offline replay
├── docs/ARCHITECTURE.md          # Detailed design notes
├── scripts/
│   ├── eval_ci.py                # CI evaluation gate
│   ├── eval_capture.py           # Refresh fixtures from a live stack
│   └── load_test.py              # Concurrency / latency load tester
├── src/rag_engine/
│   ├── api/                      # FastAPI app + auth/rate limiting
│   ├── agents/                   # LangGraph state, graph, structured answers
│   ├── cache/                    # SQLite store + embedding/reranker/answer caches
│   ├── chunking/                 # Recursive / semantic chunkers
│   ├── config/                   # Pydantic settings
│   ├── embeddings/               # Embedding provider factory
│   ├── evaluation/               # Grounding, claim checks, NLI verifier, harness, fixtures
│   ├── ingestion/                # Loaders, dedup, pipeline
│   ├── observability/            # Counters, logging, tracing, backpressure
│   ├── retrieval/                # BM25, hybrid RRF, rerankers, source confidence, query rewriter
│   ├── routing/                  # Model router + token budgeting
│   ├── tools/                    # Structured query helpers
│   ├── utils/                    # Tokenization helpers
│   ├── vectorstore/              # Qdrant integration
│   └── cli.py                    # rag-ingest / rag-eval entrypoints
├── tests/                        # 26 pytest modules
├── web/                          # Next.js 15 dashboard
├── Dockerfile                    # Multi-stage production image
├── docker-compose.yml            # API + Qdrant + Ollama
├── pyproject.toml                # Package metadata, deps, tool config
├── Makefile                      # Common dev commands
└── LICENSE                       # MIT
```

---

## Quick Start

### Option A — Docker Compose (recommended)

**Prerequisites:** Docker Desktop / Docker Engine with Compose.

1. **Create your environment file:**

   ```bash
   cp .env.example .env
   ```

2. **Start the stack** (API + Qdrant + Ollama):

   ```bash
   docker compose up -d
   ```

   The API starts immediately. The Qdrant collection is created on first ingest, and the LLM connection is opened lazily on the first `/query`.

3. **Pull local models into Ollama:**

   ```bash
   docker compose exec ollama ollama pull llama3.1:8b
   docker compose exec ollama ollama pull mistral:7b
   ```

4. **Add documents** to `data/raw/` (bind-mounted into the API container) and ingest:

   ```bash
   curl -X POST http://localhost:8000/ingest \
     -H "Content-Type: application/json" \
     -d '{"source_path":"data/raw"}'
   ```

5. **Ask a question:**

   ```bash
   curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question":"What are the main themes in the ingested documents?"}'
   ```

6. **Start the dashboard** (optional — see [below](#optional-web-dashboard)).

### Option B — Local Python

1. **Start only the infrastructure:**

   ```bash
   docker compose up -d qdrant ollama
   docker compose exec ollama ollama pull llama3.1:8b
   docker compose exec ollama ollama pull mistral:7b
   ```

2. **Create a virtual environment and install the package:**

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

3. **Ingest and serve:**

   ```bash
   rag-ingest --source data/raw
   uvicorn rag_engine.api.main:app --reload
   ```

### Optional Web Dashboard

```bash
cd web
cp .env.local.example .env.local   # set RAG_API_URL if not http://localhost:8000
npm install
npm run dev
```

Open <http://localhost:3000>. The dashboard's API routes proxy to FastAPI, so the backend URL never reaches the browser and CORS stays simple.

---

## How to Use

### Ingest documents

CLI:

```bash
rag-ingest --source data/raw
```

HTTP:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_path":"data/raw"}'
```

Or upload files directly:

```bash
curl -X POST http://localhost:8000/ingest/upload \
  -F "files=@path/to/document.pdf"
```

The response reports indexed chunks and the number of duplicates removed.

### Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Summarize the key points in the documents."}'
```

Useful request fields:

| Field | Default | Description |
|-------|---------|-------------|
| `question` | — (required, min 3 chars) | User question |
| `filters` | `null` | Optional metadata filters passed to retrieval |
| `bypass_cache` | `false` | Skip the answer cache for a fresh run |
| `structured_answers` | `null` | Per-request override for structured JSON answers |
| `claim_verifier_mode` | `null` | Per-request override: `"overlap"` or `"nli"` |

Key response fields:

- `answer` — final grounded answer (or a structured refusal)
- `status` — `"ok"` or `"insufficient_evidence"`
- `grounding_score` and `grounded_claim_rate`
- `claim_grounding` — per-sentence citations and support scores
- `citations` — cited source chunks
- `iteration` — number of feedback-loop retries
- `pipeline_trace` — per-node timings
- `warnings` and fallback `reason`

Streamed SSE variant:

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"How does hybrid retrieval work?"}'
```

### Run an evaluation

```bash
# Markdown report against the default seed dataset (live stack)
rag-eval --cases data/eval/seed_cases.jsonl --format markdown

# Offline replay using a captured fixture (no Qdrant / Ollama needed)
rag-eval --cases data/eval/seed_cases.jsonl --fixture data/eval/fixtures/seed.json
```

Refresh fixtures from a live stack:

```bash
python scripts/eval_capture.py \
  --cases data/eval/seed_cases.jsonl \
  --fixture data/eval/fixtures/seed.json
```

---

## API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| `GET` | `/health` | Public | Service health check (`status`, `environment`) |
| `GET` | `/livez` | Public | Liveness probe |
| `GET` | `/metrics` | Public | Counters + latency sample summary |
| `POST` | `/query` | Optional API key | Run a question through the graph |
| `POST` | `/query/stream` | Optional API key | SSE stream of tokens / updates / final result |
| `POST` | `/ingest` | Optional API key | Ingest a server-side path or directory |
| `POST` | `/ingest/upload` | Optional API key | Upload files (multipart) and ingest |
| `POST` | `/eval/run` | Optional API key | Run evaluation on `seed` or `adversarial` (limit 1–100) |
| `POST` | `/eval/stream` | Optional API key | Stream evaluation progress/results via SSE |
| `GET` | `/corpus/stats` | Optional API key | Corpus counts / collection info |
| `GET` | `/corpus/sources` | Optional API key | List ingested source documents |
| `GET` | `/corpus/source` | Optional API key | Inspect a single source |

**Authentication:** when `API_KEYS_CSV` is set, protected endpoints require header `X-API-Key: <key>`. Leaving it empty disables auth for local development.

**Rate limiting & backpressure:** each identity gets a token bucket (`RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_BURST`). Too many concurrent `/query` or `/ingest` calls are rejected with `429` and `Retry-After`.

---

## Configuration

Settings are read from environment variables / `.env` (see `.env.example` for a starter file).

### Application & infrastructure

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_NAME` | `rag-multi-agent-intelligence-engine` | Application name |
| `APP_ENV` | `local` | Environment label |
| `LOG_LEVEL` | `INFO` | Logging level |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_COLLECTION` | `documents` | Qdrant collection name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `CHAT_MODEL_FAST` | `mistral:7b` | Fast chat model |
| `CHAT_MODEL_REASONING` | `llama3.1:8b` | Reasoning chat model |
| `CHAT_MODEL_STRUCTURED` | `llama3.1:8b` | Model for structured answers |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformers model |
| `TOKEN_ENCODING` | `cl100k_base` | tiktoken encoding for token budgeting |
| `LOG_FORMAT` | `json` | `json` or `text` logging |

### Ingestion & chunking

| Variable | Default | Description |
|----------|---------|-------------|
| `CHUNK_SIZE` | `900` | Chunk size (≥ 200) |
| `CHUNK_OVERLAP` | `120` | Chunk overlap |
| `CHUNKING_MODE` | `recursive` | `recursive` or `semantic` |
| `SEMANTIC_BREAKPOINT_TYPE` | `percentile` | Semantic breakpoint strategy |
| `ENABLE_INGEST_DEDUP` | `true` | Skip duplicate chunks by SHA-256 hash |
| `BM25_INDEX_PATH` | `data/processed/bm25_index.pkl` | Persisted BM25 index path |

### Retrieval & reranking

| Variable | Default | Description |
|----------|---------|-------------|
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` (dense + BM25) or `dense` |
| `RETRIEVE_K` | `20` | First-stage candidate pool |
| `TOP_K` | `6` | Final chunks kept after reranking |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `MAX_CONTEXT_TOKENS` | `6000` | Context token budget |
| `RERANKER_MODE` | `cross_encoder` | `cross_encoder`, `keyword`, or `disabled` |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `ENABLE_SOURCE_CONFIDENCE` | `true` | Multiply rerank score by confidence |
| `FRESHNESS_HALF_LIFE_DAYS` | `365` | Freshness decay half-life |
| `AGREEMENT_BOOST` | `1.2` | Boost when dense + BM25 both ranked a doc |
| `SOURCE_WEIGHTS` | `{}` | JSON glob → trust multiplier map |

### Grounding & feedback loop

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_FEEDBACK_LOOP` | `true` | Allow rewrite-and-retry loop |
| `GROUNDING_THRESHOLD` | `0.6` | Minimum grounding score to skip retry |
| `MAX_RETRY_ITERATIONS` | `1` | Retry cap (0–3) |
| `ENFORCE_PER_CLAIM_CITATIONS` | `true` | Gate on per-claim grounded rate |
| `CLAIM_SUPPORT_THRESHOLD` | `0.2` | Per-claim support floor |
| `MIN_GROUNDED_CLAIM_RATE` | `0.5` | Fraction of claims that must be grounded |
| `CLAIM_VERIFIER_MODE` | `overlap` | `overlap` heuristic or `nli` cross-encoder |
| `NLI_MODEL` | `cross-encoder/nli-deberta-v3-base` | NLI verifier model |
| `STRUCTURED_ANSWERS` | `false` | Force JSON `{claims: [...]}` answers |

### Caching, security & limits

| Variable | Default | Description |
|----------|---------|-------------|
| `CACHE_ENABLED` | `true` | Master cache toggle |
| `CACHE_PATH` | `data/processed/cache.sqlite` | SQLite cache file |
| `CACHE_TTL_SECONDS` | `86400` | Cache entry TTL |
| `ANSWER_CACHE_ENABLED` | `true` | Toggle answer cache independently |
| `API_KEYS_CSV` | `""` | Comma-separated API keys (empty = auth disabled) |
| `RATE_LIMIT_PER_MINUTE` | `60` | Token bucket refill rate |
| `RATE_LIMIT_BURST` | `20` | Token bucket capacity |
| `MAX_CONCURRENT_QUERIES` | `4` | Backpressure ceiling for queries |
| `MAX_CONCURRENT_INGEST` | `1` | Backpressure ceiling for ingest |
| `BACKPRESSURE_RETRY_AFTER_SECONDS` | `5` | `Retry-After` value on 429 |

### Evaluation & tracing

| Variable | Default | Description |
|----------|---------|-------------|
| `EVAL_BASELINE_GROUNDING` | `0.0` | CI floor for seed mean grounding |
| `EVAL_BASELINE_STATUS_MATCH_RATE` | `0.0` | CI floor for status match rate |
| `LANGCHAIN_TRACING_V2` | `false` | Enable LangSmith tracing |
| `LANGCHAIN_PROJECT` | `rag-multi-agent-engine` | LangSmith project name |
| `LANGCHAIN_API_KEY` | unset | LangSmith API key |

---

## Answer Grounding & Safety

The engine is designed to answer only what the corpus supports:

- **Answer-level grounding** scores citation density, term overlap with retrieved context, and hedging language.
- **Per-claim grounding** splits the answer into sentences, parses each `[n]` citation, and verifies the cited chunks actually support the sentence. Unsupported claims lower `grounded_claim_rate`.
- **Feedback loop**: failing answers trigger a bounded deterministic query rewrite (adds high-frequency terms from top chunks) and retry retrieval. `iteration` in the response shows how many retries ran.
- **Explicit refusal**: when retries are exhausted, the fallback node returns a structured `insufficient_evidence` response with `citations` cleared and a `reason` (`no_retrieved_context`, `low_per_claim_grounding`, or `low_grounding_after_retry`). Only `status="ok"` answers are cached.
- **Adversarial coverage**: the adversarial eval dataset asserts that out-of-corpus and false-premise questions are refused.

---

## Evaluation & CI

### Datasets

- `data/eval/seed_cases.jsonl` — happy-path questions the engine should answer.
- `data/eval/adversarial_cases.jsonl` — questions the engine should refuse (`expected_status: insufficient_evidence`).

Each case can specify `must_cite` substrings and `expected_terms`; the harness reports grounding, citation hit rate, term recall, iterations, status, and latency.

### Runners

- **Fixture runner** — replays captured outputs from `data/eval/fixtures/{seed,adversarial}.json`; used in CI so no models are downloaded.
- **Stub runner** — fallback when no fixture exists.
- **Live runner** — `rag-eval` without `--fixture` drives the real graph.

### CI workflow (`.github/workflows/ci.yml`)

Runs on pushes and pull requests to `main`:

1. Checkout + Python 3.11
2. Install dependencies (`pip install -e ".[dev]"`)
3. **Lint** — `ruff check src tests`
4. **Test** — `pytest`
5. **Eval gate** — `python scripts/eval_ci.py` with `EVAL_BASELINE_GROUNDING=0.5` and `EVAL_BASELINE_STATUS_MATCH_RATE=1.0`
6. **Docker build** — `docker build -t rag-engine:ci .`

---

## Web Dashboard

The frontend in `web/` is a Next.js 15 App Router application with a proxy layer (`app/api/**`) that forwards requests to FastAPI via `RAG_API_URL`.

Pages:

- **Query** (`/`) — ask questions, stream tokens, view answers with inline citations, per-claim grounding, trace sidebar, and source inspector.
- **Ingest** (`/ingest`) — upload files and trigger ingestion runs.
- **Eval** (`/eval`) — run seed/adversarial evals with live progress and metrics.
- **Corpus** (`/corpus`) — inspect indexed sources and corpus stats.
- **Metrics** (`/metrics`) — counters, latency charts, and runtime health.

Features: dark/light theme (no flash on load), citation flashing, downloadable trace export, and sparkline/latency charts.

---

## Development

```bash
# Install with dev tools
pip install -e ".[dev]"

# Run the API with hot reload
uvicorn rag_engine.api.main:app --reload
# or
make api

# Lint
ruff check src tests
# or
make lint

# Test suite
pytest
# or
make test

# Load testing (against a running API)
python scripts/load_test.py --concurrency 32 --requests 5
python scripts/load_test.py --mode stream --concurrency 16 --requests 3
python scripts/load_test.py --concurrency 16 --requests 10 --bypass-cache
```

See [scripts/README.md](scripts/README.md) for load-testing details and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for internals.

---

## Deployment Notes

- `Dockerfile` builds a two-stage `python:3.11-slim` image running as a non-root `app` user with a healthcheck on `/health`.
- `docker-compose.yml` runs the full local stack: API, Qdrant, Ollama.
- `vercel.json` is included for lightweight FastAPI deployments, but for real RAG workloads deploy the API as a long-running container and use managed/long-running Qdrant + model serving. Vercel is best suited as a thin API gateway or frontend host.
- Ollama parallelism can be raised for load tests: `OLLAMA_NUM_PARALLEL=8 OLLAMA_MAX_QUEUE=1024 ollama serve`.

---

## Author

**Arihant Jain** — GitHub: [@xrihnt](https://github.com/xrihnt)

## License

MIT © Arihant Jain. See [LICENSE](LICENSE) for details.
