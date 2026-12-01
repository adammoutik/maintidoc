# MaintiDoc — Multimodal & Agentic RAG Platform for SAN Maintenance

MaintiDoc is an end-to-end multimodal Retrieval-Augmented Generation (RAG) and agentic maintenance assistant built for Storage Area Network (SAN) hardware documentation (HPE MSA, Dell PowerVault, SAN-LAB).

It combines persistent dual-collection vector storage (text + visual), hybrid retrieval with local OCR and multilingual reranking, a LangGraph agentic workflow with Model Context Protocol (MCP) CMMS integration, human-in-the-loop (HITL) ticket approval, RBAC security with prompt-injection guardrails, MLflow evaluation/fine-tuning, and a Streamlit + FastAPI + Docker Compose deployment.

---

## Architecture & Roadmap Coverage

| Stage | Implemented Components | Key Files |
| :--- | :--- | :--- |
| **1. Vector Storage** | Persistent Qdrant (`maintidoc_textual` + `maintidoc_visual`), `SHA-256` SQLite registry, `UUIDv5` idempotency, RBAC metadata | [`vector_store.py`](src/maintidoc/storage/vector_store.py), [`extractor.py`](src/maintidoc/ingestion/extractor.py) |
| **2. Hybrid Retrieval & Citations** | Dense + BM25 + CLIP + local OCR (`RapidOCR`) + Markdown/CSV tables + multi-level RRF + multilingual reranker + `CitationValidator` | [`hybrid_search.py`](src/maintidoc/retrieval/hybrid_search.py), [`citations.py`](src/maintidoc/validation/citations.py) |
| **3. Agentic Orchestration** | `LangGraph` workflow (access check, query analysis, bounded RAG loop, MCP lookup, VLM generation, HITL ticket draft) + FastAPI | [`graph.py`](src/maintidoc/agent/graph.py), [`server.py`](src/maintidoc/api/server.py) |
| **4. MCP Server & HITL** | FastMCP service (`get_equipment_history`, `get_open_tickets`, `create_ticket`), SQLite CMMS, content-bound HMAC approval tokens, idempotency | [`server.py`](src/maintidoc/mcp/server.py), [`approval.py`](src/maintidoc/mcp/approval.py), [`cmms_store.py`](src/maintidoc/mcp/cmms_store.py) |
| **5. Security & Governance** | HMAC Bearer auth, 3-level RBAC, `PromptInjectionGuard` (query, docs, OCR, MCP), coded budgets, minimal JSONL audit | [`auth.py`](src/maintidoc/security/auth.py), [`guardrails.py`](src/maintidoc/security/guardrails.py), [`audit.py`](src/maintidoc/security/audit.py) |
| **6. Evaluation & Fine-Tuning** | 150-scenario suite (`Recall@5`, `nDCG@5`, `MRR@10`), CUDA/CPU reranker fine-tuning with 3-way comparison + MLflow | [`dataset_builder.py`](src/maintidoc/evaluation/dataset_builder.py), [`runner.py`](src/maintidoc/evaluation/runner.py), [`finetune_reranker.py`](src/maintidoc/evaluation/finetune_reranker.py) |
| **7. Deployment & Deliverables** | Docker Compose (`qdrant`, `mlflow`, `maintidoc-api`, `maintidoc-ui`), 5-tab Streamlit UI, Telegram/Discord bots, docs | [`app.py`](app.py), [`docker-compose.yml`](docker-compose.yml), [`FICHE_LIMITES.md`](docs/FICHE_LIMITES.md), [`ARCHITECTURE_ET_SOUTENANCE.md`](docs/ARCHITECTURE_ET_SOUTENANCE.md) |

---

## Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **Ollama** (optional, for local LLM/VLM generation; the app also works without Ollama using local extractive synthesis)
- **Docker & Docker Compose** (optional, for containerized deployment)

---

## Quick Start (Local Setup)

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd maintidoc
```

### 2. Install dependencies

Using **uv** (recommended):

```bash
uv sync
```

Or using standard **venv + pip**:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e .
pip install pytest
```

### 3. Configure environment variables

Copy the example environment file:

```bash
# Linux / macOS:
cp .env.example .env
# Windows PowerShell:
Copy-Item .env.example .env
```

Default `.env` values work out of the box for local development:

```env
MAINTIDOC_SECRET_KEY=change-me-in-production-use-32-random-bytes
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
QDRANT_URL=
MLFLOW_TRACKING_URI=sqlite:///mlflow.db
MAINTIDOC_API_URL=http://127.0.0.1:8000
```

> **Note on Ollama:** If you want full VLM/LLM answer generation, install [Ollama](https://ollama.com/) and pull a model (e.g. `ollama pull qwen3:8b`). Otherwise, simply uncheck *"Appeler Ollama"* in the Streamlit sidebar to use local extractive synthesis.

---

## Running the Project

### Option A: Streamlit Web UI (Recommended for trying it out)

The repository already includes sample SAN manuals in `data/manuals/` and a pre-indexed local Qdrant database in `data/vector_store/`, so you can launch the UI immediately:

```bash
# With uv:
uv run streamlit run app.py

# Or with activated venv:
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Option B: FastAPI Backend

```bash
# With uv:
uv run uvicorn maintidoc.api.server:app --host 127.0.0.1 --port 8000

# Or with activated venv:
uvicorn maintidoc.api.server:app --host 127.0.0.1 --port 8000
```

API docs are available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) and the health endpoint at `GET /health`.

> **Important (Local Qdrant Mode):** When `QDRANT_URL` is empty, Qdrant runs in embedded local file mode (`data/vector_store/qdrant_db`), which allows only one process at a time. Run either Streamlit **or** FastAPI in embedded mode, or start a Qdrant server (e.g., via Docker) and set `QDRANT_URL=http://127.0.0.1:6333` in `.env` to run both simultaneously.

### Option C: Full Stack with Docker Compose

Starts Qdrant, MLflow, FastAPI (`:8000`), and Streamlit (`:8501`):

```bash
docker compose up --build
```

- Streamlit UI: [http://localhost:8501](http://localhost:8501)
- FastAPI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Qdrant Dashboard: [http://localhost:6333/dashboard](http://localhost:6333/dashboard)
- MLflow UI: [http://localhost:5000](http://localhost:5000)

---

## Running Tests, Ingestion & Evaluation

### Run the Test Suite

```bash
uv run pytest tests/ -v
# or: pytest tests/ -v
```

### Re-ingest the PDF Corpus

```bash
uv run python scripts/ingest_corpus.py
# Add --force to re-index documents even if SHA-256 hashes match
```

### Run the 150-Scenario Evaluation Suite

```bash
uv run python -m maintidoc.evaluation.runner --output data/eval/eval_report.json
```

### Fine-Tune the Multilingual Reranker (CUDA / CPU + MLflow)

```bash
uv run python -m maintidoc.evaluation.finetune_reranker --epochs 1
```

---

## Demo Users & RBAC Credentials

For API login (`POST /auth/login`) or switching roles in the Streamlit sidebar:

| User ID | Role | Groups | Demo PIN |
| :--- | :--- | :--- | :--- |
| `tech_n1` | `technician_l1` | `tech_n1` | `n1-demo` |
| `tech_n2` | `technician_l2` | `tech_n1`, `tech_n2` | `n2-demo` |
| `supervisor` | `supervisor` | `tech_n1`, `tech_n2`, `supervisor` | `sup-demo` |
| `admin` | `admin` | `tech_n1`, `tech_n2`, `supervisor`, `admin` | `admin-demo` |

---

## Optional Messaging Bots (Telegram / Discord)

Install the optional bot dependencies and configure `TELEGRAM_BOT_TOKEN` or `DISCORD_BOT_TOKEN` in `.env`:

```bash
pip install -e ".[bots]"
```
