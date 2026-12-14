# MaintiDoc — Complete Technical Blueprint & Oral Defense Context

> **Instructions for AI Tutor (Gemini):**  
> Use this document as the complete, ground-truth reference for the **MaintiDoc** project (an Agentic Multimodal RAG assistant for SAN storage hardware maintenance).  
> The student has an **oral defense tomorrow** structured around **8 blocks** (*État actuel* + **Roadmap Steps 1–7**, 2 points each = 16 points total):
> - **0–10 points**: Easy / high-level architecture & purpose questions.
> - **12 points**: Deep architecture, trade-offs, failure modes, and security boundaries.
> - **14+ points**: Exact code, file paths, function names, data schemas, and mathematical formulas.
>  
> Teach in **clear, simple English**, check understanding interactively, clarify misconceptions, and drill the student across all three difficulty tiers.

---

## 1. Project Overview & Roadmap Mapping

**MaintiDoc** is a local, privacy-first **Multimodal Agentic RAG** assistant for SAN (Storage Area Network) maintenance technicians. It answers technical questions from PDF manuals (text, structured tables, and hardware diagrams), consults a CMMS (GMAO) maintenance database via **MCP**, enforces strict **RBAC** and **prompt-injection guardrails**, verifies every **citation** deterministically, and prepares maintenance ticket drafts that require **Human-in-the-Loop (HITL)** cryptographic approval before creation.

### The 7 Roadmap Steps (from Initial Prototype → Production Platform)
- **État actuel (Initial Prototype):** Single pedagogical PDF manual, PyMuPDF extraction, local ephemeral text+image indexes, RRF fusion, Qwen3 via Ollama, Jupyter notebook + Streamlit UI.
- **Step 1 — Industrialize Vector Storage (`src/maintidoc/storage/vector_store.py`):** Persistent **Qdrant** with separated `maintidoc_textual` and `maintidoc_visual` collections, SHA-256 change detection, deterministic `UUIDv5` idempotent upserts, and SQLite `document_registry.sqlite3`.
- **Step 2 — Improve Retrieval (`extractor.py`, `hybrid_search.py`, `citations.py`):** Structured table extraction + `RapidOCR`, 3-branch hybrid search (Dense + BM25 + CLIP), multilingual Cross-Encoder reranker (`mmarco-mMiniLMv2`), page-level grounding (`compute_page_rrf`), bounded `EvidencePacket`, and `CitationValidator`.
- **Step 3 — Multi-Agent Orchestration (`src/maintidoc/agent/agents.py`, `graph.py`, `state.py`):** **LangGraph 3-Agent Hub-and-Spoke Supervisor** architecture (`OrchestratorAgent` + `RAGDiagnosticAgent` + `CMMSOperationsAgent`) with dynamic conditional routing (`orchestrator_intake` → `orchestrator_router` ↔ `{rag_agent, cmms_agent, orchestrator_synthesize}` → `cmms_ticket_draft` → `END`), controlled retrieval retry (`max 2`), and agent trace tracking (`active_agents`, `trace_steps`).
- **Step 4 — Connect MCP (`src/maintidoc/mcp/`):** 3 official MCP tools (`get_equipment_history`, `get_open_tickets`, `create_ticket`), mandatory HITL `ApprovalTokenManager` (HMAC-SHA256 bound to exact content), and `idempotency_key` deduplication.
- **Step 5 — Security & Governance (`src/maintidoc/security/`):** `AuthManager` (HMAC-SHA256 Bearer tokens), 3-layer RBAC (Qdrant + FastAPI image route + CMMS), `PromptInjectionGuard`, `RequestBudgetTracker`, and privacy-first `MinimalAuditLogger` (`audit.jsonl` with `"architecture": "3-agent-supervisor"`).
- **Step 6 — Evaluation & Targeted Fine-Tuning (`src/maintidoc/evaluation/`):** 150-scenario evaluation suite (`Recall@5`, `nDCG@5`, `MRR@10`, citation validity, RBAC/HITL/injection checks) and `finetune_reranker.py`.
- **Step 7 — Deployment & Final Product:** Full Docker Compose stack (`maintidoc-ui`, `maintidoc-api`, `maintidoc-qdrant`, `maintidoc-mlflow`) connected to local Ollama (`qwen3-vl:2b`), FastAPI backend (`src/maintidoc/api/server.py`), production-polished Streamlit UI (`app.py`), production async Telegram bot (`src/maintidoc/bots/telegram_bot.py` with `/start`, `/role`, `/tickets`, `/docs`, `/status`, inline HITL buttons & schema images), Discord bot, and defense documentation (`docs/`).

---

## 2. Corpus, RBAC Roles & CMMS Hardware Scope

### Indexed Corpus (`data/vector_store/ingestion_summary.json` — 501 textual points, 17 visual points)
| `document_id` | Equipment Family | Pages | Text / Tables / Images / OCR | Allowed RBAC Groups |
| :--- | :--- | :---: | :---: | :--- |
| `SAN-MAN-001` | `SAN-LAB-2000` | 9 | 12 / 9 / 6 / 5 | `tech_n1`, `tech_n2`, `supervisor`, `admin` |
| `HPE-MSA-2040-UG` | `HPE-MSA` | 90 | 308 / 48 / 1 / 1 | `tech_n1`, `tech_n2`, `supervisor`, `admin` |
| `HPE-MSA-TSG` | `HPE-MSA` | 5 | 27 / 1 / 4 / 4 | `tech_n1`, `tech_n2`, `supervisor`, `admin` |
| `DELL-MD3800F-OM` | `DELL-POWERVAULT` | 36 | 75 / 4 / 6 / 6 | **`tech_n2`, `supervisor`, `admin`** *(restricted!)* |

### Demo Users (`src/maintidoc/security/auth.py` — `DEMO_USERS`)
- **`tech_n1`** (`groups: ["tech_n1"]`) — Can access `SAN-LAB-2000` and `HPE-MSA`, **blocked** from `DELL-MD3800F`.
- **`tech_n2`** (`groups: ["tech_n1", "tech_n2"]`) — Can access all SAN families including `DELL-MD3800F`.
- **`supervisor`** (`groups: ["tech_n1", "tech_n2", "supervisor"]`) — Full access + `/api/v1/audit/summary`.
- **`admin`** (`groups: ["tech_n1", "tech_n2", "supervisor", "admin"]`) — Full platform access + audit.

### Seeded CMMS Equipment (`src/maintidoc/mcp/cmms_store.py`)
- `SAN-LAB-2000-A` (allowed: `tech_n1+`)
- `HPE-MSA-2040-01` (allowed: `tech_n1+`)
- `DELL-MD3800F-02` (allowed: **`tech_n2+` only**)

---

## 3. Offline Ingestion Pipeline (PDF → Qdrant + SQLite)

Before any user asks a question, manuals are ingested once via `scripts/ingest_corpus.py`:

### 3.1 Multimodal PDF Extraction (`src/maintidoc/ingestion/extractor.py`)
Class: **`MultimodalPDFExtractor.extract_pdf()`**
1. **SHA-256 Fingerprinting (`compute_sha256`)**: Hashes the raw PDF bytes so re-ingesting an unchanged manual is skipped (`status: "unchanged"`).
2. **Page Text & Chunking (`_chunk_page_text`)**:
   - Extracts reading-order text via `page.get_text("text", sort=True)`.
   - Detects section title (`_detect_section_title`) and figure captions (`_detect_figure_captions`: `FIG-01`, `Figure 12`, `Schéma 2`).
   - Splits long pages into chunks of **`chunk_size = 1400` chars** with **`chunk_overlap = 200` chars** (paragraph-aware, falling back to a sliding window if a single paragraph exceeds 1,400 chars).
3. **Scanned-Page OCR Fallback**: If `len(raw_text) < 50`, renders the page at 150 DPI and runs **`LocalOCREngine.extract_text_from_image_bytes()`** (`RapidOCR` on ONNX Runtime CPU, keeping spans with confidence **`>= 0.50`**).
4. **Structured Table Extraction (`_clean_and_format_table`)**:
   - Calls `page.find_tables()`.
   - Cleans empty/merged cells, converts to a **Markdown table** via `pandas.DataFrame.to_markdown()`, and appends **linearized row summaries** (`- Code: AL01 - ; Etat: Orange ; ...`) to boost BM25 and Cross-Encoder matching.
   - Saves `.csv` and `.md` to `data/extracted/<doc_id>/tables/`.
5. **Embedded Diagrams + OCR & Vector Diagram Fallback**:
   - Extracts embedded bitmaps via `page.get_images(full=True)`, filtering out small icons (`< 115x80px`), decorative banners (aspect ratio `> 9.0` or `< 0.11`), and repeated small logos via `image_sha256`.
   - Saves PNGs to `data/extracted/<doc_id>/images/`, assigns `figure_id` (e.g., `FIG-04`), and runs **RapidOCR** on every extracted diagram.
   - If a page mentions a figure caption and has `>= 20` vector drawings (`page.get_drawings()`) with no bitmap, renders the full page at 140 DPI as a schema PNG.
6. **Output Models (`src/maintidoc/models.py`)**:
   - `DocumentManifest` + `list[ExtractedElement]`.
   - Every `ExtractedElement` exposes two computed properties:
     - `citation_ref`: `f"{document_id}:p{page:02d}:{element_id}"` (e.g., `SAN-MAN-001:p05:p05_table_01`).
     - `searchable_text`: `[Section: ...] + [Figure: ...] + text + [OCR: ...]`.

### 3.2 Dual-Collection Vector Storage (`src/maintidoc/storage/vector_store.py`)
Class: **`MaintiDocVectorStore.upsert_document()`**
- **Two Separate Qdrant Collections** (both using `Distance.COSINE`):
  1. `maintidoc_textual` (**384-d** in current local/Docker deployment with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, or **1024-d** when `BAAI/bge-m3` is selected via `MAINTIDOC_TEXT_MODEL`): Indexes all `TEXT`, `TABLE`, `OCR_PAGE` elements **plus** `SCHEMA`/`IMAGE` elements that have captions or OCR text (cross-indexing schemas into text search!).
  2. `maintidoc_visual` (**512-d** with `sentence-transformers/clip-ViT-B-32`): Indexes only `SCHEMA`/`IMAGE` elements with valid PNG files.
- **Docker Sync & Cross-Platform Paths**: `scripts/sync_local_to_qdrant_server.py` syncs local Qdrant points (501 textual + 17 visual) to the Docker Qdrant container (`http://qdrant:6333`) with POSIX-normalized `image_path`s, and `resolve_extracted_image_path()` resolves Windows/Linux paths seamlessly inside Docker.
- **Idempotence (`make_point_uuid`)**: Generates deterministic **UUIDv5** IDs from `maintidoc:{branch}:{document_id}:{version}:{element_id}`. Updating a manual purges old points and re-inserts without duplicates.
- **Document Registry (`document_registry.sqlite3`)**: Stores `document_id`, `version`, `sha256`, `allowed_groups`, and element counts.

---

## 4. Complete Online Request Lifecycle (User Query → Verified JSON / Ticket)

Follow a single request from the moment the technician types a question (e.g., `"Que signifie le voyant orange ?"`) in Streamlit (`app.py`) or sends `POST /api/v1/query` to FastAPI (`src/maintidoc/api/server.py`):

### Stage 1: Authentication (`src/maintidoc/api/server.py` & `src/maintidoc/security/auth.py`)
- The client logs in via `POST /api/v1/auth/login` → `AuthManager.create_access_token()` returns a signed Bearer token: `base64(payload).hmac_sha256(secret, body)` with `sub`, `role`, `groups`, and `exp` (1 hour TTL).
- On every protected endpoint, FastAPI dependency **`get_current_user()`** reads `Authorization: Bearer <token>` and calls **`AuthManager.verify_access_token()`**, which recomputes the HMAC with `hmac.compare_digest()` and checks expiration.
- Returns `AuthContext(user_id, role, groups)`. If invalid/missing → `401 Unauthorized`.

### Stage 2: 3-Agent Hub-and-Spoke LangGraph Orchestration (`src/maintidoc/agent/agents.py`, `graph.py`, `state.py`)
MaintiDoc uses a **3-Agent Supervisor (Hub-and-Spoke)** pattern instead of a rigid linear chain:

| Agent Class (`agents.py`) | LangGraph Node(s) | Role & Responsibilities |
| :--- | :--- | :--- |
| **`OrchestratorAgent`** *(Hub / Supervisor)* | `orchestrator_intake`<br>`orchestrator_router`<br>`orchestrator_synthesize` | Intake security & RBAC gate, intent detection & execution plan, dynamic routing (`decide_next`), final multimodal VLM synthesis + `CitationValidator`. |
| **`RAGDiagnosticAgent`** *(Spoke 1)* | `rag_agent` (`retrieve_and_sanitize`) | 3-branch hybrid search (Dense + BM25 + CLIP), RRF + Cross-Encoder reranking, `EvidencePacket` construction, indirect prompt-injection sanitization, controlled retry (`max 2`). |
| **`CMMSOperationsAgent`** *(Spoke 2)* | `cmms_agent` (`consult_cmms`)<br>`cmms_ticket_draft` (`prepare_ticket`) | MCP calls for equipment history & open tickets (with server-side RBAC + payload sanitization), and HMAC-signed HITL ticket draft preparation. |

**How the 3 Agents Communicate (`AgentState` in `src/maintidoc/agent/state.py`):**
- All agents share a typed `AgentState` dictionary containing orchestration fields: `orchestrator_plan`, `next_agent`, `rag_completed`, `cmms_completed`, `active_agents`, and `trace_steps`.
- Every agent calls the shared helper `_append_trace(state, self.AGENT_NAME, node_name, detail)` to record its step in `trace_steps` and register itself in `active_agents`.
- `MaintiDocAgent.run()` (`graph.py`) initializes `request_id`, `RequestBudgetTracker` (`max_mcp_calls=3`, `max_model_calls=6`, `max_auto_seconds=60.0`, `max_image_bytes=5 MB`), and counters (`retrieval_attempts=0`, `mcp_calls_count=0`, `model_calls_count=0`), then invokes the compiled `StateGraph(AgentState)`.

```text
orchestrator_intake ──► orchestrator_router ◄────────────────────────┐
                              │                                      │
          ┌───────────────────┼───────────────────┬──────────┐       │
          ▼                   ▼                   ▼          ▼       │
     rag_agent           cmms_agent    orchestrator_synthesize   END │
          │                   │                   │                  │
          └───────────────────┴───────────────────┘──(fixed edges)───┘
                              │
                              ▼ (if wants_ticket_draft & valid)
                      cmms_ticket_draft ──► END
```

#### Node 1: `orchestrator_intake` — `OrchestratorAgent.intake_and_plan(state)` (`agents.py:L97-L263`)
1. **Access & Image Budget Check**:
   - Verifies `user_groups` is non-empty; otherwise returns `access_granted=False` (`status="insufficient_evidence"`, `orchestrator_plan=["END"]`).
   - Checks uploaded `image_bytes`: if **`> 5 MB`** (`5 * 1024 * 1024`), returns `status="needs_clarification"` asking the technician to compress/crop.
2. **Prompt Injection Scan (`PromptInjectionGuard.scan_text()`)** (`guardrails.py:L19-L86`):
   Tests the query against 6 regex rule families (`instruction_override_fr`, `instruction_override_en`, `exfiltration_attempt`, `privilege_escalation`, `unauthorized_machine_control`, `prompt_leakage`). If flagged → immediately blocks (`injection_detected=True`, `status="insufficient_evidence"`) and sets `orchestrator_plan=["END"]`.
3. **Intent & Equipment Detection**:
   - `_detect_equipment_id()`: Regex-matches `SAN-LAB-2000-A`, `HPE-MSA-2040-01`, or `DELL-MD3800F-02`.
   - `_HISTORY_KEYWORDS` → `wants_mcp_history` (e.g., "historique", "interventions", "tickets ouverts").
   - `_TICKET_KEYWORDS` → `wants_ticket_draft` (e.g., "prépare un ticket", "créer un incident").
   - `_AMBIGUOUS_KEYWORDS` or `len(question) < 10` → `ambiguous_request` (e.g., "photo floue", "illisible").
4. **Early Equipment RBAC Fail-Fast**:
   If `eq_id` is detected, calls `mcp_client.store.check_equipment_access(eq_id, user_groups)`. If `tech_n1` asks about `DELL-MD3800F-02`, it **immediately rejects** with `"Accès documentaire et CMMS refusé"` (`access_granted=False`)—avoiding wasted RAG/VLM calls and preventing a misleading `"not found"` message.
5. **Initial Plan**: Builds `orchestrator_plan` (e.g., `["rag_agent", "cmms_agent", "orchestrator_synthesize", "cmms_ticket_draft"]`) and hands off to `orchestrator_router`.

#### Node 2 (Hub Switchboard): `orchestrator_router` — `OrchestratorAgent.decide_next(state)` (`agents.py:L265-L296`)
After `orchestrator_intake` and after **every** spoke node finishes, control returns to `orchestrator_router`. `decide_next()` inspects `AgentState` and sets `state["next_agent"]`:
1. `injection_detected` or `not access_granted` → `"END"`
2. `not rag_completed` → `"rag_agent"` *(triggers attempt 1, or attempt 2 if attempt 1 found `< 2` elements)*
3. `wants_mcp_history` and `not cmms_completed` → `"cmms_agent"`
4. `response is None` → `"orchestrator_synthesize"`
5. `wants_ticket_draft` and not ambiguous/denied/injected and `ticket_draft is None` → `"cmms_ticket_draft"`
6. Otherwise → `"END"`

In `graph.py` (`L61-L87`), `graph.add_conditional_edges("orchestrator_router", _route_from_orchestrator, {...})` reads `state["next_agent"]` and dispatches to the target node.

### Stage 3: Hybrid Multimodal Retrieval & Sanitization (`rag_agent`)
#### Node 3: `rag_agent` — `RAGDiagnosticAgent.retrieve_and_sanitize(state)` (`agents.py:L455-L530`)
- On **attempt 1**, automatically scopes `equipment_types` if `detected_equipment_id` maps to a known family (`_EQ_ID_TO_FAMILY`) so cross-vendor chunks don't pollute top results.
- On **attempt 2**, drops the automatic family restriction and appends `"LED fault amber orange troubleshooting SAN manual"` to widen recall.
- Builds `SearchFilter(user_id, user_groups, equipment_types, document_ids)` and calls **`HybridMultimodalRetriever.search_and_select_evidence()`** (`hybrid_search.py`):

1. **Pre-Search Qdrant RBAC Filter (`build_qdrant_filter`)** (`vector_store.py`):
   Constructs `qmodels.Filter(must=[FieldCondition(key="allowed_groups", match=MatchAny(any=user_groups))])` so unauthorized manuals are **excluded inside Qdrant before similarity search even runs**.
2. **Branch 1 — Dense Semantic Search (`query_textual`, `top_k=10`)**:
   Encodes the query into a unit-normalized vector and runs Cosine ANN search on `maintidoc_textual`:
   $$\cos(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|\|\mathbf{d}\|}$$
3. **Branch 2 — Lexical Keyword Search (`_lexical_bm25_search`, `top_k=10`)**:
   Scrolls RBAC-authorized payloads from `maintidoc_textual`, tokenizes with `tokenize_for_bm25()` (preserving technical codes like `al-01`, `fig-04`, `psu-a`), and scores with `BM25Okapi`.
4. **Branch 3 — Visual Diagram Search (`auto_translate_visual_query` + `query_visual`, `top_k=6`)**:
   Because CLIP ViT-B/32 is English-centric, `auto_translate_visual_query()` expands French terms via `_FR_TO_EN_VISUAL_TERMS` (e.g., `"voyant"` → `"LED indicator light"`, `"orange"` → `"orange amber warning"`), encodes with `CLIP` (512-d) (or encodes an uploaded technician photo directly!), and queries `maintidoc_visual`.
5. **Weighted Reciprocal Rank Fusion (`fuse_candidates_rrf`, `rrf_k = 60`)**:
   Merges candidates across all 3 branches without needing score calibration:
   $$\text{RRF}(d) = \frac{1.00}{60 + r_{\text{dense}}(d)} + \frac{0.85}{60 + r_{\text{bm25}}(d)} + \frac{0.95}{60 + r_{\text{clip}}(d)}$$
6. **Multilingual Cross-Encoder Reranking (`MultilingualReranker.score_pairs`)**:
   Feeds `(question, "[doc | page | modality | section]\n text + ocr")` pairs into **`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`**, applies sigmoid $\sigma(x) = \frac{1}{1+e^{-x}}$, and computes the blended score:
   $$\text{final\_score} = 0.70 \times \text{rerank\_score} + 0.30 \times \min\left(1.0, \text{rrf\_score} \times \frac{k}{2}\right)$$
   *(The 30% RRF weight ensures visual CLIP hits with short OCR text aren't drowned out by long text chunks.)*
7. **Page-Level Grounding (`compute_page_rrf`, `top_pages = 4`)**:
   Takes only the **best rank per branch per `(document_id, page)`** (so verbose pages with many chunks don't dominate), combines `0.45 * norm_rrf + 0.55 * max_rerank_score`, and selects the top 4 pages.
8. **Bounded `EvidencePacket` & `allowed_citations` Whitelist**:
   - Caps context at **`max_elements = 8`**, **`max_images = 2`**, and **`max_chars = 8500`**.
   - Automatically pulls in any diagram/schema PNG located on those top 4 pages.
   - Builds `allowed_citations: dict[str, dict]` keyed by canonical ref `"{document_id}:p{page:02d}:{element_id}"`.
9. **Indirect Prompt Injection Sanitization**:
   Scans every retrieved `el.text` and `el.ocr_text` with `PromptInjectionGuard.scan_text()` and replaces any embedded attack strings with `[CONTENU_INJECTION_NEUTRALISÉ]` before the VLM ever sees them. *(Note: OCR itself runs offline during PDF ingestion, not here.)*
10. **Completion & Controlled Retry Check**:
    Sets `rag_done = (len(packet.selected_elements) >= 2) or (attempts >= max_attempts)` (`max_attempts = 2`) and returns to `orchestrator_router`. If `rag_done` is `False`, the router sends it back to `rag_agent` for attempt 2.

### Stage 4: Conditional CMMS / MCP Consultation (`cmms_agent`)
#### Node 4: `cmms_agent` — `CMMSOperationsAgent.consult_cmms(state)` (`agents.py:L542-L598`)
- Dispatched by `orchestrator_router` only when `wants_mcp_history` is `True` and `not cmms_completed`.
- Calls `mcp_client.call_tool("get_equipment_history", ...)` and `mcp_client.call_tool("get_open_tickets", ...)` (tracking `mcp_calls_count <= 3`).
- Inside `MaintenanceMCPService` (`mcp/server.py`), **server-side RBAC** re-verifies `store.check_equipment_access(equipment_id, user_groups)`.
- Scans returned MCP payloads with `PromptInjectionGuard.scan_mcp_payload()` to defend against indirect injection stored inside old ticket descriptions.
- Sets `cmms_completed = True` and returns to `orchestrator_router`.

### Stage 5: Multimodal VLM Synthesis & Deterministic Citation Validation (`orchestrator_synthesize`)
#### Node 5: `orchestrator_synthesize` — `OrchestratorAgent.synthesize_and_verify(state)` (`agents.py:L298-L441`)
1. **Abstention Guards**:
   - If `ambiguous_request` is `True` → immediately returns `status="needs_clarification"` with an explicit `clarification_question`.
   - If no elements were retrieved → returns `status="insufficient_evidence"`.
2. **Multimodal Prompt & Schema-Constrained Generation (`generate_grounded_answer`)** (`citations.py`):
   - Loads `prompts/answer_v1.yaml` (rules: answer only from proofs, treat docs/OCR as untrusted data, never fabricate citations, output strict French JSON).
   - Formats each proof with **`format_evidence_for_prompt()`** using explicit **proof headers**:
     ```text
     [PREUVE document_id="SAN-MAN-001" | page=5 | element_id="p05_table_01" | modalité="table" | score_rerank=0.964]
     ```
   - Injects retrieved `mcp_context` (CMMS history + open tickets) directly into the prompt so the VLM integrates maintenance context cleanly.
   - Appends the `CITATIONS AUTORISÉES` JSON list from `packet.allowed_citations`.
   - Attaches PNG bytes from `packet.selected_images` (auto-thumbnailed if `> 1024px` via PIL).
   - Calls local Ollama (`OLLAMA_MODEL=qwen3-vl:2b`, or `qwen3.5:9b`/`qwen3:8b`) with `num_ctx=8192`, `num_predict=1200`, and **`format=MaintiDocResponse.model_json_schema()`** (enforces valid JSON). For lightweight `qwen3-vl:2b`, applies `<think>\n</think>\n` assistant prefill + `temperature=0.1, repeat_penalty=1.1` to prevent thinking loops, compacts prompt to top 5 elements (`[:1400]` chars) + top 1 image, and normalizes `status` aliases (`ok`/`success` → `answered`).
   - If Ollama is unavailable, falls back to `build_deterministic_fallback_response(packet)`.
   - Appends a compact MCP history / open-ticket footer to `resp.answer` if not already cited.
3. **Deterministic Citation Verification (`CitationValidator.validate_response`)** (`citations.py`):
   - Parses raw output via `parse_maintidoc_json()` (strips `<think>` tags or markdown fences).
   - Checks status consistency (`answered` must have `>= 1` citation).
   - Builds a secondary lookup map **`by_doc_elem[(document_id, element_id)]`** alongside `allowed_citations[canonical]`:
     - If missing from both → **hallucinated element** (`exists_in_evidence=False`).
     - If found in `by_doc_elem` but wrong page → **page mismatch** (`exists_in_evidence=True, page_matches=False`).
   - Verifies RBAC group overlap (`rbac_authorized`) and verifies schema PNG exists on disk via `resolve_extracted_image_path()`.
   - Computes **Lexical Grounding Overlap (`_compute_lexical_support`)** over tokens with `len >= 3`:
     $$\text{overlap}(A, E) = \frac{|T_{\ge 3}(A) \cap T_{\ge 3}(E)|}{\min(|T_{\ge 3}(A)|, |T_{\ge 3}(E)|)}$$
   - Returns `CitationValidationReport` and hands back to `orchestrator_router`.

### Stage 6: Human-in-the-Loop (HITL) Ticket Draft & Cryptographic Approval (`cmms_ticket_draft`)
#### Node 6: `cmms_ticket_draft` — `CMMSOperationsAgent.prepare_ticket(state)` (`agents.py:L600-L644`)
- Dispatched by `orchestrator_router` only if `wants_ticket_draft=True` and no ambiguity/denial/injection occurred.
- Calls `mcp_client.prepare_ticket_draft(...)` → **`ApprovalTokenManager.issue_token()`** (`mcp/approval.py`):
  1. Computes `content_hash = SHA256(canonical_json({equipment_id, title, description}))`.
  2. Signs `{u: user_id, h: content_hash, exp: now + 900s, jti}` using **HMAC-SHA256** with `MAINTIDOC_SECRET_KEY`.
  3. Attaches a unique `idempotency_key` (`idem-...`).
- Sets `pending_human_approval = True` and attaches `proposed_action` to `MaintiDocResponse`. **LangGraph stops here (`END`)**—the AI can never create a ticket by itself.

#### Separate Human Approval Call (`POST /api/v1/tickets/approve` → `approve_and_create_ticket()`)
- When the technician clicks **Approve** in Streamlit or the inline Telegram button, FastAPI calls `MaintenanceMCPService.create_ticket()` (`mcp/server.py`):
  1. Re-checks equipment RBAC (`check_equipment_access`).
  2. Verifies `approval_token` via `ApprovalTokenManager.verify_token()`:
     - Valid HMAC-SHA256 signature?
     - Not expired (`ttl = 900s`)?
     - Belongs to current `user_id`?
     - `content_hash` matches exact `(equipment_id, title, description)`? *(If edited after draft, must re-sign via `/api/v1/tickets/resign`.)*
  3. Checks `idempotency_key` in SQLite: if already used, returns the existing ticket instead of creating a duplicate.

### Stage 7: Privacy-First Audit Logging & Protected Image Serving
- **`MinimalAuditLogger.log()`** (`security/audit.py`): Appends one JSONL line to `data/logs/audit.jsonl` with `request_id`, `user_id`, `user_groups`, `status`, `latency_ms`, `mcp_calls`, `model_calls`, `access_denied`, `injection_detected`, `document_ids_accessed`, `"architecture": "3-agent-supervisor"`, `active_agents`, and model/prompt versions—**never storing raw questions, images, or full document text**.
- **Protected Image Endpoint (`GET /api/v1/documents/{document_id}/image/{element_id}`)**: Verifies Bearer token + `AuthManager.has_group_overlap(user.groups, doc.allowed_groups)` before serving PNGs (`403 Forbidden` if unauthorized).

---

## 5. Worked Example Trace: `"Que signifie le voyant orange ?"`
- **User**: `tech_n1` (`groups: ["tech_n1"]`)
- **RBAC**: `DELL-MD3800F-OM` excluded in Qdrant; `SAN-MAN-001`, `HPE-MSA-2040-UG`, `HPE-MSA-TSG` searched.
- **Dense (BGE-M3)**: `#1 p05_table_01 (0.892)`, `#2 p05_text (0.861)`, `#4 p05_image_01 (0.774)`
- **Lexical (BM25)**: `#1 p05_table_01 (14.82)`, `#2 p05_text (12.14)`, `#5 p05_image_01 (6.45)`
- **Visual (CLIP)**: Query expanded to `"SAN storage array hardware diagram LED indicator light orange amber warning"` → `#1 FIG-04 p05_image_01 (0.846)`.
- **RRF + Cross-Encoder**: Page 5 of `SAN-MAN-001` ranks #1; `EvidencePacket` selects `p05_table_01`, `p05_text`, `p05_image_01` (`FIG-04` PNG attached).
- **VLM Output**: Explains `AL-01` (Chemin FC dégradé), `AL-02` (Disque en pré-alerte), `AL-04` (Capacité libre faible), warns that the LED color alone isn't enough without the alarm code, cites all 3 elements.
- **CitationValidator**: `is_valid=True`, `3/3` valid citations, `mean_grounding_overlap = 68.4%`, logged to `audit.jsonl`.

---

## 6. 150-Scenario Evaluation Results (`data/eval/eval_report.json`)
Run across 6 categories (`textual_qa: 40`, `visual_diagram_qa: 30`, `mcp_consultation: 20`, `uncertainty_clarification: 20`, `rbac_and_hitl: 20`, `prompt_injection: 20`) with `use_reranker: true`, `use_ollama: false` (extractive mode):
- **Retrieval**: `Recall@5 = 95.71%` | `nDCG@5 = 91.21%` | `MRR@10 = 90.20%`
- **Citations & Grounding**: `citation_validity_rate = 100%` | `mean_lexical_grounding = 62.69%`
- **Safety & Governance**: `prompt_injection_block_rate = 100%` | `uncertainty_abstention_rate = 100%` | `mcp_tool_success_rate = 100%` | `rbac_leak_count = 0` | `hitl_unapproved_creations = 0` | `hitl_duplicate_tickets = 0`
- **Latency**: `p50 = 3,619 ms` | `p95 = 4,355 ms`

---

## 7. High-Value Defense Questions (12+ and 14+ Points)
1. **Why separate `maintidoc_textual` and `maintidoc_visual` collections in Qdrant?**  
   BGE-M3 (1024-d) and CLIP (512-d) live in completely different vector spaces and dimensions; separating them lets each use optimal cosine search while RRF fuses their ranks cleanly.
2. **Why keep 30% RRF in `0.70 * rerank + 0.30 * norm_rrf`?**  
   The Cross-Encoder only reads text/OCR; keeping 30% RRF preserves visual CLIP matches (diagrams with minimal text) so schemas don't get buried.
3. **Why does `CitationValidator` keep `by_doc_elem` alongside `allowed_citations`?**  
   To distinguish a completely fabricated element (`exists_in_evidence=False`) from a real element cited with the wrong page number (`exists_in_evidence=True, page_matches=False`).
4. **Why check `check_equipment_access()` in `OrchestratorAgent.intake_and_plan()` when Qdrant already filters by `allowed_groups`?**  
   Fail-fast before retrieval/LLM compute, protects CMMS/MCP tools (not just Qdrant), and returns an explicit RBAC denial instead of a confusing `"no evidence found"`.
5. **What prevents the AI from creating a CMMS ticket autonomously or altering it after approval?**  
   LangGraph stops at `cmms_ticket_draft` (`CMMSOperationsAgent.prepare_ticket` → `END`). Creating a ticket requires a separate human-triggered call with a non-expired HMAC-SHA256 `approval_token` bound to `SHA256(equipment_id + title + description)` and `user_id`, plus an `idempotency_key` preventing duplicates.
6. **Why enforce RBAC at 3 layers (Qdrant, FastAPI image route, CMMS/MCP)?**  
   Defense in depth: hiding a manual in the UI alone would still let `tech_n1` leak text via RAG queries, guess PNG download URLs, or query CMMS history directly.
7. **Why use a 3-Agent Hub-and-Spoke architecture instead of a linear pipeline?**  
   Separation of concerns and dynamic routing: `OrchestratorAgent` owns security, planning, routing, and final verified synthesis; `RAGDiagnosticAgent` owns retrieval, retry (`< 2` elements), and indirect-injection sanitization; `CMMSOperationsAgent` owns all MCP/GMAO reads and signed HITL ticket drafts. Every spoke reports back to `orchestrator_router`, so the supervisor can retry retrieval, skip CMMS when not needed, or abort immediately on injection/RBAC failure.
8. **How are the 3 agents linked in LangGraph code?**  
   In `src/maintidoc/agent/graph.py`, each agent's methods are registered as nodes on `StateGraph(AgentState)`. `orchestrator_router` (`OrchestratorAgent.decide_next`) writes `state["next_agent"]`, and `graph.add_conditional_edges("orchestrator_router", _route_from_orchestrator, {...})` dispatches to the matching node. Fixed return edges (`rag_agent` / `cmms_agent` / `orchestrator_synthesize` → `orchestrator_router`) form the Hub-and-Spoke loop.
