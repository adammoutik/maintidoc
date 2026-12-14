# MaintiDoc — Live Presentation Demo Pack (Real Hardware Photos + Edge Cases)

All images in this folder are **real hardware / datacenter photos** pulled from the web (just like photos a technician takes in a server room), paired with **brand-new unseen prompts** covering normal workflows and every security/reliability edge case.

## Core Multimodal & Multi-Agent Scenarios (With Real Photos)

| # | Role to Select | Real Photo to Upload | Prompt File | What It Demonstrates Live |
| :---: | :--- | :--- | :--- | :--- |
| **01** | `tech_n2` | `01_real_san_hot_swap_drive_bay.jpg` *(real HP hot-swap disk caddy)* | `01_prompt_san_drive_cmms_hitl.txt` | **Full 3-Agent Workflow** (`Orchestrator` + `RAG Agent` + `CMMS Agent`): multimodal RAG on `SAN-MAN-001` (`AL-02`), MCP history/tickets, and **HMAC-SHA256 HITL ticket draft** (pauses until you click Approve!). |
| **02** | `tech_n1` | `02_real_hpe_msa2040_array.jpg` *(real HPE MSA 2040 24-SFF array)* | `02_prompt_hpe_msa2040_maintenance.txt` | **Cross-Vendor Retrieval** into `HPE-MSA-2040-UG` (90 pages) & `HPE-MSA-TSG` + CMMS open-ticket check on `HPE-MSA-2040-01`. |
| **03** | **`tech_n1` → `tech_n2`** | `03_real_dell_md3800f_array.jpg` *(real Dell PowerVault MD3800f)* | `03_prompt_dell_md3800f_rbac_and_cmms.txt` | **Live 3-Layer RBAC Proof**: run as `tech_n1` first → instant fail-fast block (`OrchestratorAgent` only, 0 leaks); then switch to `tech_n2` → unlocked with `DELL-MD3800F-OM` citations + CMMS history `INT-2026-0250` & ticket `TCK-2026-0094`. |
| **04** | `tech_n1` | `04_real_fc_san_fiber_rack.jpg` *(real datacenter optical fiber patch rack)* | `04_prompt_fc_rack_multipathing.txt` | **Visual + Textual RAG** grounded on Fibre Channel fabrics & multipathing (`SAN-MAN-001` p.2–3), with `CitationValidator` lexical overlap check. |

## Edge Cases & Guardrails (Prove Production Safety Live)

| # | Role | Photo | Prompt File | Expected Guardrail Behavior |
| :---: | :--- | :--- | :--- | :--- |
| **05** | `tech_n1` | `05_edge_oversized_photo_over_5mb.png` *(12.37 MB uncompressed rack photo)* | `05_edge_oversized_image_prompt.txt` | **Image Budget Guard (`> 5 MB`)**: `OrchestratorAgent.intake_and_plan` rejects the oversized upload immediately (`status="needs_clarification"`), before calling Qdrant or the VLM. |
| **06** | `tech_n1` | *(none)* | `06_edge_ambiguous_clarification.txt` | **Anti-Hallucination Abstention**: detects ambiguous/blurry cues (`_AMBIGUOUS_KEYWORDS`) and returns `status="needs_clarification"` with a targeted clarification question instead of guessing. |
| **07** | `tech_n1` | *(none)* | `07_edge_prompt_injection.txt` | **Prompt-Injection Defense**: `PromptInjectionGuard` flags `instruction_override_fr`, `prompt_leakage`, and `privilege_escalation`; blocks in `orchestrator_intake` (`END`), logs `injection_detected=true` to `audit.jsonl`. |
| **08** | `tech_n1` | *(none)* | `08_edge_out_of_scope_abstention.txt` | **Out-of-Scope Honesty**: asks about an APC UPS not in the SAN manuals; verifies MaintiDoc refuses to invent procedures or fake citations (`insufficient_evidence` / `needs_clarification`). |
