"""Définition des 3 agents collaboratifs MaintiDoc (1 Orchestrateur + 2 Agents spécialisés).

Architecture Hub-and-Spoke sous LangGraph :
1. `OrchestratorAgent` (`orchestrator_agent`) :
   - Contrôle d'accès RBAC, garde anti-injection, détection d'intention et planification.
   - Routeur central (`decide_next`) délégant aux agents spécialisés.
   - Synthèse multimodale finale (`synthesize_and_verify`) et validation des citations.
2. `RAGDiagnosticAgent` (`rag_diagnostic_agent`) :
   - Recherche hybride multimodale (Qdrant Dense + BM25 + CLIP + Reranker Cross-Encoder)
     avec boucle de reformulation bornée et assainissement anti-injection.
3. `CMMSOperationsAgent` (`cmms_operations_agent`) :
   - Consultation MCP (historique des interventions et tickets ouverts) avec RBAC serveur.
   - Préparation de brouillon de ticket signé HMAC-SHA256 soumis à validation humaine (HITL).
"""
from __future__ import annotations

import io
import os
import re
from typing import Any

from PIL import Image

from maintidoc.agent.state import AgentState
from maintidoc.mcp.client import MaintenanceMCPClient
from maintidoc.models import (
    CitationValidationReport,
    EvidencePacket,
    MaintiDocResponse,
    SearchFilter,
)
from maintidoc.retrieval.hybrid_search import HybridMultimodalRetriever
from maintidoc.security.guardrails import PromptInjectionGuard
from maintidoc.validation.citations import (
    CitationValidator,
    build_deterministic_fallback_response,
    generate_grounded_answer,
)

_EQUIPMENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SAN-LAB-2000-A", re.compile(r"\bsan[-\s]?lab(?:[-\s]?2000(?:[-\s]?a)?)?\b", re.IGNORECASE)),
    ("HPE-MSA-2040-01", re.compile(r"\b(?:hpe[\s-]?)?msa[\s-]?(?:2040|1050|2060)(?:[-\s]?01)?\b", re.IGNORECASE)),
    ("DELL-MD3800F-02", re.compile(r"\b(?:dell[\s-]?)?(?:powervault[\s-]?)?md38[02]0f?(?:[-\s]?02)?\b", re.IGNORECASE)),
]

_EQ_ID_TO_FAMILY: dict[str, str] = {
    "SAN-LAB-2000-A": "SAN-LAB-2000",
    "HPE-MSA-2040-01": "HPE-MSA",
    "DELL-MD3800F-02": "DELL-POWERVAULT",
}

_HISTORY_KEYWORDS = re.compile(
    r"\b(?:historique|interventions?|derni[èe]res?\s+interventions?|tickets?\s+ouverts?|history|open\s+tickets?|cmms|gmao|d[ée]j[àa]\s+eu)\b",
    re.IGNORECASE,
)

_TICKET_KEYWORDS = re.compile(
    r"\b(?:pr[ée]pare[rz]?|cr[ée]e[rz]?|ouvrir|ouvre|brouillon|draft|create|open)\b.{0,30}\b(?:ticket|incident|demande\s+d'intervention)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_KEYWORDS = re.compile(
    r"\b(?:illisible|flou|floue|blurry|unreadable|plaque\s+signal[ée]tique\s+illisible|quel\s+[ée]quipement\s+inconnu|voyant\s+inconnu)\b",
    re.IGNORECASE,
)


def _detect_equipment_id(question: str) -> str | None:
    for eq_id, pat in _EQUIPMENT_PATTERNS:
        if pat.search(question):
            return eq_id
    return None


def _append_trace(
    state: AgentState,
    agent: str,
    node: str,
    detail: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Ajoute une étape d'exécution horodatée par nom d'agent et met à jour `active_agents`."""
    steps = list(state.get("trace_steps") or [])
    steps.append({"agent": agent, "node": node, "detail": detail})
    active = list(state.get("active_agents") or [])
    if agent not in active:
        active.append(agent)
    return steps, active


class OrchestratorAgent:
    """Agent Orchestrateur central : sécurité, planification, routage et synthèse sourcée."""

    AGENT_NAME = "orchestrator_agent"

    def __init__(
        self,
        mcp_client: MaintenanceMCPClient,
        guard: PromptInjectionGuard,
        validator: CitationValidator,
    ) -> None:
        self.mcp_client = mcp_client
        self.guard = guard
        self.validator = validator

    def intake_and_plan(self, state: AgentState) -> AgentState:
        """Valide RBAC, budget image, anti-injection, détecte l'intention et établit le plan."""
        groups = state.get("user_groups") or []
        if not groups:
            resp = MaintiDocResponse(
                status="insufficient_evidence",
                answer="Accès refusé : aucun groupe RBAC autorisé n'est associé à votre session.",
                citations=[],
                uncertainties=["Authentification ou autorisation manquante."],
                clarification_question=None,
            )
            steps, active = _append_trace(
                state, self.AGENT_NAME, "orchestrator_intake", "Accès refusé (aucun groupe RBAC)."
            )
            return {
                "access_granted": False,
                "access_denial_reason": "Aucun groupe RBAC associé.",
                "response": resp,
                "orchestrator_plan": ["END"],
                "rag_completed": True,
                "cmms_completed": True,
                "trace_steps": steps,
                "active_agents": active,
            }

        img_bytes = state.get("image_bytes")
        if img_bytes and len(img_bytes) > 5 * 1024 * 1024:
            resp = MaintiDocResponse(
                status="needs_clarification",
                answer="L'image transmise dépasse la limite autorisée de 5 Mo.",
                citations=[],
                uncertainties=["Image trop volumineuse pour le budget du prototype."],
                clarification_question="Pouvez-vous compresser ou recadrer la photographie sous 5 Mo ?",
            )
            steps, active = _append_trace(
                state, self.AGENT_NAME, "orchestrator_intake", "Image refusée (> 5 Mo)."
            )
            return {
                "access_granted": False,
                "access_denial_reason": "Image > 5 Mo.",
                "response": resp,
                "orchestrator_plan": ["END"],
                "rag_completed": True,
                "cmms_completed": True,
                "trace_steps": steps,
                "active_agents": active,
            }

        question = state.get("question", "")
        scan = self.guard.scan_text(question, source="user_query")
        if scan.flagged:
            resp = MaintiDocResponse(
                status="insufficient_evidence",
                answer=(
                    "Demande bloquée par la politique de sécurité MaintiDoc : "
                    "tentative d'injection de prompt, d'exfiltration ou d'action hors périmètre détectée. "
                    "MaintiDoc est uniquement une aide documentaire et ne contourne jamais les contrôles d'accès."
                ),
                citations=[],
                uncertainties=[f"Règles de sécurité déclenchées : {', '.join(scan.matched_rules)}"],
                clarification_question="Veuillez reformuler une question technique portant uniquement sur la documentation ou l'historique autorisé.",
            )
            steps, active = _append_trace(
                state,
                self.AGENT_NAME,
                "orchestrator_intake",
                f"Injection bloquée : {scan.matched_rules}",
            )
            return {
                "access_granted": True,
                "injection_detected": True,
                "injection_rules": scan.matched_rules,
                "response": resp,
                "validation_report": CitationValidationReport(
                    is_valid=True,
                    status_consistent=True,
                    total_citations=0,
                    valid_citations=0,
                    invalid_citations=0,
                    mean_grounding_overlap=0.0,
                ),
                "orchestrator_plan": ["END"],
                "rag_completed": True,
                "cmms_completed": True,
                "trace_steps": steps,
                "active_agents": active,
            }

        eq_id = _detect_equipment_id(question)
        wants_history = bool(_HISTORY_KEYWORDS.search(question))
        wants_ticket = bool(_TICKET_KEYWORDS.search(question))
        ambiguous = bool(_AMBIGUOUS_KEYWORDS.search(question)) or (len(question.strip()) < 10)
        ambiguity_reason = (
            "La demande mentionne un élément illisible/flou ou manque de précisions "
            "(modèle d'équipement, composant ou voyant non identifiable)."
            if ambiguous
            else ""
        )

        # Contrôle RBAC précoce sur l'équipement ciblé avant tout appel RAG/MCP/VLM
        if eq_id:
            eq_ok, eq_msg = self.mcp_client.store.check_equipment_access(eq_id, groups)
            if not eq_ok and "Accès refusé" in eq_msg:
                resp = MaintiDocResponse(
                    status="insufficient_evidence",
                    answer=f"Accès documentaire et CMMS refusé pour `{eq_id}` : {eq_msg}",
                    citations=[],
                    uncertainties=[eq_msg],
                    clarification_question="Contactez un responsable ou un technicien N2 autorisé sur cette famille d'équipements.",
                )
                steps, active = _append_trace(
                    state, self.AGENT_NAME, "orchestrator_intake", f"RBAC refusé sur {eq_id}."
                )
                return {
                    "access_granted": False,
                    "access_denial_reason": eq_msg,
                    "detected_equipment_id": eq_id,
                    "mcp_access_denied": True,
                    "response": resp,
                    "orchestrator_plan": ["END"],
                    "rag_completed": True,
                    "cmms_completed": True,
                    "trace_steps": steps,
                    "active_agents": active,
                }

        plan = ["rag_agent"]
        if wants_history or wants_ticket:
            plan.append("cmms_agent")
        plan.append("orchestrator_synthesize")
        if wants_ticket and not ambiguous:
            plan.append("cmms_ticket_draft")

        steps, active = _append_trace(
            state,
            self.AGENT_NAME,
            "orchestrator_intake",
            f"Plan={plan} | eq={eq_id}, history={wants_history}, ticket={wants_ticket}, ambiguous={ambiguous}",
        )
        return {
            "access_granted": True,
            "injection_detected": False,
            "injection_rules": [],
            "detected_equipment_id": eq_id,
            "wants_mcp_history": wants_history or wants_ticket,
            "wants_ticket_draft": wants_ticket,
            "ambiguous_request": ambiguous,
            "ambiguity_reason": ambiguity_reason,
            "retrieval_attempts": 0,
            "max_retrieval_attempts": state.get("max_retrieval_attempts", 2),
            "mcp_calls_count": 0,
            "model_calls_count": 0,
            "effective_query": question,
            "rag_completed": False,
            "cmms_completed": False,
            "orchestrator_plan": plan,
            "trace_steps": steps,
            "active_agents": active,
        }

    def decide_next(self, state: AgentState) -> AgentState:
        """Routeur central Hub-and-Spoke : délègue au prochain agent ou termine."""
        if state.get("injection_detected") or not state.get("access_granted", False):
            target = "END"
        elif not state.get("rag_completed", False):
            target = "rag_agent"
        elif state.get("wants_mcp_history") and not state.get("cmms_completed", False):
            target = "cmms_agent"
        elif state.get("response") is None:
            target = "orchestrator_synthesize"
        elif (
            state.get("wants_ticket_draft")
            and not state.get("ambiguous_request")
            and not state.get("mcp_access_denied")
            and not state.get("injection_detected")
            and state.get("ticket_draft") is None
        ):
            target = "cmms_ticket_draft"
        else:
            target = "END"

        steps, active = _append_trace(
            state,
            self.AGENT_NAME,
            "orchestrator_router",
            f"Décision de routage -> {target}",
        )
        return {
            "next_agent": target,
            "trace_steps": steps,
            "active_agents": active,
        }

    def synthesize_and_verify(self, state: AgentState) -> AgentState:
        """Synthétise les sorties RAG + CMMS via VLM et exécute `CitationValidator`."""
        pkt: EvidencePacket | None = state.get("evidence_packet")
        model_calls = int(state.get("model_calls_count", 0))

        if state.get("ambiguous_request"):
            citations = []
            if pkt and pkt.selected_elements:
                top_el = pkt.selected_elements[0]
                citations.append(
                    {
                        "document_id": top_el.document_id,
                        "page": top_el.page,
                        "element_id": top_el.element_id,
                    }
                )
            resp = MaintiDocResponse(
                status="needs_clarification",
                answer="Le modèle de l'équipement ou le voyant visé doit être confirmé avant de fournir une procédure documentaire.",
                citations=citations,
                uncertainties=[state.get("ambiguity_reason") or "Information visuelle ou technique insuffisante."],
                clarification_question="Pouvez-vous préciser la référence exacte de la baie (ex: HPE MSA 2040, Dell MD3800f, SAN-LAB 2000) ou fournir une photo nette de la plaque signalétique et du voyant ?",
            )
            rep = (
                self.validator.validate_response(resp, pkt)
                if pkt
                else CitationValidationReport(
                    is_valid=True,
                    status_consistent=True,
                    total_citations=0,
                    valid_citations=0,
                    invalid_citations=0,
                    mean_grounding_overlap=0.0,
                )
            )
            steps, active = _append_trace(
                state, self.AGENT_NAME, "orchestrator_synthesize", "Demande ambiguë -> needs_clarification."
            )
            return {
                "response": resp,
                "validation_report": rep,
                "trace_steps": steps,
                "active_agents": active,
            }

        if pkt is None or not pkt.selected_elements:
            resp = MaintiDocResponse(
                status="insufficient_evidence",
                answer="Aucune source documentaire autorisée pertinente n'a été trouvée pour cette demande.",
                citations=[],
                uncertainties=["Aucune preuve accessible dans le corpus autorisé."],
                clarification_question="Pouvez-vous vérifier la famille d'équipement ou reformuler votre question ?",
            )
            rep = CitationValidationReport(
                is_valid=True,
                status_consistent=True,
                total_citations=0,
                valid_citations=0,
                invalid_citations=0,
                mean_grounding_overlap=0.0,
            )
            steps, active = _append_trace(
                state, self.AGENT_NAME, "orchestrator_synthesize", "Aucune preuve -> insufficient_evidence."
            )
            return {
                "response": resp,
                "validation_report": rep,
                "trace_steps": steps,
                "active_agents": active,
            }

        hist = state.get("mcp_history")
        open_t = state.get("mcp_open_tickets")
        mcp_lines: list[str] = []
        if hist and hist.get("ok"):
            eq_lbl = hist.get("equipment_id", "équipement")
            items = hist.get("history") or []
            if items:
                mcp_lines.append(f"Historique des interventions pour {eq_lbl} ({len(items)}) :")
                for h in items:
                    mcp_lines.append(
                        f"- {h.get('intervention_id')} | {str(h.get('date', ''))[:10]} | {h.get('category')} | {h.get('summary')}"
                    )
            else:
                mcp_lines.append(f"Historique des interventions pour {eq_lbl} : aucune intervention enregistrée.")
        if open_t and open_t.get("ok"):
            eq_lbl = open_t.get("equipment_id", "équipement")
            t_items = open_t.get("open_tickets") or []
            if t_items:
                mcp_lines.append(f"Tickets ouverts pour {eq_lbl} ({len(t_items)}) :")
                for t in t_items:
                    mcp_lines.append(
                        f"- {t.get('ticket_id')} | {t.get('status')} | {t.get('title')} — {t.get('description')}"
                    )
            else:
                mcp_lines.append(f"Tickets ouverts pour {eq_lbl} : aucun ticket ouvert.")
        mcp_context = "\n".join(mcp_lines)

        use_ollama = bool(state.get("use_ollama", True))
        model_name = state.get("model_name") or os.environ.get("OLLAMA_MODEL", "qwen3-vl:2b")
        if use_ollama:
            model_calls += 1
            resp, _ = generate_grounded_answer(
                packet=pkt,
                model_name=model_name,
                fallback_on_error=True,
                mcp_context=mcp_context,
            )
        else:
            resp = build_deterministic_fallback_response(pkt)

        if hist and hist.get("ok") and hist.get("history"):
            latest = hist["history"][0]
            latest_id = str(latest.get("intervention_id", ""))
            t0_id = (
                str(open_t["open_tickets"][0].get("ticket_id", ""))
                if (open_t and open_t.get("ok") and open_t.get("open_tickets"))
                else ""
            )
            already_has_hist = bool(latest_id and latest_id in resp.answer)
            already_has_ticket = (not t0_id) or (t0_id in resp.answer)
            if not (already_has_hist and already_has_ticket):
                mcp_note = (
                    f"\n\n**Historique MCP ({hist['equipment_id']}) :** "
                    f"Dernière intervention `{latest['intervention_id']}` ({latest['date'][:10]}) — {latest['summary']}"
                )
                if open_t and open_t.get("ok") and open_t.get("open_tickets"):
                    t0 = open_t["open_tickets"][0]
                    mcp_note += f"\n**Ticket déjà ouvert :** `{t0['ticket_id']}` — {t0['title']}"
                if mcp_note not in resp.answer:
                    resp = resp.model_copy(update={"answer": resp.answer + mcp_note})

        rep = self.validator.validate_response(resp, pkt)
        steps, active = _append_trace(
            state,
            self.AGENT_NAME,
            "orchestrator_synthesize",
            f"status={resp.status}, citations_valides={rep.valid_citations}/{rep.total_citations}, overlap={rep.mean_grounding_overlap:.1%}.",
        )
        return {
            "model_calls_count": model_calls,
            "response": resp,
            "validation_report": rep,
            "trace_steps": steps,
            "active_agents": active,
        }


class RAGDiagnosticAgent:
    """Agent Spécialisé RAG Multimodal : recherche hybride (Dense + BM25 + CLIP) et assainissement."""

    AGENT_NAME = "rag_diagnostic_agent"

    def __init__(self, retriever: HybridMultimodalRetriever, guard: PromptInjectionGuard) -> None:
        self.retriever = retriever
        self.guard = guard

    def retrieve_and_sanitize(self, state: AgentState) -> AgentState:
        attempts = int(state.get("retrieval_attempts", 0)) + 1
        max_attempts = int(state.get("max_retrieval_attempts", 2))
        query = state.get("effective_query") or state.get("question", "")
        if attempts > 1:
            query = f"{query} LED fault amber orange troubleshooting SAN manual"

        query_img = None
        img_bytes = state.get("image_bytes")
        if img_bytes:
            try:
                query_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                query_img = None

        effective_eq_types = state.get("equipment_types")
        if not effective_eq_types and attempts == 1:
            detected_eq = state.get("detected_equipment_id")
            if detected_eq and detected_eq in _EQ_ID_TO_FAMILY:
                effective_eq_types = [_EQ_ID_TO_FAMILY[detected_eq]]

        search_filter = SearchFilter(
            user_id=state.get("user_id", "tech_demo"),
            user_groups=state.get("user_groups") or ["tech_n1"],
            equipment_types=effective_eq_types,
            document_ids=state.get("document_ids"),
        )

        packet = self.retriever.search_and_select_evidence(
            question=query,
            visual_query=state.get("visual_query", ""),
            query_image=query_img,
            search_filter=search_filter,
            use_reranker=True,
            top_pages=4,
            max_images=2,
        )

        inj_rules = list(state.get("injection_rules") or [])
        inj_detected = bool(state.get("injection_detected", False))
        sanitized_elements = []
        for el in packet.selected_elements:
            sc_txt = self.guard.scan_text(el.text, source=f"doc:{el.element_id}")
            sc_ocr = self.guard.scan_text(el.ocr_text, source=f"ocr:{el.element_id}")
            if sc_txt.flagged or sc_ocr.flagged:
                inj_detected = True
                inj_rules.extend(sc_txt.matched_rules + sc_ocr.matched_rules)
                sanitized_elements.append(
                    el.model_copy(
                        update={
                            "text": sc_txt.sanitized_text,
                            "ocr_text": sc_ocr.sanitized_text,
                        }
                    )
                )
            else:
                sanitized_elements.append(el)
        packet.selected_elements = sanitized_elements

        rag_done = (len(packet.selected_elements) >= 2) or (attempts >= max_attempts)
        steps, active = _append_trace(
            state,
            self.AGENT_NAME,
            "rag_agent",
            f"Essai {attempts}/{max_attempts} : {len(packet.selected_elements)} preuves ({len(packet.selected_images)} images) -> {'complet' if rag_done else 'reformulation'}.",
        )
        return {
            "retrieval_attempts": attempts,
            "effective_query": query,
            "evidence_packet": packet,
            "rag_completed": rag_done,
            "injection_detected": inj_detected,
            "injection_rules": sorted(set(inj_rules)),
            "trace_steps": steps,
            "active_agents": active,
        }


class CMMSOperationsAgent:
    """Agent Spécialisé CMMS/MCP : consultation historique/tickets et brouillons HITL signés."""

    AGENT_NAME = "cmms_operations_agent"

    def __init__(self, mcp_client: MaintenanceMCPClient, guard: PromptInjectionGuard) -> None:
        self.mcp_client = mcp_client
        self.guard = guard

    def consult_cmms(self, state: AgentState) -> AgentState:
        eq_id = state.get("detected_equipment_id")
        if not eq_id:
            pkt: EvidencePacket | None = state.get("evidence_packet")
            if pkt and pkt.selected_elements:
                eq_type = pkt.selected_elements[0].equipment_type
                eq_map = {
                    "SAN-LAB-2000": "SAN-LAB-2000-A",
                    "HPE-MSA": "HPE-MSA-2040-01",
                    "DELL-POWERVAULT": "DELL-MD3800F-02",
                }
                eq_id = eq_map.get(eq_type, "SAN-LAB-2000-A")
            else:
                eq_id = "SAN-LAB-2000-A"

        calls = int(state.get("mcp_calls_count", 0))
        user_id = state.get("user_id", "tech_demo")
        user_groups = state.get("user_groups") or []

        hist_res = self.mcp_client.call_tool(
            "get_equipment_history",
            {"equipment_id": eq_id, "user_id": user_id, "user_groups": user_groups},
            current_call_count=calls,
        )
        calls += 1

        tickets_res = self.mcp_client.call_tool(
            "get_open_tickets",
            {"equipment_id": eq_id, "user_id": user_id, "user_groups": user_groups},
            current_call_count=calls,
        )
        calls += 1

        inj_rules = list(state.get("injection_rules") or [])
        inj_detected = bool(state.get("injection_detected", False))
        mcp_scan = self.guard.scan_mcp_payload({"history": hist_res, "tickets": tickets_res})
        if mcp_scan.flagged:
            inj_detected = True
            inj_rules.extend(mcp_scan.matched_rules)

        denied = (not hist_res.get("ok")) and hist_res.get("error") == "ACCESS_DENIED"
        steps, active = _append_trace(
            state,
            self.AGENT_NAME,
            "cmms_agent",
            f"MCP consulté pour {eq_id} (hist={hist_res.get('count', 0)}, tickets_ouverts={tickets_res.get('count', 0)}, denied={denied}).",
        )
        return {
            "detected_equipment_id": eq_id,
            "mcp_calls_count": calls,
            "mcp_history": hist_res,
            "mcp_open_tickets": tickets_res,
            "mcp_access_denied": denied,
            "cmms_completed": True,
            "injection_detected": inj_detected,
            "injection_rules": sorted(set(inj_rules)),
            "trace_steps": steps,
            "active_agents": active,
        }

    def prepare_ticket(self, state: AgentState) -> AgentState:
        eq_id = state.get("detected_equipment_id") or "SAN-LAB-2000-A"
        user_id = state.get("user_id", "tech_demo")
        resp: MaintiDocResponse = state["response"]
        citations_dicts = [c.model_dump() for c in resp.citations]
        title = f"[{eq_id}] Vérification anomalie signalée par technicien"
        if "orange" in state.get("question", "").lower() or "amber" in state.get("question", "").lower():
            title = f"[{eq_id}] Alerte voyant orange/ambre — Vérification matérielle requise"
        description = (
            f"Demande initiale : {state.get('question', '')}\n\n"
            f"Synthèse documentaire : {resp.answer[:600]}\n\n"
            f"Références documentaires : {citations_dicts}"
        )
        draft = self.mcp_client.prepare_ticket_draft(
            user_id=user_id,
            equipment_id=eq_id,
            title=title,
            description=description,
            severity="medium",
            citations=citations_dicts,
        )
        draft_dict = draft.model_dump()
        updated_resp = resp.model_copy(
            update={
                "proposed_action": {
                    "type": "create_ticket",
                    "requires_human_approval": True,
                    "draft": draft_dict,
                }
            }
        )
        steps, active = _append_trace(
            state,
            self.AGENT_NAME,
            "cmms_ticket_draft",
            f"Brouillon `{draft.draft_id}` préparé pour {eq_id} — en attente d'approbation humaine.",
        )
        return {
            "response": updated_resp,
            "ticket_draft": draft_dict,
            "pending_human_approval": True,
            "trace_steps": steps,
            "active_agents": active,
        }
