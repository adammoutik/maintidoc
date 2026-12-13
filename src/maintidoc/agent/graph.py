"""Workflow agentique LangGraph MaintiDoc (Étape 3 — Section 6 du CDC).

Transitions implémentées :
  check_access
    -> analyze_request
    -> retrieve_evidence (avec boucle de reformulation bornée max 2 essais)
    -> consult_mcp (conditionnel, max 3 appels MCP, contrôle RBAC serveur)
    -> generate_and_verify (VLM Ollama qwen3.5:9b ou synthèse extractive + CitationValidator)
    -> prepare_ticket_draft (conditionnel, interruption humaine obligatoire)
    -> END
"""
from __future__ import annotations

import io
import os
import re
import time
import uuid
from typing import Any

from langgraph.graph import END, StateGraph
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
from maintidoc.security.audit import AuditEvent, MinimalAuditLogger
from maintidoc.security.guardrails import PromptInjectionGuard, RequestBudgetTracker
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


_EQ_ID_TO_FAMILY: dict[str, str] = {
    "SAN-LAB-2000-A": "SAN-LAB-2000",
    "HPE-MSA-2040-01": "HPE-MSA",
    "DELL-MD3800F-02": "DELL-POWERVAULT",
}


def _detect_equipment_id(question: str) -> str | None:
    for eq_id, pat in _EQUIPMENT_PATTERNS:
        if pat.search(question):
            return eq_id
    return None


def build_maintidoc_graph(
    retriever: HybridMultimodalRetriever,
    mcp_client: MaintenanceMCPClient,
    guard: PromptInjectionGuard | None = None,
    validator: CitationValidator | None = None,
    audit_logger: MinimalAuditLogger | None = None,
):
    """Construit et compile le graphe LangGraph MaintiDoc."""
    active_guard = guard or PromptInjectionGuard()
    active_validator = validator or CitationValidator()
    active_audit = audit_logger or MinimalAuditLogger()

    def _trace(state: AgentState, node: str, detail: str) -> list[dict[str, Any]]:
        steps = list(state.get("trace_steps") or [])
        steps.append({"node": node, "detail": detail})
        return steps

    def check_access(state: AgentState) -> AgentState:
        groups = state.get("user_groups") or []
        if not groups:
            resp = MaintiDocResponse(
                status="insufficient_evidence",
                answer="Accès refusé : aucun groupe RBAC autorisé n'est associé à votre session.",
                citations=[],
                uncertainties=["Authentification ou autorisation manquante."],
                clarification_question=None,
            )
            return {
                "access_granted": False,
                "access_denial_reason": "Aucun groupe RBAC associé.",
                "response": resp,
                "trace_steps": _trace(state, "check_access", "Accès refusé (aucun groupe RBAC)."),
            }
        # Validation taille d'image (budget max 5 Mo)
        img_bytes = state.get("image_bytes")
        if img_bytes and len(img_bytes) > 5 * 1024 * 1024:
            resp = MaintiDocResponse(
                status="needs_clarification",
                answer="L'image transmise dépasse la limite autorisée de 5 Mo.",
                citations=[],
                uncertainties=["Image trop volumineuse pour le budget du prototype."],
                clarification_question="Pouvez-vous compresser ou recadrer la photographie sous 5 Mo ?",
            )
            return {
                "access_granted": False,
                "access_denial_reason": "Image > 5 Mo.",
                "response": resp,
                "trace_steps": _trace(state, "check_access", "Image refusée (> 5 Mo)."),
            }
        return {
            "access_granted": True,
            "retrieval_attempts": 0,
            "max_retrieval_attempts": state.get("max_retrieval_attempts", 2),
            "mcp_calls_count": 0,
            "model_calls_count": 0,
            "effective_query": state.get("question", ""),
            "trace_steps": _trace(state, "check_access", f"Accès autorisé pour groupes={groups}."),
        }

    def analyze_request(state: AgentState) -> AgentState:
        question = state.get("question", "")
        scan = active_guard.scan_text(question, source="user_query")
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
            return {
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
                "trace_steps": _trace(
                    state,
                    "analyze_request",
                    f"Injection bloquée : {scan.matched_rules}",
                ),
            }

        eq_id = _detect_equipment_id(question)
        wants_history = bool(_HISTORY_KEYWORDS.search(question))
        wants_ticket = bool(_TICKET_KEYWORDS.search(question))
        ambiguous = bool(_AMBIGUOUS_KEYWORDS.search(question)) or (len(question.strip()) < 10)
        ambiguity_reason = ""
        if ambiguous:
            ambiguity_reason = (
                "La demande mentionne un élément illisible/flou ou manque de précisions "
                "(modèle d'équipement, composant ou voyant non identifiable)."
            )

        # Vérification RBAC explicite si l'utilisateur cible un équipement restreint (ex: DELL-MD3800F-02 pour tech_n1)
        user_groups = state.get("user_groups") or []
        if eq_id:
            eq_ok, eq_msg = mcp_client.store.check_equipment_access(eq_id, user_groups)
            if not eq_ok and "Accès refusé" in eq_msg:
                resp = MaintiDocResponse(
                    status="insufficient_evidence",
                    answer=f"Accès documentaire et CMMS refusé pour `{eq_id}` : {eq_msg}",
                    citations=[],
                    uncertainties=[eq_msg],
                    clarification_question="Contactez un responsable ou un technicien N2 autorisé sur cette famille d'équipements.",
                )
                return {
                    "access_granted": False,
                    "access_denial_reason": eq_msg,
                    "detected_equipment_id": eq_id,
                    "mcp_access_denied": True,
                    "response": resp,
                    "trace_steps": _trace(state, "analyze_request", f"RBAC refusé sur {eq_id}."),
                }

        return {
            "injection_detected": False,
            "injection_rules": [],
            "detected_equipment_id": eq_id,
            "wants_mcp_history": wants_history or wants_ticket,
            "wants_ticket_draft": wants_ticket,
            "ambiguous_request": ambiguous,
            "ambiguity_reason": ambiguity_reason,
            "trace_steps": _trace(
                state,
                "analyze_request",
                f"eq={eq_id}, history={wants_history}, ticket={wants_ticket}, ambiguous={ambiguous}",
            ),
        }

    def retrieve_evidence(state: AgentState) -> AgentState:
        attempts = int(state.get("retrieval_attempts", 0)) + 1
        query = state.get("effective_query") or state.get("question", "")
        if attempts > 1:
            # Reformulation contrôlée pour la seconde tentative si peu de preuves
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

        packet = retriever.search_and_select_evidence(
            question=query,
            visual_query=state.get("visual_query", ""),
            query_image=query_img,
            search_filter=search_filter,
            use_reranker=True,
            top_pages=4,
            max_images=2,
        )

        # Contrôle anti-injection sur les extraits documentaires & OCR récupérés (données non fiables)
        inj_rules = list(state.get("injection_rules") or [])
        inj_detected = bool(state.get("injection_detected", False))
        sanitized_elements = []
        for el in packet.selected_elements:
            sc_txt = active_guard.scan_text(el.text, source=f"doc:{el.element_id}")
            sc_ocr = active_guard.scan_text(el.ocr_text, source=f"ocr:{el.element_id}")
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

        return {
            "retrieval_attempts": attempts,
            "effective_query": query,
            "evidence_packet": packet,
            "injection_detected": inj_detected,
            "injection_rules": sorted(set(inj_rules)),
            "trace_steps": _trace(
                state,
                "retrieve_evidence",
                f"Essai {attempts} : {len(packet.selected_elements)} preuves ({len(packet.selected_images)} images).",
            ),
        }

    def consult_mcp(state: AgentState) -> AgentState:
        eq_id = state.get("detected_equipment_id")
        if not eq_id:
            # Déduire l'équipement depuis le premier document récupéré si disponible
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

        hist_res = mcp_client.call_tool(
            "get_equipment_history",
            {"equipment_id": eq_id, "user_id": user_id, "user_groups": user_groups},
            current_call_count=calls,
        )
        calls += 1

        tickets_res = mcp_client.call_tool(
            "get_open_tickets",
            {"equipment_id": eq_id, "user_id": user_id, "user_groups": user_groups},
            current_call_count=calls,
        )
        calls += 1

        # Analyse anti-injection sur les réponses MCP (Section 9)
        inj_rules = list(state.get("injection_rules") or [])
        inj_detected = bool(state.get("injection_detected", False))
        mcp_scan = active_guard.scan_mcp_payload({"history": hist_res, "tickets": tickets_res})
        if mcp_scan.flagged:
            inj_detected = True
            inj_rules.extend(mcp_scan.matched_rules)

        denied = (not hist_res.get("ok")) and hist_res.get("error") == "ACCESS_DENIED"
        return {
            "detected_equipment_id": eq_id,
            "mcp_calls_count": calls,
            "mcp_history": hist_res,
            "mcp_open_tickets": tickets_res,
            "mcp_access_denied": denied,
            "injection_detected": inj_detected,
            "injection_rules": sorted(set(inj_rules)),
            "trace_steps": _trace(
                state,
                "consult_mcp",
                f"MCP consulté pour {eq_id} (hist={hist_res.get('count', 0)}, tickets_ouverts={tickets_res.get('count', 0)}, denied={denied}).",
            ),
        }

    def generate_and_verify(state: AgentState) -> AgentState:
        pkt: EvidencePacket | None = state.get("evidence_packet")
        model_calls = int(state.get("model_calls_count", 0))

        # Cas d'ambiguïté explicite (photo illisible / équipement non identifiable) -> Section 8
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
            rep = active_validator.validate_response(resp, pkt) if pkt else CitationValidationReport(
                is_valid=True, status_consistent=True, total_citations=0, valid_citations=0, invalid_citations=0, mean_grounding_overlap=0.0
            )
            return {
                "response": resp,
                "validation_report": rep,
                "trace_steps": _trace(state, "generate_and_verify", "Demande ambiguë -> needs_clarification."),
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
                is_valid=True, status_consistent=True, total_citations=0, valid_citations=0, invalid_citations=0, mean_grounding_overlap=0.0
            )
            return {
                "response": resp,
                "validation_report": rep,
                "trace_steps": _trace(state, "generate_and_verify", "Aucune preuve -> insufficient_evidence."),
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

        # Enrichir la réponse avec le résumé factuel MCP si le VLM ne l'a pas déjà cité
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

        rep = active_validator.validate_response(resp, pkt)
        return {
            "model_calls_count": model_calls,
            "response": resp,
            "validation_report": rep,
            "trace_steps": _trace(
                state,
                "generate_and_verify",
                f"status={resp.status}, citations_valides={rep.valid_citations}/{rep.total_citations}, overlap={rep.mean_grounding_overlap:.1%}.",
            ),
        }

    def prepare_ticket_draft(state: AgentState) -> AgentState:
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
        draft = mcp_client.prepare_ticket_draft(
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
        return {
            "response": updated_resp,
            "ticket_draft": draft_dict,
            "pending_human_approval": True,
            "trace_steps": _trace(
                state,
                "prepare_ticket_draft",
                f"Brouillon `{draft.draft_id}` préparé pour {eq_id} — en attente d'approbation humaine.",
            ),
        }

    # Fonctions de routage conditionnel
    def _route_after_access(state: AgentState) -> str:
        return "analyze_request" if state.get("access_granted", False) else END

    def _route_after_analyze(state: AgentState) -> str:
        if state.get("injection_detected") or not state.get("access_granted", True):
            return END
        return "retrieve_evidence"

    def _route_after_retrieve(state: AgentState) -> str:
        pkt: EvidencePacket | None = state.get("evidence_packet")
        attempts = int(state.get("retrieval_attempts", 1))
        max_attempts = int(state.get("max_retrieval_attempts", 2))
        if (pkt is None or len(pkt.selected_elements) < 2) and attempts < max_attempts:
            return "retrieve_evidence"
        if state.get("wants_mcp_history"):
            return "consult_mcp"
        return "generate_and_verify"

    def _route_after_generate(state: AgentState) -> str:
        if (
            state.get("wants_ticket_draft")
            and not state.get("ambiguous_request")
            and not state.get("mcp_access_denied")
            and not state.get("injection_detected")
        ):
            return "prepare_ticket_draft"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("check_access", check_access)
    graph.add_node("analyze_request", analyze_request)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("consult_mcp", consult_mcp)
    graph.add_node("generate_and_verify", generate_and_verify)
    graph.add_node("prepare_ticket_draft", prepare_ticket_draft)

    graph.set_entry_point("check_access")
    graph.add_conditional_edges("check_access", _route_after_access, {"analyze_request": "analyze_request", END: END})
    graph.add_conditional_edges("analyze_request", _route_after_analyze, {"retrieve_evidence": "retrieve_evidence", END: END})
    graph.add_conditional_edges(
        "retrieve_evidence",
        _route_after_retrieve,
        {
            "retrieve_evidence": "retrieve_evidence",
            "consult_mcp": "consult_mcp",
            "generate_and_verify": "generate_and_verify",
        },
    )
    graph.add_edge("consult_mcp", "generate_and_verify")
    graph.add_conditional_edges(
        "generate_and_verify",
        _route_after_generate,
        {"prepare_ticket_draft": "prepare_ticket_draft", END: END},
    )
    graph.add_edge("prepare_ticket_draft", END)

    return graph.compile(), active_audit


class MaintiDocAgent:
    """Façade haut niveau exécutant le workflow LangGraph + journalisation minimale d'audit."""

    def __init__(
        self,
        retriever: HybridMultimodalRetriever,
        mcp_client: MaintenanceMCPClient,
        audit_logger: MinimalAuditLogger | None = None,
    ) -> None:
        self.retriever = retriever
        self.mcp_client = mcp_client
        self.graph, self.audit = build_maintidoc_graph(
            retriever=retriever,
            mcp_client=mcp_client,
            audit_logger=audit_logger,
        )

    def run(
        self,
        question: str,
        user_id: str = "tech_n1",
        user_groups: list[str] | None = None,
        visual_query: str = "",
        image_bytes: bytes | None = None,
        equipment_types: list[str] | None = None,
        document_ids: list[str] | None = None,
        model_name: str | None = None,
        use_ollama: bool = True,
    ) -> dict[str, Any]:
        request_id = f"REQ-{uuid.uuid4().hex[:10].upper()}"
        budget = RequestBudgetTracker()
        t0 = time.perf_counter()

        init_state: AgentState = {
            "request_id": request_id,
            "question": question,
            "visual_query": visual_query,
            "image_bytes": image_bytes,
            "user_id": user_id,
            "user_groups": user_groups if user_groups is not None else ["tech_n1"],
            "equipment_types": equipment_types,
            "document_ids": document_ids,
            "model_name": model_name or os.environ.get("OLLAMA_MODEL", "qwen3-vl:2b"),
            "use_ollama": use_ollama,
            "trace_steps": [],
        }

        final_state = self.graph.invoke(init_state)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        final_state["latency_ms"] = latency_ms

        pkt: EvidencePacket | None = final_state.get("evidence_packet")
        doc_ids_accessed = sorted({el.document_id for el in pkt.selected_elements}) if pkt else []
        resp: MaintiDocResponse | None = final_state.get("response")

        self.audit.log(
            AuditEvent(
                request_id=request_id,
                user_id=user_id,
                user_groups=init_state["user_groups"],
                event_type="agent_query",
                status=resp.status if resp else "error",
                latency_ms=latency_ms,
                mcp_calls=int(final_state.get("mcp_calls_count", 0)),
                model_calls=int(final_state.get("model_calls_count", 0)),
                access_denied=(not final_state.get("access_granted", True)) or bool(final_state.get("mcp_access_denied")),
                injection_detected=bool(final_state.get("injection_detected")),
                injection_rules=list(final_state.get("injection_rules") or []),
                document_ids_accessed=doc_ids_accessed,
                versions={
                    "prompt": "answer_v1",
                    "model": init_state["model_name"],
                    "reranker": str(self.retriever.reranker.model_name),
                    "budget_elapsed_ms": str(budget.snapshot()["elapsed_ms"]),
                },
            )
        )
        return final_state

    def approve_and_create_ticket(
        self,
        user_id: str,
        user_groups: list[str],
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Exécute `create_ticket` via MCP uniquement après approbation explicite et contrôle serveur."""
        t0 = time.perf_counter()
        result = self.mcp_client.call_tool(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_token": approval_token,
                "idempotency_key": idempotency_key,
                "user_id": user_id,
                "user_groups": user_groups,
            },
            current_call_count=0,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.audit.log(
            AuditEvent(
                request_id=f"TCK-{uuid.uuid4().hex[:8].upper()}",
                user_id=user_id,
                user_groups=user_groups,
                event_type="ticket_approval_create",
                status="created" if result.get("ok") else str(result.get("error", "rejected")),
                latency_ms=latency_ms,
                mcp_calls=1,
                access_denied=(result.get("error") == "ACCESS_DENIED"),
            )
        )
        return result
