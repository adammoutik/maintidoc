"""Workflow multi-agents LangGraph MaintiDoc (1 Orchestrateur + 2 Agents spécialisés).

Architecture Hub-and-Spoke :
  orchestrator_intake (OrchestratorAgent)
    -> orchestrator_router (OrchestratorAgent.decide_next)
       ├── rag_agent (RAGDiagnosticAgent) ─────────────────────────┐
       ├── cmms_agent (CMMSOperationsAgent) ───────────────────────┤ (retour au routeur)
       ├── orchestrator_synthesize (OrchestratorAgent) ────────────┘
       ├── cmms_ticket_draft (CMMSOperationsAgent) -> END
       └── END
"""
from __future__ import annotations

import os
import time
import uuid
from typing import Any

from langgraph.graph import END, StateGraph

from maintidoc.agent.agents import (
    CMMSOperationsAgent,
    OrchestratorAgent,
    RAGDiagnosticAgent,
)
from maintidoc.agent.state import AgentState
from maintidoc.mcp.client import MaintenanceMCPClient
from maintidoc.models import EvidencePacket, MaintiDocResponse
from maintidoc.retrieval.hybrid_search import HybridMultimodalRetriever
from maintidoc.security.audit import AuditEvent, MinimalAuditLogger
from maintidoc.security.guardrails import PromptInjectionGuard, RequestBudgetTracker
from maintidoc.validation.citations import CitationValidator


def build_maintidoc_graph(
    retriever: HybridMultimodalRetriever,
    mcp_client: MaintenanceMCPClient,
    guard: PromptInjectionGuard | None = None,
    validator: CitationValidator | None = None,
    audit_logger: MinimalAuditLogger | None = None,
):
    """Construit et compile le graphe multi-agents LangGraph MaintiDoc (3 agents)."""
    active_guard = guard or PromptInjectionGuard()
    active_validator = validator or CitationValidator()
    active_audit = audit_logger or MinimalAuditLogger()

    orchestrator = OrchestratorAgent(
        mcp_client=mcp_client,
        guard=active_guard,
        validator=active_validator,
    )
    rag_agent = RAGDiagnosticAgent(
        retriever=retriever,
        guard=active_guard,
    )
    cmms_agent = CMMSOperationsAgent(
        mcp_client=mcp_client,
        guard=active_guard,
    )

    def _route_from_orchestrator(state: AgentState) -> str:
        target = state.get("next_agent", "END")
        if target in ("rag_agent", "cmms_agent", "orchestrator_synthesize", "cmms_ticket_draft"):
            return target
        return END

    graph = StateGraph(AgentState)
    graph.add_node("orchestrator_intake", orchestrator.intake_and_plan)
    graph.add_node("orchestrator_router", orchestrator.decide_next)
    graph.add_node("rag_agent", rag_agent.retrieve_and_sanitize)
    graph.add_node("cmms_agent", cmms_agent.consult_cmms)
    graph.add_node("orchestrator_synthesize", orchestrator.synthesize_and_verify)
    graph.add_node("cmms_ticket_draft", cmms_agent.prepare_ticket)

    graph.set_entry_point("orchestrator_intake")
    graph.add_edge("orchestrator_intake", "orchestrator_router")
    graph.add_conditional_edges(
        "orchestrator_router",
        _route_from_orchestrator,
        {
            "rag_agent": "rag_agent",
            "cmms_agent": "cmms_agent",
            "orchestrator_synthesize": "orchestrator_synthesize",
            "cmms_ticket_draft": "cmms_ticket_draft",
            END: END,
        },
    )
    graph.add_edge("rag_agent", "orchestrator_router")
    graph.add_edge("cmms_agent", "orchestrator_router")
    graph.add_edge("orchestrator_synthesize", "orchestrator_router")
    graph.add_edge("cmms_ticket_draft", END)

    return graph.compile(), active_audit


class MaintiDocAgent:
    """Façade haut niveau exécutant le workflow multi-agents LangGraph + journalisation minimale d'audit."""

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
            "retrieval_attempts": 0,
            "mcp_calls_count": 0,
            "model_calls_count": 0,
            "trace_steps": [],
            "active_agents": [],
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
                    "architecture": "3-agent-supervisor",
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
