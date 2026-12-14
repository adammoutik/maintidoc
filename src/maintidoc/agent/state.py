"""Définition de l'état LangGraph pour le workflow agentique MaintiDoc (Étape 3)."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """État typé partagé entre les nœuds du graphe LangGraph MaintiDoc."""

    # Entrée utilisateur & contexte RBAC
    request_id: str
    question: str
    visual_query: str
    image_bytes: bytes | None
    user_id: str
    user_groups: list[str]
    equipment_types: list[str] | None
    document_ids: list[str] | None

    # Analyse d'intention & sécurité
    access_granted: bool
    access_denial_reason: str
    injection_detected: bool
    injection_rules: list[str]
    detected_equipment_id: str | None
    wants_mcp_history: bool
    wants_ticket_draft: bool
    ambiguous_request: bool
    ambiguity_reason: str

    # Boucle de recherche RAG bornée
    retrieval_attempts: int
    max_retrieval_attempts: int
    effective_query: str
    evidence_packet: Any  # EvidencePacket

    # Résultats MCP
    mcp_calls_count: int
    mcp_history: dict[str, Any] | None
    mcp_open_tickets: dict[str, Any] | None
    mcp_access_denied: bool

    # Génération & validation
    model_calls_count: int
    model_name: str
    use_ollama: bool
    response: Any  # MaintiDocResponse
    validation_report: Any  # CitationValidationReport

    # Validation humaine (HITL) pour ticket
    ticket_draft: dict[str, Any] | None
    pending_human_approval: bool

    # Orchestration multi-agents (1 Orchestrator + 2 Agents spécialisés)
    orchestrator_plan: list[str]
    next_agent: str
    rag_completed: bool
    cmms_completed: bool
    active_agents: list[str]

    # Trace d'exécution agentique
    trace_steps: list[dict[str, Any]]
    latency_ms: float
