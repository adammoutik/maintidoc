"""Client MCP de maintenance avec application stricte du budget d'appels (max 3 appels/requête)."""
from __future__ import annotations

from typing import Any

from maintidoc.mcp.approval import ApprovalTokenManager, TicketDraft
from maintidoc.mcp.cmms_store import CMMSStore
from maintidoc.mcp.server import MaintenanceMCPService


class MCPBudgetExceededError(RuntimeError):
    """Levée lorsque le nombre maximal d'appels MCP par demande est dépassé (Section 9)."""


class MaintenanceMCPClient:
    """Client MCP connecté au service de maintenance avec traçabilité et garde-fou de budget."""

    def __init__(
        self,
        service: MaintenanceMCPService | None = None,
        max_calls_per_request: int = 3,
    ) -> None:
        self.service = service or MaintenanceMCPService()
        self.max_calls_per_request = max_calls_per_request

    @property
    def store(self) -> CMMSStore:
        return self.service.store

    @property
    def approval(self) -> ApprovalTokenManager:
        return self.service.approval

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        current_call_count: int = 0,
    ) -> dict[str, Any]:
        if current_call_count >= self.max_calls_per_request:
            raise MCPBudgetExceededError(
                f"Budget MCP atteint ({self.max_calls_per_request} appels maximum par demande)."
            )
        if tool_name == "get_equipment_history":
            return self.service.get_equipment_history(**arguments)
        if tool_name == "get_open_tickets":
            return self.service.get_open_tickets(**arguments)
        if tool_name == "create_ticket":
            return self.service.create_ticket(**arguments)
        return {
            "ok": False,
            "error": "UNKNOWN_TOOL",
            "message": f"Outil MCP non autorisé : {tool_name}",
        }

    def prepare_ticket_draft(
        self,
        user_id: str,
        equipment_id: str,
        title: str,
        description: str,
        severity: str = "medium",
        citations: list[dict[str, Any]] | None = None,
    ) -> TicketDraft:
        """Prépare un brouillon de ticket et génère son jeton d'approbation lié au contenu exact."""
        token, content_hash = self.approval.issue_token(
            user_id=user_id,
            equipment_id=equipment_id,
            title=title,
            description=description,
        )
        return TicketDraft(
            equipment_id=equipment_id,
            title=title,
            description=description,
            severity=severity,
            requested_by=user_id,
            approval_token=token,
            content_hash=content_hash,
            citations=citations or [],
        )
