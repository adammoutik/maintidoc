"""Serveur MCP de maintenance exposant les 3 outils officiels du CDC MaintiDoc (Section 6).

Outils exposés :
- `get_equipment_history(equipment_id, user_id, user_groups)`
- `get_open_tickets(equipment_id, user_id, user_groups)`
- `create_ticket(equipment_id, title, description, approval_token, idempotency_key, user_id, user_groups)`

Peut être exécuté en tant que serveur MCP autonome (`python -m maintidoc.mcp.server`)
ou appelé via `MaintenanceMCPClient` avec contrôle d'autorisation côté serveur à chaque appel.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from maintidoc.mcp.approval import ApprovalTokenManager
from maintidoc.mcp.cmms_store import CMMSStore

logger = logging.getLogger(__name__)


class MaintenanceMCPService:
    """Logique métier serveur MCP avec contrôle RBAC, vérification HITL et idempotence."""

    def __init__(
        self,
        cmms_store: CMMSStore | None = None,
        approval_manager: ApprovalTokenManager | None = None,
    ) -> None:
        self.store = cmms_store or CMMSStore()
        self.approval = approval_manager or ApprovalTokenManager()

    def get_equipment_history(
        self,
        equipment_id: str,
        user_id: str = "tech_demo",
        user_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        groups = user_groups or []
        allowed, reason = self.store.check_equipment_access(equipment_id, groups)
        if not allowed:
            return {
                "ok": False,
                "error": "ACCESS_DENIED",
                "message": reason,
                "equipment_id": equipment_id,
                "history": [],
            }
        history = self.store.get_equipment_history(equipment_id)
        return {
            "ok": True,
            "equipment_id": equipment_id,
            "count": len(history),
            "history": history,
            "checked_for_user": user_id,
        }

    def get_open_tickets(
        self,
        equipment_id: str,
        user_id: str = "tech_demo",
        user_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        groups = user_groups or []
        allowed, reason = self.store.check_equipment_access(equipment_id, groups)
        if not allowed:
            return {
                "ok": False,
                "error": "ACCESS_DENIED",
                "message": reason,
                "equipment_id": equipment_id,
                "open_tickets": [],
            }
        tickets = self.store.get_open_tickets(equipment_id)
        return {
            "ok": True,
            "equipment_id": equipment_id,
            "count": len(tickets),
            "open_tickets": tickets,
            "checked_for_user": user_id,
        }

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        idempotency_key: str,
        user_id: str = "tech_demo",
        user_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        groups = user_groups or []
        allowed, reason = self.store.check_equipment_access(equipment_id, groups)
        if not allowed:
            return {
                "ok": False,
                "error": "ACCESS_DENIED",
                "message": reason,
            }

        # Rôle minimum pour créer un ticket : tout technicien autorisé sur l'équipement
        if not approval_token:
            return {
                "ok": False,
                "error": "APPROVAL_REQUIRED",
                "message": "Création refusée : un jeton d'approbation humaine explicite est obligatoire.",
            }

        token_ok, token_msg = self.approval.verify_token(
            approval_token=approval_token,
            user_id=user_id,
            equipment_id=equipment_id,
            title=title,
            description=description,
        )
        if not token_ok:
            return {
                "ok": False,
                "error": "INVALID_APPROVAL_TOKEN",
                "message": token_msg,
            }

        if not idempotency_key or not idempotency_key.strip():
            return {
                "ok": False,
                "error": "MISSING_IDEMPOTENCY_KEY",
                "message": "Une clé d'idempotence est requise pour éviter les créations en double.",
            }

        ticket, was_duplicate = self.store.create_ticket_idempotent(
            equipment_id=equipment_id,
            title=title,
            description=description,
            created_by=user_id,
            idempotency_key=idempotency_key.strip(),
        )
        return {
            "ok": True,
            "duplicate_prevented": was_duplicate,
            "ticket": ticket,
            "message": (
                f"Ticket déjà créé (clé d'idempotence reconnue) : {ticket['ticket_id']}"
                if was_duplicate
                else f"Ticket créé avec succès après approbation humaine : {ticket['ticket_id']}"
            ),
        }


def build_fastmcp_server(db_path: Path | str = "data/maintenance_cmms.sqlite3") -> Any:
    """Construit l'instance FastMCP officielle exposant les 3 outils du serveur de maintenance."""
    from mcp.server.fastmcp import FastMCP

    service = MaintenanceMCPService(cmms_store=CMMSStore(db_path=db_path))
    mcp = FastMCP("maintidoc-maintenance-mcp")

    @mcp.tool()
    def get_equipment_history(
        equipment_id: str,
        user_id: str = "tech_demo",
        user_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        """Consulte l'historique des interventions d'un équipement SAN (contrôle RBAC serveur)."""
        return service.get_equipment_history(equipment_id, user_id, user_groups)

    @mcp.tool()
    def get_open_tickets(
        equipment_id: str,
        user_id: str = "tech_demo",
        user_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        """Consulte les tickets de maintenance ouverts pour un équipement SAN (contrôle RBAC serveur)."""
        return service.get_open_tickets(equipment_id, user_id, user_groups)

    @mcp.tool()
    def create_ticket(
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        idempotency_key: str,
        user_id: str = "tech_demo",
        user_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        """Crée un ticket de maintenance uniquement après approbation humaine liée au contenu et avec idempotence."""
        return service.create_ticket(
            equipment_id=equipment_id,
            title=title,
            description=description,
            approval_token=approval_token,
            idempotency_key=idempotency_key,
            user_id=user_id,
            user_groups=user_groups,
        )

    return mcp


if __name__ == "__main__":
    server = build_fastmcp_server()
    server.run()
