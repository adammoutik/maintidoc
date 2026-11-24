"""Base CMMS SQLite de démonstration pour l'historique des interventions et les tickets SAN (Étape 4)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_SEED_EQUIPMENT = [
    {
        "equipment_id": "SAN-LAB-2000-A",
        "equipment_type": "SAN-LAB-2000",
        "location": "Salle Serveurs A · Baie R04",
        "allowed_groups": ["tech_n1", "tech_n2", "supervisor", "admin"],
    },
    {
        "equipment_id": "HPE-MSA-2040-01",
        "equipment_type": "HPE-MSA",
        "location": "Datacenter Nord · Baie B12",
        "allowed_groups": ["tech_n1", "tech_n2", "supervisor", "admin"],
    },
    {
        "equipment_id": "DELL-MD3800F-02",
        "equipment_type": "DELL-POWERVAULT",
        "location": "Datacenter Sécurisé · Baie S01",
        "allowed_groups": ["tech_n2", "supervisor", "admin"],
    },
]

DEFAULT_SEED_HISTORY = [
    {
        "intervention_id": "INT-2026-0142",
        "equipment_id": "SAN-LAB-2000-A",
        "date": "2026-09-18T14:20:00Z",
        "technician": "L. Martin (fictif)",
        "category": "alimentation",
        "summary": "Voyant orange PSU-B détecté suite à une micro-coupure PDU. Cordon réenclenché, voyant revenu au vert fixe.",
        "status": "closed",
    },
    {
        "intervention_id": "INT-2026-0189",
        "equipment_id": "SAN-LAB-2000-A",
        "date": "2026-10-22T09:05:00Z",
        "technician": "S. Bernard (fictif)",
        "category": "refroidissement",
        "summary": "Alerte température +38°C sur le tiroir avant ; nettoyage des filtres et vérification des ventilateurs PCM.",
        "status": "closed",
    },
    {
        "intervention_id": "INT-2026-0211",
        "equipment_id": "HPE-MSA-2040-01",
        "date": "2026-10-28T16:40:00Z",
        "technician": "A. Dupont (fictif)",
        "category": "disque",
        "summary": "Disque baie 07 en état LEFTOVR (voyant ambre fixe). Remplacement à chaud par disque certifié HPE et reconstruction RAID terminée.",
        "status": "closed",
    },
    {
        "intervention_id": "INT-2026-0234",
        "equipment_id": "HPE-MSA-2040-01",
        "date": "2026-11-03T11:15:00Z",
        "technician": "M. Lefevre (fictif)",
        "category": "controleur",
        "summary": "Mise à jour firmware contrôleurs A/B (GL225P002) et contrôle des liens Fibre Channel sur les deux fabrics.",
        "status": "closed",
    },
    {
        "intervention_id": "INT-2026-0250",
        "equipment_id": "DELL-MD3800F-02",
        "date": "2026-11-05T08:30:00Z",
        "technician": "N. Girard (fictif)",
        "category": "alimentation",
        "summary": "Défaut ventilateur PCM-1 sur boîtier PowerVault MD3800f (voyant orange clignotant). Module FRU remplacé sous garantie.",
        "status": "closed",
    },
]

DEFAULT_SEED_TICKETS = [
    {
        "ticket_id": "TCK-2026-0091",
        "equipment_id": "HPE-MSA-2040-01",
        "title": "Surveillance voyant ambre intermittent sur PCM-2",
        "description": "Alerte intermittente relevée dans la SMU sur le module d'alimentation PCM-2. Vérification câblage PDU planifiée.",
        "status": "open",
        "created_by": "tech_n2",
        "idempotency_key": "seed-tck-0091",
        "created_at": "2026-11-04T10:00:00Z",
    },
    {
        "ticket_id": "TCK-2026-0094",
        "equipment_id": "DELL-MD3800F-02",
        "title": "Contrôle préventif chemins multipath FC-B",
        "description": "Erreurs CRC mineures sur le port SFP+ 2 du contrôleur RAID 1. Inspection fibre prévue en fenêtre de maintenance.",
        "status": "open",
        "created_by": "supervisor",
        "idempotency_key": "seed-tck-0094",
        "created_at": "2026-11-06T15:30:00Z",
    },
]


class CMMSStore:
    """Stockage SQLite persistant pour le serveur MCP de maintenance (historique, tickets, RBAC, idempotence)."""

    def __init__(self, db_path: Path | str = "data/maintenance_cmms.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS equipment (
                    equipment_id TEXT PRIMARY KEY,
                    equipment_type TEXT NOT NULL,
                    location TEXT NOT NULL,
                    allowed_groups TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equipment_history (
                    intervention_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    technician TEXT NOT NULL,
                    category TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Seeding idempotent si la base est vide
            eq_count = conn.execute("SELECT COUNT(*) FROM equipment").fetchone()[0]
            if eq_count == 0:
                for eq in DEFAULT_SEED_EQUIPMENT:
                    conn.execute(
                        "INSERT OR IGNORE INTO equipment VALUES (?, ?, ?, ?)",
                        (
                            eq["equipment_id"],
                            eq["equipment_type"],
                            eq["location"],
                            json.dumps(eq["allowed_groups"]),
                        ),
                    )
                for h in DEFAULT_SEED_HISTORY:
                    conn.execute(
                        "INSERT OR IGNORE INTO equipment_history VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            h["intervention_id"],
                            h["equipment_id"],
                            h["date"],
                            h["technician"],
                            h["category"],
                            h["summary"],
                            h["status"],
                        ),
                    )
                for t in DEFAULT_SEED_TICKETS:
                    conn.execute(
                        "INSERT OR IGNORE INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            t["ticket_id"],
                            t["equipment_id"],
                            t["title"],
                            t["description"],
                            t["status"],
                            t["created_by"],
                            t["idempotency_key"],
                            t["created_at"],
                        ),
                    )
            conn.commit()

    def get_equipment(self, equipment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM equipment WHERE equipment_id = ?", (equipment_id,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["allowed_groups"] = json.loads(d["allowed_groups"])
            return d

    def list_equipment(self, user_groups: list[str] | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM equipment ORDER BY equipment_id").fetchall()
            out: list[dict[str, Any]] = []
            ug = set(user_groups or [])
            for r in rows:
                d = dict(r)
                d["allowed_groups"] = json.loads(d["allowed_groups"])
                if not ug or (ug & set(d["allowed_groups"])):
                    out.append(d)
            return out

    def check_equipment_access(self, equipment_id: str, user_groups: list[str]) -> tuple[bool, str]:
        eq = self.get_equipment(equipment_id)
        if eq is None:
            return False, f"Équipement inconnu : {equipment_id}"
        allowed = set(eq["allowed_groups"])
        if not (set(user_groups) & allowed):
            return False, f"Accès refusé à l'équipement {equipment_id} (groupes requis : {sorted(allowed)})."
        return True, "OK"

    def get_equipment_history(self, equipment_id: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM equipment_history WHERE equipment_id = ? ORDER BY date DESC LIMIT ?",
                (equipment_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_open_tickets(self, equipment_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE equipment_id = ? AND status = 'open' ORDER BY created_at DESC",
                (equipment_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_all_tickets(self, user_groups: list[str] | None = None) -> list[dict[str, Any]]:
        authorized_ids = {e["equipment_id"] for e in self.list_equipment(user_groups)}
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows if r["equipment_id"] in authorized_ids]

    def create_ticket_idempotent(
        self,
        equipment_id: str,
        title: str,
        description: str,
        created_by: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool]:
        """Crée un ticket de façon idempotente. Retourne `(ticket, was_duplicate)`."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM tickets WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                return dict(existing), True

            ticket_id = f"TCK-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
            created_at = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ticket_id,
                    equipment_id,
                    title.strip(),
                    description.strip(),
                    "open",
                    created_by,
                    idempotency_key,
                    created_at,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
            return dict(row), False
