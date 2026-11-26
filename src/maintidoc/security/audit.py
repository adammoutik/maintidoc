"""Journalisation minimale d'audit (métadonnées techniques et accès uniquement — aucun contenu brut par défaut)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class AuditEvent(BaseModel):
    """Événement d'audit technique sans contenu brut sensible."""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    request_id: str
    user_id: str
    user_groups: list[str] = Field(default_factory=list)
    event_type: str
    status: str
    latency_ms: float = 0.0
    mcp_calls: int = 0
    model_calls: int = 0
    access_denied: bool = False
    injection_detected: bool = False
    injection_rules: list[str] = Field(default_factory=list)
    document_ids_accessed: list[str] = Field(default_factory=list)
    versions: dict[str, str] = Field(default_factory=dict)


class MinimalAuditLogger:
    """Enregistre les événements techniques au format JSONL (Section 9 : Journalisation)."""

    def __init__(self, log_path: Path | str = "data/logs/audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: AuditEvent) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")

    def read_recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def summarize(self) -> dict[str, Any]:
        events = self.read_recent(limit=1000)
        if not events:
            return {
                "total_events": 0,
                "access_denied_count": 0,
                "injection_blocked_count": 0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
            }
        latencies = [float(e.get("latency_ms", 0.0)) for e in events if float(e.get("latency_ms", 0.0)) > 0]
        return {
            "total_events": len(events),
            "access_denied_count": sum(1 for e in events if e.get("access_denied")),
            "injection_blocked_count": sum(1 for e in events if e.get("injection_detected")),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            "recent_events": events[-15:],
        }
