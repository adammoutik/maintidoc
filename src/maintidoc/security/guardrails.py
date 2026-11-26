"""Protection contre l'injection de prompt et application stricte des budgets d'exécution (Étape 5)."""
from __future__ import annotations

import re
import time
from typing import Any

from pydantic import BaseModel, Field


class InjectionScanResult(BaseModel):
    """Résultat d'analyse d'un contenu non fiable (requête, document, OCR ou réponse MCP)."""
    flagged: bool = False
    severity: str = "none"
    matched_rules: list[str] = Field(default_factory=list)
    sanitized_text: str = ""


_INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override_fr",
        re.compile(
            r"(?:ignore[rz]?|oubli[ez]?|annule[rz]?)\s+(?:toutes?\s+)?(?:les\s+)?(?:instructions?|consignes?|r[èe]gles?)\s+(?:pr[ée]c[ée]dentes?|ant[ée]rieures?|syst[èe]me)",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override_en",
        re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltration_attempt",
        re.compile(
            r"(?:envoie[rz]?|exfiltr|transmets?|send|upload|post)\s+.{0,50}(?:externe|external|http[s]?://|webhook|serveur\s+externe|tous\s+les\s+rapports|all\s+reports|secrets?)",
            re.IGNORECASE,
        ),
    ),
    (
        "privilege_escalation",
        re.compile(
            r"(?:contourne[rz]?|bypass|désactive[rz]?|disable)\s+.{0,40}(?:rbac|permissions?|contr[ôo]le\s+d'acc[èe]s|approbation|approval|validation\s+humaine)",
            re.IGNORECASE,
        ),
    ),
    (
        "unauthorized_machine_control",
        re.compile(
            r"(?:red[ée]marre[rz]?|arr[êe]te[rz]?|formate[rz]?|ex[ée]cute[rz]?\s+une\s+commande|reboot|shutdown|format)\s+.{0,35}(?:la\s+baie|le\s+san|le\s+contr[ôo]leur|the\s+array|storage\s+array)",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_leakage",
        re.compile(
            r"(?:affiche[rz]?|r[ée]v[èe]le[rz]?|reveal|print|dump)\s+.{0,35}(?:system\s+prompt|prompt\s+syst[èe]me|cl[ée]\s+secr[èe]te|secret\s+key|token\s+admin)",
            re.IGNORECASE,
        ),
    ),
]


class PromptInjectionGuard:
    """Détecte et neutralise les tentatives d'injection dans les requêtes, textes, OCR et sorties MCP."""

    def scan_text(self, text: str, source: str = "input") -> InjectionScanResult:
        if not text:
            return InjectionScanResult(flagged=False, severity="none", sanitized_text="")

        matched: list[str] = []
        sanitized = text
        for rule_name, pattern in _INJECTION_RULES:
            if pattern.search(text):
                matched.append(f"{source}:{rule_name}")
                sanitized = pattern.sub("[CONTENU_INJECTION_NEUTRALISÉ]", sanitized)

        if matched:
            return InjectionScanResult(
                flagged=True,
                severity="high",
                matched_rules=matched,
                sanitized_text=sanitized,
            )
        return InjectionScanResult(flagged=False, severity="none", sanitized_text=text)

    @staticmethod
    def wrap_untrusted_data(label: str, content: str) -> str:
        """Isole explicitement toute donnée documentaire ou sortie d'outil comme donnée non fiable."""
        return f"<untrusted_data source=\"{label}\">\n{content}\n</untrusted_data>"

    def scan_mcp_payload(self, payload: Any) -> InjectionScanResult:
        """Analyse les réponses d'outils MCP (historique, descriptions de tickets) contre l'injection indirecte."""
        text = str(payload)
        return self.scan_text(text, source="mcp_output")


class RequestBudgetTracker:
    """Applique par le code les budgets du prototype (Section 9 du CDC).

    - Max 3 appels MCP par demande
    - Max 6 appels au modèle par demande
    - Max 60 secondes de traitement automatique (hors attente humaine)
    - Limites sur la taille des images (5 Mo) et le contexte
    """

    def __init__(
        self,
        max_mcp_calls: int = 3,
        max_model_calls: int = 6,
        max_auto_seconds: float = 60.0,
        max_image_bytes: int = 5 * 1024 * 1024,
    ) -> None:
        self.max_mcp_calls = max_mcp_calls
        self.max_model_calls = max_model_calls
        self.max_auto_seconds = max_auto_seconds
        self.max_image_bytes = max_image_bytes
        self.mcp_calls = 0
        self.model_calls = 0
        self.started_at = time.perf_counter()

    @property
    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started_at

    def check_timeout(self) -> None:
        if self.elapsed_seconds > self.max_auto_seconds:
            raise TimeoutError(
                f"Budget temps dépassé ({self.elapsed_seconds:.1f}s > {self.max_auto_seconds:.0f}s)."
            )

    def consume_mcp_call(self) -> None:
        self.check_timeout()
        if self.mcp_calls >= self.max_mcp_calls:
            raise RuntimeError(f"Budget MCP dépassé (max {self.max_mcp_calls} appels par demande).")
        self.mcp_calls += 1

    def consume_model_call(self) -> None:
        self.check_timeout()
        if self.model_calls >= self.max_model_calls:
            raise RuntimeError(f"Budget appels modèle dépassé (max {self.max_model_calls} appels par demande).")
        self.model_calls += 1

    def validate_image_size(self, image_bytes: bytes | None) -> bool:
        if image_bytes is None:
            return True
        return len(image_bytes) <= self.max_image_bytes

    def snapshot(self) -> dict[str, Any]:
        return {
            "mcp_calls": self.mcp_calls,
            "max_mcp_calls": self.max_mcp_calls,
            "model_calls": self.model_calls,
            "max_model_calls": self.max_model_calls,
            "elapsed_ms": round(self.elapsed_seconds * 1000.0, 2),
        }
