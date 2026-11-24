"""Gestion des jetons d'approbation humaine (HITL) liés à l'utilisateur et au contenu exact du ticket (Étape 4)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field


class TicketDraft(BaseModel):
    """Brouillon de ticket soumis à l'approbation explicite d'un technicien."""
    draft_id: str = Field(default_factory=lambda: f"DRF-{uuid.uuid4().hex[:8].upper()}")
    equipment_id: str
    title: str
    description: str
    severity: str = Field(default="medium")
    requested_by: str
    idempotency_key: str = Field(default_factory=lambda: f"idem-{uuid.uuid4().hex[:12]}")
    approval_token: str = Field(default="")
    content_hash: str = Field(default="")
    citations: list[dict[str, Any]] = Field(default_factory=list)


class ApprovalTokenManager:
    """Émet et vérifie des jetons HMAC-SHA256 liés à `(user_id, equipment_id, title, description)`.

    Toute modification du titre, de la description ou de l'équipement invalide le jeton
    et impose une nouvelle approbation humaine (Section 6 du CDC).
    """

    def __init__(self, secret_key: str | None = None) -> None:
        self._secret = (
            secret_key
            or os.environ.get("MAINTIDOC_SECRET_KEY")
            or "maintidoc-dev-ephemeral-secret-do-not-use-in-prod"
        ).encode("utf-8")

    @staticmethod
    def compute_content_hash(equipment_id: str, title: str, description: str) -> str:
        canonical = json.dumps(
            {
                "equipment_id": equipment_id.strip(),
                "title": title.strip(),
                "description": description.strip(),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def issue_token(
        self,
        user_id: str,
        equipment_id: str,
        title: str,
        description: str,
        ttl_seconds: int = 900,
    ) -> tuple[str, str]:
        """Retourne `(approval_token, content_hash)`."""
        content_hash = self.compute_content_hash(equipment_id, title, description)
        payload = {
            "u": user_id,
            "h": content_hash,
            "exp": int(time.time()) + ttl_seconds,
            "jti": uuid.uuid4().hex[:8],
        }
        payload_b64 = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload_b64}.{sig}", content_hash

    def verify_token(
        self,
        approval_token: str,
        user_id: str,
        equipment_id: str,
        title: str,
        description: str,
    ) -> tuple[bool, str]:
        """Vérifie la signature, l'expiration, l'identité utilisateur et l'intégrité exacte du contenu."""
        if not approval_token or "." not in approval_token:
            return False, "Jeton d'approbation manquant ou mal formé."
        try:
            payload_b64, sig = approval_token.split(".", 1)
            expected_sig = hmac.new(
                self._secret, payload_b64.encode("ascii"), hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(sig, expected_sig):
                return False, "Signature du jeton d'approbation invalide."

            payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return False, "Jeton d'approbation expiré : une nouvelle validation est requise."
            if payload.get("u") != user_id:
                return False, "Le jeton d'approbation n'appartient pas à l'utilisateur courant."

            expected_hash = self.compute_content_hash(equipment_id, title, description)
            if not hmac.compare_digest(str(payload.get("h", "")), expected_hash):
                return (
                    False,
                    "Le contenu du ticket a été modifié après approbation : une nouvelle validation humaine est obligatoire.",
                )
            return True, "OK"
        except Exception as exc:
            return False, f"Erreur de vérification du jeton : {exc}"
