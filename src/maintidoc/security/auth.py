"""Authentification par jeton signé HMAC et gestion RBAC (Étape 5 — Section 9 du CDC)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any

from pydantic import BaseModel, Field


class AuthContext(BaseModel):
    """Identité vérifiée et groupes RBAC d'un utilisateur."""
    user_id: str
    display_name: str
    role: str
    groups: list[str] = Field(default_factory=list)


# Utilisateurs fictifs de démonstration (Section 2 : « Les utilisateurs et les tickets sont fictifs. »)
DEMO_USERS: dict[str, dict[str, Any]] = {
    "tech_n1": {
        "user_id": "tech_n1",
        "display_name": "Technicien N1 (SAN-LAB & HPE MSA)",
        "role": "technician_l1",
        "groups": ["tech_n1"],
        "demo_pin": "n1-demo",
    },
    "tech_n2": {
        "user_id": "tech_n2",
        "display_name": "Technicien N2 (Toutes familles SAN)",
        "role": "technician_l2",
        "groups": ["tech_n1", "tech_n2"],
        "demo_pin": "n2-demo",
    },
    "supervisor": {
        "user_id": "supervisor",
        "display_name": "Responsable Maintenance",
        "role": "supervisor",
        "groups": ["tech_n1", "tech_n2", "supervisor"],
        "demo_pin": "sup-demo",
    },
    "admin": {
        "user_id": "admin",
        "display_name": "Administrateur Plateforme",
        "role": "admin",
        "groups": ["tech_n1", "tech_n2", "supervisor", "admin"],
        "demo_pin": "admin-demo",
    },
}


class AuthManager:
    """Émission et vérification de jetons Bearer signés (secrets injectés à l'exécution uniquement)."""

    def __init__(self, secret_key: str | None = None) -> None:
        self._secret = (
            secret_key
            or os.environ.get("MAINTIDOC_SECRET_KEY")
            or "maintidoc-dev-ephemeral-secret-do-not-use-in-prod"
        ).encode("utf-8")

    def authenticate_demo_user(self, user_id: str, pin: str | None = None) -> AuthContext | None:
        rec = DEMO_USERS.get(user_id)
        if not rec:
            return None
        if pin is not None and pin != rec["demo_pin"]:
            return None
        return AuthContext(
            user_id=rec["user_id"],
            display_name=rec["display_name"],
            role=rec["role"],
            groups=list(rec["groups"]),
        )

    def create_access_token(self, auth_ctx: AuthContext, ttl_seconds: int = 3600) -> str:
        payload = {
            "sub": auth_ctx.user_id,
            "name": auth_ctx.display_name,
            "role": auth_ctx.role,
            "groups": auth_ctx.groups,
            "exp": int(time.time()) + ttl_seconds,
        }
        body = base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        sig = hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{body}.{sig}"

    def verify_access_token(self, token: str) -> AuthContext | None:
        if not token or "." not in token:
            return None
        try:
            body, sig = token.split(".", 1)
            expected = hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return None
            payload = json.loads(base64.urlsafe_b64decode(body.encode("ascii")).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            return AuthContext(
                user_id=str(payload["sub"]),
                display_name=str(payload.get("name", payload["sub"])),
                role=str(payload.get("role", "technician_l1")),
                groups=list(payload.get("groups", [])),
            )
        except Exception:
            return None

    @staticmethod
    def has_group_overlap(user_groups: list[str], allowed_groups: list[str]) -> bool:
        return bool(set(user_groups) & set(allowed_groups))
