"""API FastAPI MaintiDoc : Authentification, RBAC, Workflow LangGraph, Approbation Ticket HITL et Audit."""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from maintidoc.agent.graph import MaintiDocAgent
from maintidoc.mcp.client import MaintenanceMCPClient
from maintidoc.mcp.cmms_store import CMMSStore
from maintidoc.mcp.server import MaintenanceMCPService
from maintidoc.retrieval.hybrid_search import HybridMultimodalRetriever, MultilingualReranker
from maintidoc.security.audit import MinimalAuditLogger
from maintidoc.security.auth import AuthContext, AuthManager
from maintidoc.storage.vector_store import EmbeddingManager, MaintiDocVectorStore

load_dotenv()


class LoginRequest(BaseModel):
    user_id: str = Field(..., examples=["tech_n1", "tech_n2", "supervisor", "admin"])
    pin: str | None = Field(default=None, description="Code PIN de démonstration optionnel")


class QueryRequest(BaseModel):
    question: str
    visual_query: str = ""
    image_base64: str | None = None
    equipment_types: list[str] | None = None
    document_ids: list[str] | None = None
    model_name: str | None = None
    use_ollama: bool = True


class TicketApprovalRequest(BaseModel):
    equipment_id: str
    title: str
    description: str
    approval_token: str
    idempotency_key: str


class TicketResignRequest(BaseModel):
    equipment_id: str
    title: str
    description: str
    idempotency_key: str


def create_app(
    agent: MaintiDocAgent | None = None,
    auth_manager: AuthManager | None = None,
    store_dir: Path | str = "data/vector_store",
    cmms_db_path: Path | str = "data/maintenance_cmms.sqlite3",
    audit_log_path: Path | str = "data/logs/audit.jsonl",
    extracted_dir: Path | str = "data/extracted",
) -> FastAPI:
    """Factory FastAPI permettant l'injection de dépendances pour la production et les tests."""
    application = FastAPI(
        title="MaintiDoc API — Agentic Multimodal RAG for SAN Maintenance",
        version="1.0.0",
        description="API FastAPI sécurisée (RBAC, LangGraph, MCP, Validation Humaine, Audit minimal).",
    )

    auth = auth_manager or AuthManager()
    audit_logger = MinimalAuditLogger(log_path=audit_log_path)
    extracted_root = Path(extracted_dir)

    state_holder: dict[str, Any] = {"agent": agent}

    def get_agent() -> MaintiDocAgent:
        if state_holder["agent"] is None:
            text_model = os.environ.get(
                "MAINTIDOC_TEXT_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
            reranker_model = os.environ.get(
                "MAINTIDOC_RERANKER_MODEL",
                "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            )
            emb = EmbeddingManager(text_model_name=text_model, device="cpu")
            vstore = MaintiDocVectorStore(storage_dir=store_dir, embedding_manager=emb)
            reranker = MultilingualReranker(model_name=reranker_model, device="cpu", enabled=True)
            retriever = HybridMultimodalRetriever(vector_store=vstore, reranker=reranker)
            mcp_svc = MaintenanceMCPService(cmms_store=CMMSStore(db_path=cmms_db_path))
            mcp_client = MaintenanceMCPClient(service=mcp_svc)
            state_holder["agent"] = MaintiDocAgent(
                retriever=retriever,
                mcp_client=mcp_client,
                audit_logger=audit_logger,
            )
        return state_holder["agent"]

    def get_current_user(authorization: str | None = Header(default=None)) -> AuthContext:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="En-tête `Authorization: Bearer <token>` manquant.",
            )
        token = authorization.split(" ", 1)[1].strip()
        ctx = auth.verify_access_token(token)
        if ctx is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Jeton d'accès invalide ou expiré.",
            )
        return ctx

    @application.get("/health")
    def health() -> dict[str, Any]:
        from maintidoc.validation.citations import resolve_llm_provider

        provider, active_model = resolve_llm_provider()
        return {
            "status": "ok",
            "service": "maintidoc-api",
            "llm_provider": provider,
            "default_llm_model": active_model,
            "default_ollama_model": os.environ.get("OLLAMA_MODEL", "qwen3-vl:2b"),
            "qdrant_mode": "server" if os.environ.get("QDRANT_URL") else "local",
        }

    @application.post("/auth/login")
    def login(req: LoginRequest) -> dict[str, Any]:
        ctx = auth.authenticate_demo_user(req.user_id, pin=req.pin)
        if ctx is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Identifiant ou code PIN de démonstration invalide.",
            )
        token = auth.create_access_token(ctx)
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": ctx.model_dump(),
        }

    @application.post("/api/v1/query")
    def query_agent(
        req: QueryRequest,
        user: AuthContext = Depends(get_current_user),
    ) -> dict[str, Any]:
        ag = get_agent()
        img_bytes = base64.b64decode(req.image_base64) if req.image_base64 else None
        result = ag.run(
            question=req.question,
            user_id=user.user_id,
            user_groups=user.groups,
            visual_query=req.visual_query,
            image_bytes=img_bytes,
            equipment_types=req.equipment_types,
            document_ids=req.document_ids,
            model_name=req.model_name,
            use_ollama=req.use_ollama,
        )
        resp = result.get("response")
        val = result.get("validation_report")
        pkt = result.get("evidence_packet")
        return {
            "request_id": result.get("request_id"),
            "user_id": user.user_id,
            "latency_ms": result.get("latency_ms", 0.0),
            "access_granted": result.get("access_granted", True),
            "injection_detected": result.get("injection_detected", False),
            "injection_rules": result.get("injection_rules", []),
            "response": resp.model_dump() if resp else None,
            "validation_report": val.model_dump() if val else None,
            "mcp_history": result.get("mcp_history"),
            "mcp_open_tickets": result.get("mcp_open_tickets"),
            "pending_human_approval": result.get("pending_human_approval", False),
            "ticket_draft": result.get("ticket_draft"),
            "active_agents": result.get("active_agents", []),
            "trace_steps": result.get("trace_steps", []),
            "retrieval_metrics": pkt.retrieval_metrics if pkt else {},
        }

    @application.post("/api/v1/tickets/resign")
    def resign_ticket_draft(
        req: TicketResignRequest,
        user: AuthContext = Depends(get_current_user),
    ) -> dict[str, Any]:
        """Émet un nouveau jeton d'approbation lorsqu'un technicien modifie un brouillon avant validation."""
        ag = get_agent()
        ok, reason = ag.mcp_client.store.check_equipment_access(req.equipment_id, user.groups)
        if not ok:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=reason)
        token, content_hash = ag.mcp_client.approval.issue_token(
            user_id=user.user_id,
            equipment_id=req.equipment_id,
            title=req.title,
            description=req.description,
        )
        return {
            "approval_token": token,
            "content_hash": content_hash,
            "idempotency_key": req.idempotency_key,
        }

    @application.post("/api/v1/tickets/approve")
    def approve_ticket(
        req: TicketApprovalRequest,
        user: AuthContext = Depends(get_current_user),
    ) -> dict[str, Any]:
        ag = get_agent()
        res = ag.approve_and_create_ticket(
            user_id=user.user_id,
            user_groups=user.groups,
            equipment_id=req.equipment_id,
            title=req.title,
            description=req.description,
            approval_token=req.approval_token,
            idempotency_key=req.idempotency_key,
        )
        if not res.get("ok"):
            code = (
                status.HTTP_403_FORBIDDEN
                if res.get("error") == "ACCESS_DENIED"
                else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(status_code=code, detail=res.get("message", res.get("error")))
        return res

    @application.get("/api/v1/documents")
    def list_authorized_documents(user: AuthContext = Depends(get_current_user)) -> dict[str, Any]:
        ag = get_agent()
        all_docs = ag.retriever.vector_store.list_registered_documents()
        authorized = [
            d.model_dump()
            for d in all_docs
            if AuthManager.has_group_overlap(user.groups, d.allowed_groups)
        ]
        return {"user_id": user.user_id, "count": len(authorized), "documents": authorized}

    @application.get("/api/v1/documents/{document_id}/image/{element_id}")
    def get_authorized_image(
        document_id: str,
        element_id: str,
        user: AuthContext = Depends(get_current_user),
    ) -> FileResponse:
        """Applique le contrôle d'accès RBAC à l'ouverture des images extraites (Section 4.2)."""
        ag = get_agent()
        doc = ag.retriever.vector_store.get_registered_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document introuvable.")
        if not AuthManager.has_group_overlap(user.groups, doc.allowed_groups):
            raise HTTPException(status_code=403, detail="Accès RBAC refusé à ce document.")
        img_path = extracted_root / document_id / "images" / f"{element_id}.png"
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Image introuvable.")
        return FileResponse(img_path, media_type="image/png")

    @application.get("/api/v1/cmms/tickets")
    def list_cmms_tickets(user: AuthContext = Depends(get_current_user)) -> dict[str, Any]:
        ag = get_agent()
        return {
            "user_id": user.user_id,
            "tickets": ag.mcp_client.store.list_all_tickets(user_groups=user.groups),
        }

    @application.get("/api/v1/audit/summary")
    def audit_summary(user: AuthContext = Depends(get_current_user)) -> dict[str, Any]:
        if not ({"supervisor", "admin"} & set(user.groups)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Journal d'audit réservé aux superviseurs et administrateurs.",
            )
        return audit_logger.summarize()

    return application


app = create_app()
