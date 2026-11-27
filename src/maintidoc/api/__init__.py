"""Backend FastAPI MaintiDoc (Authentification, Orchestration LangGraph, MCP & HITL)."""
from .server import app, create_app

__all__ = ["app", "create_app"]
