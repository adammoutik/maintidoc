"""Module de stockage vectoriel industrialisé (Qdrant + Registre de provenance)."""
from .vector_store import EmbeddingManager, MaintiDocVectorStore

__all__ = ["EmbeddingManager", "MaintiDocVectorStore"]
