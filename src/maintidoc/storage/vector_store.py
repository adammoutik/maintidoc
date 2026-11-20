"""Étape 1 : Industrialisation du stockage vectoriel avec Qdrant et Registre SQLite/PostgreSQL.

Fonctionnalités couvertes :
- Remplacement des index locaux éphémères par Qdrant persistant (disque local ou serveur Docker).
- Séparation stricte entre l'index textuel (`maintidoc_textual`, BGE-M3) et l'index visuel (`maintidoc_visual`, CLIP).
- Conservation complète des métadonnées et de la provenance (`document_id`, `version`, `sha256`, `page`, `element_id`, `equipment_type`, `allowed_groups`).
- Persistance, détection de changement par empreinte SHA-256 et mise à jour incrémentale idempotente (`UUIDv5`).
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from maintidoc.models import (
    DocumentManifest,
    ExtractedElement,
    ModalityType,
    SearchFilter,
)

logger = logging.getLogger(__name__)

MAINTIDOC_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def make_point_uuid(document_id: str, version: str, element_id: str, branch: str) -> str:
    """Génère un UUIDv5 déterministe garantissant l'idempotence des mises à jour."""
    key = f"maintidoc:{branch}:{document_id}:{version}:{element_id}"
    return str(uuid.uuid5(MAINTIDOC_NAMESPACE, key))


class EmbeddingManager:
    """Gestionnaire d'encodeurs texte (BGE-M3 / multilingue) et image (CLIP)."""

    def __init__(
        self,
        text_model_name: str = "BAAI/bge-m3",
        clip_model_name: str = "sentence-transformers/clip-ViT-B-32",
        device: str = "cpu",
    ) -> None:
        self.text_model_name = text_model_name
        self.clip_model_name = clip_model_name
        self.device = device
        self._text_encoder: Any = None
        self._clip_encoder: Any = None
        self._text_dim: int | None = None
        self._clip_dim: int = 512

    @property
    def text_encoder(self) -> Any:
        if self._text_encoder is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Chargement du modèle d'embedding textuel : %s (%s)", self.text_model_name, self.device)
            self._text_encoder = SentenceTransformer(self.text_model_name, device=self.device)
            dim_fn = getattr(
                self._text_encoder,
                "get_embedding_dimension",
                getattr(self._text_encoder, "get_sentence_embedding_dimension", None),
            )
            self._text_dim = int(dim_fn() if dim_fn else 1024)
        return self._text_encoder

    @property
    def text_dim(self) -> int:
        if self._text_dim is None:
            _ = self.text_encoder
        return self._text_dim or 1024

    @property
    def clip_encoder(self) -> Any:
        if self._clip_encoder is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Chargement du modèle d'embedding visuel CLIP : %s (%s)", self.clip_model_name, self.device)
            self._clip_encoder = SentenceTransformer(self.clip_model_name, device=self.device)
        return self._clip_encoder

    @property
    def clip_dim(self) -> int:
        return self._clip_dim

    def encode_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Encode une liste de textes en vecteurs unitaires float32."""
        if not texts:
            return np.zeros((0, self.text_dim), dtype=np.float32)
        vecs = self.text_encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_images(self, image_paths: list[str | Path], batch_size: int = 8) -> np.ndarray:
        """Encode une liste d'images PNG/JPEG en vecteurs CLIP unitaires float32."""
        if not image_paths:
            return np.zeros((0, self.clip_dim), dtype=np.float32)
        pil_images = []
        for p in image_paths:
            with Image.open(p) as im:
                pil_images.append(im.convert("RGB"))
        vecs = self.clip_encoder.encode(
            pil_images,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_visual_query(self, query_text: str | None = None, query_image: Image.Image | None = None) -> np.ndarray:
        """Encode une requête visuelle (texte ou photo d'équipement) dans l'espace CLIP."""
        if query_image is not None:
            vec = self.clip_encoder.encode(
                [query_image.convert("RGB")],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vec[0], dtype=np.float32)
        if query_text:
            vec = self.clip_encoder.encode(
                [query_text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vec[0], dtype=np.float32)
        raise ValueError("Fournir `query_text` ou `query_image` pour encoder une requête visuelle.")


class MaintiDocVectorStore:
    """Stockage vectoriel industrialisé séparant index textuel et index visuel sous Qdrant."""

    TEXT_COLLECTION = "maintidoc_textual"
    VISUAL_COLLECTION = "maintidoc_visual"

    def __init__(
        self,
        storage_dir: Path | str = "data/vector_store",
        qdrant_url: str | None = None,
        embedding_manager: EmbeddingManager | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_url = qdrant_url or os.environ.get("QDRANT_URL")

        if self.qdrant_url:
            self.client = QdrantClient(url=self.qdrant_url, timeout=30)
        else:
            qdrant_path = self.storage_dir / "qdrant_db"
            qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(qdrant_path))

        self.registry_path = self.storage_dir / "document_registry.sqlite3"
        self._init_registry()
        self.embedder = embedding_manager or EmbeddingManager()

    def _init_registry(self) -> None:
        """Initialise la table relationnelle de suivi des versions et empreintes SHA-256."""
        with sqlite3.connect(self.registry_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    version TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    equipment_type TEXT NOT NULL,
                    allowed_groups TEXT NOT NULL,
                    language TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    num_texts INTEGER NOT NULL,
                    num_tables INTEGER NOT NULL,
                    num_images INTEGER NOT NULL,
                    num_ocr_elements INTEGER NOT NULL,
                    source_filename TEXT,
                    source_url TEXT,
                    ingested_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def ensure_collections(self, text_dim: int | None = None, clip_dim: int | None = None) -> None:
        """Crée ou adapte les collections séparées `maintidoc_textual` et `maintidoc_visual`."""
        existing = {c.name for c in self.client.get_collections().collections}
        t_dim = text_dim or self.embedder.text_dim
        c_dim = clip_dim or self.embedder.clip_dim

        if self.TEXT_COLLECTION in existing:
            info = self.client.get_collection(self.TEXT_COLLECTION)
            vec_cfg = info.config.params.vectors
            current_dim = getattr(vec_cfg, "size", None)
            if current_dim is not None and int(current_dim) != int(t_dim):
                logger.info(
                    "Redimensionnement de %s (%s -> %s)",
                    self.TEXT_COLLECTION,
                    current_dim,
                    t_dim,
                )
                self.client.delete_collection(self.TEXT_COLLECTION)
                existing.remove(self.TEXT_COLLECTION)

        if self.TEXT_COLLECTION not in existing:
            self.client.create_collection(
                collection_name=self.TEXT_COLLECTION,
                vectors_config=qmodels.VectorParams(
                    size=t_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            logger.info("Collection Qdrant créée : %s (dim=%d)", self.TEXT_COLLECTION, t_dim)

        if self.VISUAL_COLLECTION not in existing:
            self.client.create_collection(
                collection_name=self.VISUAL_COLLECTION,
                vectors_config=qmodels.VectorParams(
                    size=c_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            logger.info("Collection Qdrant créée : %s (dim=%d)", self.VISUAL_COLLECTION, c_dim)

    def get_registered_document(self, document_id: str) -> DocumentManifest | None:
        """Retourne le manifeste d'un document déjà indexé, ou None."""
        with sqlite3.connect(self.registry_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            data["allowed_groups"] = json.loads(data["allowed_groups"])
            return DocumentManifest(**data)

    def list_registered_documents(self) -> list[DocumentManifest]:
        """Liste tous les documents enregistrés dans le registre persistant."""
        with sqlite3.connect(self.registry_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY ingested_at DESC"
            ).fetchall()
            manifests: list[DocumentManifest] = []
            for r in rows:
                data = dict(r)
                data["allowed_groups"] = json.loads(data["allowed_groups"])
                manifests.append(DocumentManifest(**data))
            return manifests

    def delete_document(self, document_id: str) -> dict[str, Any]:
        """Supprime tous les points textuels et visuels d'un document ainsi que son entrée registre."""
        existing = {c.name for c in self.client.get_collections().collections}
        doc_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="document_id",
                    match=qmodels.MatchValue(value=document_id),
                )
            ]
        )
        for col in (self.TEXT_COLLECTION, self.VISUAL_COLLECTION):
            if col in existing:
                self.client.delete(
                    collection_name=col,
                    points_selector=qmodels.FilterSelector(filter=doc_filter),
                )
        with sqlite3.connect(self.registry_path) as conn:
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            conn.commit()
        return {"deleted_document_id": document_id}

    def upsert_document(
        self,
        manifest: DocumentManifest,
        elements: list[ExtractedElement],
        force: bool = False,
    ) -> dict[str, Any]:
        """Indexe ou met à jour de façon idempotente un document dans les index textuel et visuel."""
        self.ensure_collections()
        prev = self.get_registered_document(manifest.document_id)
        if (
            not force
            and prev is not None
            and prev.sha256 == manifest.sha256
            and prev.version == manifest.version
        ):
            return {
                "status": "unchanged",
                "document_id": manifest.document_id,
                "sha256": manifest.sha256,
                "textual_points": 0,
                "visual_points": 0,
            }

        # Si une version antérieure existe, purger ses points avant réinsertion
        if prev is not None:
            self.delete_document(manifest.document_id)

        # 1. Séparation des éléments à indexer dans `maintidoc_textual` :
        #    - Tous les textes, tableaux et pages OCR
        #    - + Les schémas/figures qui possèdent une légende ou un texte OCR (pour la recherche hybride texte+OCR)
        textual_elements = [
            el
            for el in elements
            if el.modality in (ModalityType.TEXT, ModalityType.TABLE, ModalityType.OCR_PAGE)
            or (el.modality in (ModalityType.SCHEMA, ModalityType.IMAGE) and (el.ocr_text or el.text))
        ]

        # 2. Séparation des éléments à indexer dans `maintidoc_visual` :
        #    - Uniquement les schémas et images disposant d'un fichier image valide
        visual_elements = [
            el
            for el in elements
            if el.modality in (ModalityType.SCHEMA, ModalityType.IMAGE)
            and el.image_path
            and Path(el.image_path).is_file()
        ]

        text_points: list[qmodels.PointStruct] = []
        if textual_elements:
            texts_to_encode = [el.searchable_text for el in textual_elements]
            text_vectors = self.embedder.encode_texts(texts_to_encode)
            for el, vec in zip(textual_elements, text_vectors):
                pid = make_point_uuid(
                    el.document_id, el.document_version, el.element_id, branch="textual"
                )
                payload = el.model_dump(mode="json")
                payload["citation_ref"] = el.citation_ref
                payload["searchable_text"] = el.searchable_text
                text_points.append(
                    qmodels.PointStruct(
                        id=pid,
                        vector=vec.tolist(),
                        payload=payload,
                    )
                )
            self.client.upsert(collection_name=self.TEXT_COLLECTION, points=text_points)

        visual_points: list[qmodels.PointStruct] = []
        if visual_elements:
            img_paths = [str(el.image_path) for el in visual_elements]
            img_vectors = self.embedder.encode_images(img_paths)
            for el, vec in zip(visual_elements, img_vectors):
                pid = make_point_uuid(
                    el.document_id, el.document_version, el.element_id, branch="visual"
                )
                payload = el.model_dump(mode="json")
                payload["citation_ref"] = el.citation_ref
                payload["searchable_text"] = el.searchable_text
                visual_points.append(
                    qmodels.PointStruct(
                        id=pid,
                        vector=vec.tolist(),
                        payload=payload,
                    )
                )
            self.client.upsert(collection_name=self.VISUAL_COLLECTION, points=visual_points)

        # Enregistrement dans le registre relationnel
        with sqlite3.connect(self.registry_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    document_id, title, version, sha256, equipment_type,
                    allowed_groups, language, page_count, num_texts,
                    num_tables, num_images, num_ocr_elements,
                    source_filename, source_url, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.document_id,
                    manifest.title,
                    manifest.version,
                    manifest.sha256,
                    manifest.equipment_type,
                    json.dumps(manifest.allowed_groups),
                    manifest.language,
                    manifest.page_count,
                    manifest.num_texts,
                    manifest.num_tables,
                    manifest.num_images,
                    manifest.num_ocr_elements,
                    manifest.source_filename,
                    manifest.source_url,
                    manifest.ingested_at,
                ),
            )
            conn.commit()

        return {
            "status": "indexed",
            "document_id": manifest.document_id,
            "version": manifest.version,
            "sha256": manifest.sha256,
            "textual_points": len(text_points),
            "visual_points": len(visual_points),
        }

    @staticmethod
    def build_qdrant_filter(search_filter: SearchFilter | None) -> qmodels.Filter | None:
        """Construit le filtre Qdrant RBAC et périmètre d'équipement (appliqué AVANT recherche)."""
        if search_filter is None:
            return None
        must_conditions: list[qmodels.Condition] = []

        # Contrôle d'accès documentaire par groupe utilisateur
        if search_filter.user_groups:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="allowed_groups",
                    match=qmodels.MatchAny(any=search_filter.user_groups),
                )
            )

        if search_filter.equipment_types:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="equipment_type",
                    match=qmodels.MatchAny(any=search_filter.equipment_types),
                )
            )

        if search_filter.document_ids:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="document_id",
                    match=qmodels.MatchAny(any=search_filter.document_ids),
                )
            )

        if search_filter.modalities:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="modality",
                    match=qmodels.MatchAny(any=search_filter.modalities),
                )
            )

        if not must_conditions:
            return None
        return qmodels.Filter(must=must_conditions)

    def query_textual(
        self,
        query: str,
        top_k: int = 10,
        search_filter: SearchFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Interroge la collection `maintidoc_textual` avec filtrage RBAC."""
        self.ensure_collections()
        q_vec = self.embedder.encode_texts([query])[0].tolist()
        q_filter = self.build_qdrant_filter(search_filter)
        res = self.client.query_points(
            collection_name=self.TEXT_COLLECTION,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        hits: list[dict[str, Any]] = []
        for rank, pt in enumerate(res.points, 1):
            payload = dict(pt.payload or {})
            hits.append(
                {
                    "point_id": str(pt.id),
                    "rank": rank,
                    "score": float(pt.score),
                    "payload": payload,
                }
            )
        return hits

    def query_visual(
        self,
        visual_query: str | None = None,
        query_image: Image.Image | None = None,
        top_k: int = 6,
        search_filter: SearchFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Interroge la collection `maintidoc_visual` (CLIP) par texte ou par photo d'équipement."""
        self.ensure_collections()
        q_vec = self.embedder.encode_visual_query(
            query_text=visual_query, query_image=query_image
        ).tolist()
        q_filter = self.build_qdrant_filter(search_filter)
        res = self.client.query_points(
            collection_name=self.VISUAL_COLLECTION,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        hits: list[dict[str, Any]] = []
        for rank, pt in enumerate(res.points, 1):
            payload = dict(pt.payload or {})
            hits.append(
                {
                    "point_id": str(pt.id),
                    "rank": rank,
                    "score": float(pt.score),
                    "payload": payload,
                }
            )
        return hits

    def scroll_authorized_textual_payloads(
        self,
        search_filter: SearchFilter | None = None,
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        """Récupère les éléments autorisés de `maintidoc_textual` pour la branche lexicale BM25."""
        existing = {c.name for c in self.client.get_collections().collections}
        if self.TEXT_COLLECTION not in existing:
            return []
        q_filter = self.build_qdrant_filter(search_filter)
        points, _ = self.client.scroll(
            collection_name=self.TEXT_COLLECTION,
            scroll_filter=q_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [{"point_id": str(p.id), "payload": dict(p.payload or {})} for p in points]

    def get_store_statistics(self) -> dict[str, Any]:
        """Retourne les statistiques détaillées des deux collections Qdrant et du registre."""
        existing = {c.name for c in self.client.get_collections().collections}
        text_count = (
            self.client.count(collection_name=self.TEXT_COLLECTION, exact=True).count
            if self.TEXT_COLLECTION in existing
            else 0
        )
        vis_count = (
            self.client.count(collection_name=self.VISUAL_COLLECTION, exact=True).count
            if self.VISUAL_COLLECTION in existing
            else 0
        )
        docs = self.list_registered_documents()
        return {
            "textual_collection": self.TEXT_COLLECTION,
            "textual_points_count": text_count,
            "visual_collection": self.VISUAL_COLLECTION,
            "visual_points_count": vis_count,
            "registered_documents_count": len(docs),
            "documents": [d.model_dump() for d in docs],
        }
