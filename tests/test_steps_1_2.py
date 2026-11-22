"""Tests unitaires et d'intégration pour les Étapes 1 et 2 de MaintiDoc."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from maintidoc.ingestion.extractor import MultimodalPDFExtractor
from maintidoc.models import (
    CitationReference,
    EquipmentFamily,
    MaintiDocResponse,
    ModalityType,
    SearchFilter,
)
from maintidoc.retrieval.hybrid_search import (
    HybridMultimodalRetriever,
    MultilingualReranker,
    auto_translate_visual_query,
)
from maintidoc.storage.vector_store import MaintiDocVectorStore
from maintidoc.validation.citations import CitationValidator, parse_maintidoc_json


class FastMockEmbeddingManager:
    """Encodeur déterministe léger pour tests unitaires rapides sans téléchargement réseau."""

    text_dim = 64
    clip_dim = 64

    @staticmethod
    def _hash_vec(text: str, dim: int = 64) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        for token in text.lower().split():
            idx = hash(token) % dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return np.asarray([self._hash_vec(t, self.text_dim) for t in texts], dtype=np.float32)

    def encode_images(self, image_paths: list[str | Path], batch_size: int = 8) -> np.ndarray:
        return np.asarray([self._hash_vec(str(p), self.clip_dim) for p in image_paths], dtype=np.float32)

    def encode_visual_query(self, query_text: str | None = None, query_image=None) -> np.ndarray:
        return self._hash_vec(query_text or "image", self.clip_dim)


def test_pdf_extraction_and_tables_on_real_manuals(tmp_path: Path) -> None:
    """Vérifie l'extraction PyMuPDF (textes, tableaux, schémas) sur le manuel SAN de référence et le manuel HPE MSA."""
    manuals_dir = ROOT_DIR / "data" / "manuals"
    san_pdf = manuals_dir / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"
    hpe_pdf = manuals_dir / "HPE_MSA_2040_User_Guide.pdf"
    assert san_pdf.is_file(), "Le manuel SAN-MAN-001 doit être présent"
    assert hpe_pdf.is_file(), "Le manuel HPE MSA 2040 (90 pages) doit être présent"

    extractor = MultimodalPDFExtractor(
        output_dir=tmp_path / "extracted",
        enable_ocr=False,
        render_vector_diagrams=False,
    )

    manifest_san, elems_san = extractor.extract_pdf(
        pdf_source=san_pdf,
        document_id="SAN-MAN-001",
        equipment_type=EquipmentFamily.SAN_LAB.value,
        ocr_on_images=False,
    )
    assert manifest_san.page_count == 9
    assert manifest_san.num_tables >= 5
    assert manifest_san.num_images >= 5
    assert any(e.modality == ModalityType.TABLE for e in elems_san)
    assert any(e.modality == ModalityType.SCHEMA for e in elems_san)

    # Test sur un extrait de 15 pages du manuel HPE MSA 2040 (90 pages au total)
    manifest_hpe, elems_hpe = extractor.extract_pdf(
        pdf_source=hpe_pdf,
        document_id="HPE-MSA-2040-UG",
        equipment_type=EquipmentFamily.HPE_MSA.value,
        max_pages=15,
        ocr_on_images=False,
    )
    assert manifest_hpe.page_count == 15
    assert manifest_hpe.num_texts >= 10
    assert manifest_hpe.num_tables >= 2
    assert len(elems_hpe) > 15


def test_step1_qdrant_separation_idempotence_and_rbac(tmp_path: Path) -> None:
    """Vérifie l'Étape 1 : collections Qdrant séparées, registre SQLite SHA-256, idempotence et filtrage RBAC."""
    manuals_dir = ROOT_DIR / "data" / "manuals"
    san_pdf = manuals_dir / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"

    extractor = MultimodalPDFExtractor(output_dir=tmp_path / "extracted", enable_ocr=False)
    manifest, elements = extractor.extract_pdf(
        pdf_source=san_pdf,
        document_id="SAN-MAN-001",
        version="v1.0",
        equipment_type=EquipmentFamily.SAN_LAB.value,
        allowed_groups=["tech_n2", "admin"],
        ocr_on_images=False,
    )

    store = MaintiDocVectorStore(
        storage_dir=tmp_path / "store",
        embedding_manager=FastMockEmbeddingManager(),  # type: ignore[arg-type]
    )

    # 1. Premier upsert
    res1 = store.upsert_document(manifest, elements)
    assert res1["status"] == "indexed"
    assert res1["textual_points"] > 0
    assert res1["visual_points"] >= 5

    # 2. Second upsert sans modification -> idempotent ('unchanged')
    res2 = store.upsert_document(manifest, elements, force=False)
    assert res2["status"] == "unchanged"

    # 3. Vérification des statistiques et séparation des collections
    stats = store.get_store_statistics()
    assert stats["textual_points_count"] == res1["textual_points"]
    assert stats["visual_points_count"] == res1["visual_points"]
    assert stats["registered_documents_count"] == 1

    # 4. Vérification du filtrage RBAC avant récupération
    denied_hits = store.query_textual(
        "voyant orange",
        top_k=5,
        search_filter=SearchFilter(user_groups=["tech_n1"]),
    )
    assert len(denied_hits) == 0, "tech_n1 ne doit pas accéder à un document réservé tech_n2/admin"

    allowed_hits = store.query_textual(
        "voyant orange",
        top_k=5,
        search_filter=SearchFilter(user_groups=["tech_n2"]),
    )
    assert len(allowed_hits) > 0, "tech_n2 doit récupérer les preuves autorisées"


def test_step2_hybrid_retrieval_rrf_reranker_and_citation_validation(tmp_path: Path) -> None:
    """Vérifie l'Étape 2 : Recherche hybride 3 branches, RRF, Reranker, Paquet de preuves et Validation des citations."""
    manuals_dir = ROOT_DIR / "data" / "manuals"
    san_pdf = manuals_dir / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"

    extractor = MultimodalPDFExtractor(output_dir=tmp_path / "extracted", enable_ocr=False)
    manifest, elements = extractor.extract_pdf(
        pdf_source=san_pdf,
        document_id="SAN-MAN-001",
        equipment_type=EquipmentFamily.SAN_LAB.value,
        allowed_groups=["tech_n1", "tech_n2"],
        ocr_on_images=False,
    )

    store = MaintiDocVectorStore(
        storage_dir=tmp_path / "store",
        embedding_manager=FastMockEmbeddingManager(),  # type: ignore[arg-type]
    )
    store.upsert_document(manifest, elements)

    reranker = MultilingualReranker(enabled=False)  # Utilise le repli déterministe en test unitaire
    retriever = HybridMultimodalRetriever(vector_store=store, reranker=reranker)

    packet = retriever.search_and_select_evidence(
        question="Que signifie le voyant orange sur le panneau avant du SAN-LAB 2000 ?",
        search_filter=SearchFilter(user_groups=["tech_n1"]),
        use_reranker=True,
        top_pages=3,
        max_images=2,
    )

    assert len(packet.selected_elements) > 0
    assert len(packet.page_ranking) > 0
    assert len(packet.allowed_citations) > 0
    assert "orange" in auto_translate_visual_query("Que signifie le voyant orange ?")

    validator = CitationValidator()
    first_el = packet.selected_elements[0]

    # Cas 1 : Réponse avec citation valide issue du paquet de preuves
    valid_response = MaintiDocResponse(
        status="answered",
        answer=f"Le voyant orange indique une alerte selon {first_el.text[:120]}",
        citations=[
            CitationReference(
                document_id=first_el.document_id,
                page=first_el.page,
                element_id=first_el.element_id,
            )
        ],
        uncertainties=[],
        clarification_question=None,
    )
    report_ok = validator.validate_response(valid_response, packet)
    assert report_ok.is_valid is True
    assert report_ok.valid_citations == 1
    assert report_ok.invalid_citations == 0

    # Cas 2 : Réponse avec citation inventée (hallucination de page / élément)
    bad_response = parse_maintidoc_json(
        '{"status": "answered", "answer": "Test", "citations": [{"document_id": "SAN-MAN-001", "page": 99, "element_id": "fake_fig"}], "uncertainties": []}'
    )
    report_bad = validator.validate_response(bad_response, packet)
    assert report_bad.is_valid is False
    assert report_bad.invalid_citations == 1
    assert len(report_bad.issues) > 0
