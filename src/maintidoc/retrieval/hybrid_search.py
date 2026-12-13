"""Étape 2 : Recherche hybride texte + tableaux + OCR + image, fusion RRF, reranker multilingue et sélection des preuves."""
from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rank_bm25 import BM25Okapi

from maintidoc.models import (
    EvidencePacket,
    ModalityType,
    PageRRFResult,
    RetrievalCandidate,
    SearchFilter,
)
from maintidoc.storage.vector_store import MaintiDocVectorStore

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_image_path(image_path: str | None, document_id: str, element_id: str) -> Path | None:
    """Résout un chemin d'image extrait (Windows hôte <-> Linux Docker)."""
    if image_path:
        direct = Path(image_path)
        if direct.is_file():
            return direct
        normalized = image_path.replace("\\", "/")
        marker = "data/extracted/"
        if marker in normalized:
            rel = normalized.split(marker, 1)[1].lstrip("/")
            for base in (Path.cwd() / "data" / "extracted", _REPO_ROOT / "data" / "extracted"):
                cand = base / rel
                if cand.is_file():
                    return cand
    for base in (Path.cwd() / "data" / "extracted", _REPO_ROOT / "data" / "extracted"):
        cand = base / document_id / "images" / f"{element_id}.png"
        if cand.is_file():
            return cand
    return None

# Dictionnaire léger d'expansion FR -> EN pour la branche visuelle CLIP ViT-B/32
_FR_TO_EN_VISUAL_TERMS: dict[str, str] = {
    "voyant": "LED indicator light",
    "orange": "orange amber warning",
    "ambre": "amber orange fault",
    "rouge": "red critical alarm LED",
    "vert": "green OK status LED",
    "clignotant": "blinking flashing",
    "panneau": "front panel bezel",
    "façade": "front panel enclosure view",
    "arrière": "rear panel ports view",
    "alimentation": "power supply unit PSU PCM",
    "ventilateur": "cooling fan module",
    "contrôleur": "storage controller module",
    "disque": "disk drive carrier bay",
    "câblage": "cabling topology diagram",
    "fabric": "redundant SAN Fibre Channel fabric switch",
    "escalade": "troubleshooting escalation workflow flowchart",
    "procédure": "maintenance procedure diagram",
    "température": "over-temperature thermal sensor alarm",
    "baie": "SAN storage array enclosure",
    "schéma": "technical schematic diagram",
}


def auto_translate_visual_query(question_fr: str, custom_visual_query: str = "") -> str:
    """Construit ou enrichit une requête visuelle anglaise adaptée à CLIP à partir d'une question en français."""
    if custom_visual_query and custom_visual_query.strip():
        return custom_visual_query.strip()
    lower = question_fr.lower()
    matched_en: list[str] = ["SAN storage array hardware diagram"]
    for fr_term, en_expansion in _FR_TO_EN_VISUAL_TERMS.items():
        if fr_term in lower:
            matched_en.append(en_expansion)
    # Conserver aussi les identifiants techniques (ex: MSA, 2040, MD3800f, FIG-01, PSU)
    tech_tokens = re.findall(r"\b(?:[A-Z]{2,}[-\d]*|\d{3,4}[a-zA-Z]?)\b", question_fr)
    if tech_tokens:
        matched_en.append(" ".join(tech_tokens))
    return " ".join(matched_en)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenisation multilingue préservant les codes techniques (ex: fig-01, psu-a, p02, bge-m3)."""
    return re.findall(r"[a-z0-9àâäéèêëîïôöùûüç]+(?:-[a-z0-9]+)*", text.lower())


class MultilingualReranker:
    """Reranker Cross-Encoder multilingue pour reclasser textes, tableaux et descriptions OCR."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        device: str = "cpu",
        enabled: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.enabled = enabled
        self._cross_encoder: Any = None
        self._load_failed = False

    @property
    def cross_encoder(self) -> Any:
        if not self.enabled or self._load_failed:
            return None
        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder

                logger.info("Chargement du reranker multilingue : %s (%s)", self.model_name, self.device)
                self._cross_encoder = CrossEncoder(self.model_name, device=self.device)
            except Exception as exc:
                logger.warning("Impossible de charger CrossEncoder %s (%s) — repli analytique.", self.model_name, exc)
                self._load_failed = True
                self._cross_encoder = None
        return self._cross_encoder

    @staticmethod
    def _sigmoid(x: float) -> float:
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x)))))

    def score_pairs(self, query: str, candidates: list[RetrievalCandidate]) -> list[float]:
        """Calcule un score de pertinence normalisé [0, 1] pour chaque couple (question, candidat)."""
        if not candidates:
            return []
        encoder = self.cross_encoder
        if encoder is not None:
            pairs = []
            for c in candidates:
                doc_repr = (
                    f"[{c.document_id} | page {c.page} | {c.modality} | {c.section_title}]\n"
                    f"{c.text[:1600]}"
                )
                if c.ocr_text and c.ocr_text not in c.text:
                    doc_repr += f"\n[OCR: {c.ocr_text[:600]}]"
                pairs.append((query, doc_repr))
            raw_scores = encoder.predict(pairs, show_progress_bar=False)
            return [self._sigmoid(float(s)) for s in np.asarray(raw_scores, dtype=np.float32)]

        # Repli déterministe si hors-ligne ou désactivé : recouvrement lexical + densité RRF
        q_tokens = set(tokenize_for_bm25(query))
        scores: list[float] = []
        for c in candidates:
            c_tokens = set(tokenize_for_bm25(f"{c.section_title} {c.text} {c.ocr_text}"))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            scores.append(float(0.65 * overlap + 0.35 * min(1.0, c.rrf_score * 30.0)))
        return scores


class HybridMultimodalRetriever:
    """Pipeline complet Étape 2 : Recherche Hybride (Dense + BM25 + CLIP) -> RRF -> Reranker -> Paquet de preuves."""

    def __init__(
        self,
        vector_store: MaintiDocVectorStore,
        reranker: MultilingualReranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.reranker = reranker or MultilingualReranker()
        self.rrf_k = rrf_k

    def _lexical_bm25_search(
        self,
        query: str,
        search_filter: SearchFilter | None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Recherche lexicale BM25 sur les textes, tableaux et descriptions OCR autorisés."""
        records = self.vector_store.scroll_authorized_textual_payloads(search_filter=search_filter)
        if not records:
            return []
        tokenized_corpus: list[list[str]] = []
        for rec in records:
            payload = rec["payload"]
            content = payload.get("searchable_text") or (
                f"{payload.get('section_title', '')} {payload.get('text', '')} {payload.get('ocr_text', '')}"
            )
            tokens = tokenize_for_bm25(content)
            tokenized_corpus.append(tokens if tokens else ["_empty_"])

        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        bm25 = BM25Okapi(tokenized_corpus)
        scores = np.asarray(bm25.get_scores(q_tokens), dtype=np.float32)
        order = np.argsort(-scores)[:top_k]

        hits: list[dict[str, Any]] = []
        rank = 1
        for idx in order:
            sc = float(scores[int(idx)])
            if sc <= 0.0:
                continue
            rec = records[int(idx)]
            hits.append(
                {
                    "point_id": rec["point_id"],
                    "rank": rank,
                    "score": sc,
                    "payload": rec["payload"],
                }
            )
            rank += 1
        return hits

    def fuse_candidates_rrf(
        self,
        dense_hits: list[dict[str, Any]],
        lexical_hits: list[dict[str, Any]],
        visual_hits: list[dict[str, Any]],
        dense_weight: float = 1.0,
        lexical_weight: float = 0.85,
        visual_weight: float = 0.95,
    ) -> list[RetrievalCandidate]:
        """Fusionne par Reciprocal Rank Fusion (RRF) les candidats des 3 branches (Dense, BM25, CLIP)."""
        by_key: dict[str, RetrievalCandidate] = {}

        def _get_or_create(hit: dict[str, Any]) -> RetrievalCandidate:
            p = hit["payload"]
            doc_id = str(p.get("document_id", "UNKNOWN"))
            el_id = str(p.get("element_id", "unknown"))
            key = f"{doc_id}::{el_id}"
            if key not in by_key:
                by_key[key] = RetrievalCandidate(
                    point_id=str(hit["point_id"]),
                    element_id=el_id,
                    document_id=doc_id,
                    document_version=str(p.get("document_version", "v1.0")),
                    page=int(p.get("page", 1)),
                    modality=str(p.get("modality", ModalityType.TEXT.value)),
                    equipment_type=str(p.get("equipment_type", "")),
                    allowed_groups=list(p.get("allowed_groups", [])),
                    section_title=str(p.get("section_title", "")),
                    text=str(p.get("text", "")),
                    ocr_text=str(p.get("ocr_text", "")),
                    figure_id=p.get("figure_id"),
                    image_path=p.get("image_path"),
                )
            return by_key[key]

        for h in dense_hits:
            cand = _get_or_create(h)
            cand.dense_rank = int(h["rank"])
            cand.dense_score = float(h["score"])
            cand.rrf_score += dense_weight / (self.rrf_k + cand.dense_rank)
            if "dense_bge_m3" not in cand.branches:
                cand.branches.append("dense_bge_m3")

        for h in lexical_hits:
            cand = _get_or_create(h)
            cand.lexical_rank = int(h["rank"])
            cand.lexical_score = float(h["score"])
            cand.rrf_score += lexical_weight / (self.rrf_k + cand.lexical_rank)
            if "lexical_bm25" not in cand.branches:
                cand.branches.append("lexical_bm25")

        for h in visual_hits:
            cand = _get_or_create(h)
            cand.visual_rank = int(h["rank"])
            cand.visual_score = float(h["score"])
            cand.rrf_score += visual_weight / (self.rrf_k + cand.visual_rank)
            if "visual_clip" not in cand.branches:
                cand.branches.append("visual_clip")

        ordered = sorted(
            by_key.values(),
            key=lambda c: (-c.rrf_score, c.document_id, c.page, c.element_id),
        )
        for idx, cand in enumerate(ordered, 1):
            cand.rrf_rank = idx
            cand.final_score = cand.rrf_score
            cand.final_rank = idx
        return ordered

    def compute_page_rrf(self, candidates: list[RetrievalCandidate]) -> list[PageRRFResult]:
        """Calcule le classement RRF + Reranker au niveau des pages `(document_id, page)`."""
        page_rrf: dict[tuple[str, int], float] = defaultdict(float)
        page_best_rerank: dict[tuple[str, int], float] = {}
        page_branches: dict[tuple[str, int], set[str]] = defaultdict(set)
        page_elements: dict[tuple[str, int], list[str]] = defaultdict(list)

        # Pour chaque branche, prendre le meilleur rang sur la page (évite de sur-pondérer une page très découpée)
        for branch_name, rank_attr in (
            ("dense_bge_m3", "dense_rank"),
            ("lexical_bm25", "lexical_rank"),
            ("visual_clip", "visual_rank"),
        ):
            best_rank_per_page: dict[tuple[str, int], int] = {}
            for c in candidates:
                r = getattr(c, rank_attr)
                if r is not None:
                    key = (c.document_id, c.page)
                    best_rank_per_page[key] = min(r, best_rank_per_page.get(key, 10**9))
                    page_branches[key].add(branch_name)
            for key, r in best_rank_per_page.items():
                page_rrf[key] += 1.0 / (self.rrf_k + r)

        for c in candidates:
            key = (c.document_id, c.page)
            if c.element_id not in page_elements[key]:
                page_elements[key].append(c.element_id)
            if c.rerank_score is not None:
                page_best_rerank[key] = max(c.rerank_score, page_best_rerank.get(key, 0.0))

        results: list[PageRRFResult] = []
        for (doc_id, page_num), rrf_val in page_rrf.items():
            best_rr = page_best_rerank.get((doc_id, page_num))
            # Score combiné : 45% RRF normalisé + 55% meilleur score reranker de la page
            norm_rrf = min(1.0, rrf_val * (self.rrf_k / 2.0))
            combined = (0.45 * norm_rrf + 0.55 * best_rr) if best_rr is not None else norm_rrf
            results.append(
                PageRRFResult(
                    document_id=doc_id,
                    page=page_num,
                    rrf_score=round(rrf_val, 6),
                    max_rerank_score=round(best_rr, 4) if best_rr is not None else None,
                    combined_score=round(combined, 5),
                    contributing_branches=sorted(page_branches[(doc_id, page_num)]),
                    element_ids=page_elements[(doc_id, page_num)],
                )
            )
        results.sort(key=lambda p: (-p.combined_score, -p.rrf_score, p.document_id, p.page))
        return results

    def search_and_select_evidence(
        self,
        question: str,
        visual_query: str = "",
        query_image: Image.Image | None = None,
        search_filter: SearchFilter | None = None,
        top_k_dense: int = 10,
        top_k_lexical: int = 10,
        top_k_visual: int = 6,
        use_reranker: bool = True,
        top_pages: int = 4,
        max_elements: int = 8,
        max_images: int = 2,
        max_chars: int = 8500,
    ) -> EvidencePacket:
        """Exécute la recherche hybride complète, le reranking multilingue et la sélection bornée des preuves."""
        active_filter = search_filter or SearchFilter()
        effective_visual_query = auto_translate_visual_query(question, visual_query)

        # 1. Récupération multi-branches filtrée par permissions (RBAC) et équipement
        dense_hits = self.vector_store.query_textual(
            query=question, top_k=top_k_dense, search_filter=active_filter
        )
        lexical_hits = self._lexical_bm25_search(
            query=question, search_filter=active_filter, top_k=top_k_lexical
        )
        visual_hits = self.vector_store.query_visual(
            visual_query=effective_visual_query,
            query_image=query_image,
            top_k=top_k_visual,
            search_filter=active_filter,
        )

        # 2. Fusion RRF des candidats
        candidates = self.fuse_candidates_rrf(dense_hits, lexical_hits, visual_hits)

        # 3. Reranking multilingue sur les candidats (textes, tableaux et descriptions OCR des figures)
        if use_reranker and candidates:
            rerank_scores = self.reranker.score_pairs(question, candidates)
            for cand, r_score in zip(candidates, rerank_scores):
                cand.rerank_score = round(float(r_score), 4)
                # Combinaison hybride : score reranker + bonus RRF multimodal (préserve l'apport visuel CLIP)
                norm_rrf = min(1.0, cand.rrf_score * (self.rrf_k / 2.0))
                cand.final_score = round(0.70 * cand.rerank_score + 0.30 * norm_rrf, 5)
            candidates.sort(key=lambda c: (-c.final_score, -c.rrf_score, c.rrf_rank))
            for rank_idx, cand in enumerate(candidates, 1):
                cand.final_rank = rank_idx

        # 4. Classement au niveau des pages (RRF + Reranker)
        page_ranking = self.compute_page_rrf(candidates)
        retained_pages = {(p.document_id, p.page) for p in page_ranking[:top_pages]}

        # 5. Sélection intelligente et bornée du paquet de preuves (texte + tableaux + schémas associés)
        selected_elements: list[RetrievalCandidate] = []
        selected_images: list[RetrievalCandidate] = []
        used_chars = 0

        # Prioriser les candidats appartenant aux meilleures pages ou ayant un très fort score reranker
        for cand in candidates:
            in_top_page = (cand.document_id, cand.page) in retained_pages
            if not in_top_page and cand.final_rank > max_elements:
                continue

            if cand.modality in (ModalityType.SCHEMA.value, ModalityType.IMAGE.value):
                resolved_img = _resolve_image_path(cand.image_path, cand.document_id, cand.element_id)
                if len(selected_images) < max_images and resolved_img is not None:
                    img_cand = cand.model_copy(update={"image_path": str(resolved_img)})
                    selected_images.append(img_cand)
                    selected_elements.append(img_cand)
            else:
                if len(selected_elements) >= max_elements or used_chars >= max_chars:
                    continue
                excerpt_len = min(len(cand.text), 2600, max_chars - used_chars)
                if excerpt_len <= 0:
                    continue
                trimmed = cand.model_copy(update={"text": cand.text[:excerpt_len]})
                selected_elements.append(trimmed)
                used_chars += excerpt_len

        # Si aucune image n'a encore été retenue mais qu'un schéma existe sur l'une des pages retenues, l'ajouter
        if len(selected_images) < max_images and visual_hits:
            for cand in candidates:
                resolved_img = (
                    _resolve_image_path(cand.image_path, cand.document_id, cand.element_id)
                    if cand.modality in (ModalityType.SCHEMA.value, ModalityType.IMAGE.value)
                    else None
                )
                if (
                    cand.modality in (ModalityType.SCHEMA.value, ModalityType.IMAGE.value)
                    and all(s.element_id != cand.element_id or s.document_id != cand.document_id for s in selected_images)
                    and (cand.document_id, cand.page) in retained_pages
                    and resolved_img is not None
                ):
                    img_cand = cand.model_copy(update={"image_path": str(resolved_img)})
                    selected_images.append(img_cand)
                    if all(s.element_id != cand.element_id or s.document_id != cand.document_id for s in selected_elements):
                        selected_elements.append(img_cand)
                    if len(selected_images) >= max_images:
                        break

        # 6. Construction du dictionnaire déterministe des citations autorisées
        allowed_citations: dict[str, dict[str, Any]] = {}
        for el in selected_elements:
            ref = el.citation_ref
            allowed_citations[ref] = {
                "document_id": el.document_id,
                "document_version": el.document_version,
                "page": el.page,
                "element_id": el.element_id,
                "modality": el.modality,
                "figure_id": el.figure_id,
                "equipment_type": el.equipment_type,
                "allowed_groups": el.allowed_groups,
                "text": el.text,
                "ocr_text": el.ocr_text,
                "image_path": el.image_path,
                "rrf_rank": el.rrf_rank,
                "final_rank": el.final_rank,
                "rerank_score": el.rerank_score,
            }

        metrics = {
            "dense_hits_count": len(dense_hits),
            "lexical_hits_count": len(lexical_hits),
            "visual_hits_count": len(visual_hits),
            "total_fused_candidates": len(candidates),
            "reranker_enabled": use_reranker,
            "reranker_model": self.reranker.model_name if use_reranker else None,
            "retained_pages_count": len(retained_pages),
            "selected_elements_count": len(selected_elements),
            "selected_images_count": len(selected_images),
            "context_chars_used": used_chars,
            "all_candidates": [c.model_dump() for c in candidates[:15]],
        }

        return EvidencePacket(
            query=question,
            visual_query=effective_visual_query,
            applied_filters=active_filter,
            selected_elements=selected_elements,
            selected_images=selected_images,
            page_ranking=page_ranking[:top_pages],
            allowed_citations=allowed_citations,
            context_chars_used=used_chars,
            retrieval_metrics=metrics,
        )
