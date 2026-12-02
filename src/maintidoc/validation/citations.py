"""Étape 2 : Validation déterministe et d'ancrage des citations + Génération structurée Pydantic."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import yaml

from maintidoc.models import (
    CitationCheckDetail,
    CitationReference,
    CitationValidationReport,
    EvidencePacket,
    MaintiDocResponse,
)
from maintidoc.retrieval.hybrid_search import tokenize_for_bm25

logger = logging.getLogger(__name__)


def _normalize_citation_item(item: Any, default_doc_id: str = "SAN-MAN-001") -> CitationReference | None:
    """Convertit une citation brute (dict ou chaîne `doc:pXX:elem`) en `CitationReference`."""
    if isinstance(item, CitationReference):
        return item
    if isinstance(item, dict):
        doc_id = str(item.get("document_id") or item.get("doc_id") or default_doc_id)
        elem_id = str(item.get("element_id") or item.get("id") or "")
        page_raw = item.get("page", 1)
        try:
            page_num = int(str(page_raw).lstrip("pP"))
        except ValueError:
            page_num = 1
        if elem_id:
            return CitationReference(document_id=doc_id, page=max(1, page_num), element_id=elem_id)
        return None
    if isinstance(item, str):
        # Format `DOC_ID:p02:p02_table_01`
        m = re.match(r"^([^:]+):p?(\d+):(.+)$", item.strip(), flags=re.IGNORECASE)
        if m:
            return CitationReference(
                document_id=m.group(1).strip(),
                page=max(1, int(m.group(2))),
                element_id=m.group(3).strip(),
            )
    return None


def parse_maintidoc_json(raw_text: str, default_doc_id: str = "SAN-MAN-001") -> MaintiDocResponse:
    """Extrait, normalise et valide un objet JSON en `MaintiDocResponse` Pydantic."""
    cleaned = (raw_text or "").strip()
    # Supprimer d'éventuelles balises <think>...</think> ou blocs markdown ```json
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    # Si du texte entoure l'objet JSON, extraire du premier '{' au dernier '}'
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("La sortie du modèle doit être un objet JSON.")

    raw_citations = data.get("citations", [])
    norm_citations: list[CitationReference] = []
    if isinstance(raw_citations, list):
        for c in raw_citations:
            norm = _normalize_citation_item(c, default_doc_id=default_doc_id)
            if norm is not None:
                norm_citations.append(norm)

    status = data.get("status", "answered")
    if status not in ("answered", "needs_clarification", "insufficient_evidence"):
        status = "needs_clarification"

    return MaintiDocResponse(
        status=status,
        answer=str(data.get("answer", "")).strip(),
        citations=norm_citations,
        uncertainties=[str(u) for u in (data.get("uncertainties") or []) if u],
        clarification_question=(
            str(data["clarification_question"]).strip()
            if data.get("clarification_question")
            else None
        ),
        proposed_action=data.get("proposed_action") if isinstance(data.get("proposed_action"), dict) else None,
    )


class CitationValidator:
    """Validateur déterministe et d'ancrage lexical des citations (Étape 2)."""

    def __init__(self, min_lexical_overlap: float = 0.12) -> None:
        self.min_lexical_overlap = min_lexical_overlap

    @staticmethod
    def _compute_lexical_support(answer_text: str, evidence_text: str) -> float:
        """Mesure la proportion de termes significatifs de la preuve repris ou soutenus dans la réponse."""
        ans_tokens = {t for t in tokenize_for_bm25(answer_text) if len(t) >= 3}
        ev_tokens = {t for t in tokenize_for_bm25(evidence_text) if len(t) >= 3}
        if not ans_tokens or not ev_tokens:
            return 0.0
        shared = ans_tokens & ev_tokens
        denom = min(len(ans_tokens), len(ev_tokens))
        return round(len(shared) / max(1, denom), 4)

    def validate_response(
        self,
        response: MaintiDocResponse,
        evidence_packet: EvidencePacket,
    ) -> CitationValidationReport:
        """Vérifie chaque citation par rapport au paquet de preuves réellement récupéré et aux droits RBAC."""
        allowed = evidence_packet.allowed_citations
        user_groups = set(evidence_packet.applied_filters.user_groups)

        # Index secondaire par `(document_id, element_id)` pour diagnostiquer les erreurs de numéro de page
        by_doc_elem: dict[tuple[str, str], dict[str, Any]] = {}
        for meta in allowed.values():
            by_doc_elem[(meta["document_id"], meta["element_id"])] = meta

        issues: list[str] = []
        details: list[CitationCheckDetail] = []
        valid_count = 0
        overlaps: list[float] = []

        status_consistent = True
        if response.status == "answered" and not response.citations:
            status_consistent = False
            issues.append("Statut 'answered' sans aucune citation fournie.")
        if response.status == "needs_clarification" and not response.clarification_question:
            issues.append("Statut 'needs_clarification' sans `clarification_question` explicite.")

        for cit in response.citations:
            canonical = f"{cit.document_id}:p{cit.page:02d}:{cit.element_id}"
            exact_meta = allowed.get(canonical)
            fallback_meta = by_doc_elem.get((cit.document_id, cit.element_id))
            target_meta = exact_meta or fallback_meta

            exists = target_meta is not None
            page_matches = bool(target_meta and int(target_meta["page"]) == int(cit.page))
            doc_groups = set(target_meta.get("allowed_groups", [])) if target_meta else set()
            rbac_ok = bool(not user_groups or not doc_groups or (user_groups & doc_groups))

            overlap = 0.0
            if target_meta is not None:
                ev_content = f"{target_meta.get('text', '')} {target_meta.get('ocr_text', '')}"
                overlap = self._compute_lexical_support(response.answer, ev_content)
                overlaps.append(overlap)

            reasons: list[str] = []
            if not exists:
                reasons.append(f"Élément {canonical} absent du paquet de preuves récupéré.")
            elif not page_matches:
                reasons.append(
                    f"Page annoncée ({cit.page}) != page réelle de l'élément ({target_meta['page']})."
                )
            if exists and not rbac_ok:
                reasons.append(f"Accès RBAC refusé pour le document {cit.document_id}.")
            if (
                exists
                and page_matches
                and target_meta.get("modality") == "schema"
                and target_meta.get("image_path")
                and not Path(target_meta["image_path"]).is_file()
            ):
                reasons.append(f"Fichier image introuvable pour la figure {cit.element_id}.")

            item_valid = exists and page_matches and rbac_ok and not reasons
            if item_valid:
                valid_count += 1
            else:
                issues.extend(reasons)

            details.append(
                CitationCheckDetail(
                    citation=cit,
                    canonical_ref=canonical,
                    exists_in_evidence=exists,
                    page_matches=page_matches,
                    rbac_authorized=rbac_ok,
                    lexical_overlap=overlap,
                    is_valid=item_valid,
                    reason="OK — Preuve vérifiée" if item_valid else " ; ".join(reasons),
                )
            )

        mean_overlap = round(sum(overlaps) / len(overlaps), 4) if overlaps else 0.0
        invalid_count = len(response.citations) - valid_count
        overall_valid = status_consistent and invalid_count == 0 and (
            response.status != "answered" or valid_count > 0
        )

        return CitationValidationReport(
            is_valid=overall_valid,
            status_consistent=status_consistent,
            total_citations=len(response.citations),
            valid_citations=valid_count,
            invalid_citations=invalid_count,
            mean_grounding_overlap=mean_overlap,
            issues=issues,
            details=details,
        )


def format_evidence_for_prompt(packet: EvidencePacket) -> str:
    """Formate les éléments du paquet de preuves avec leurs identifiants exacts pour le VLM."""
    blocks: list[str] = []
    for el in packet.selected_elements:
        header = (
            f"[PREUVE document_id=\"{el.document_id}\" | page={el.page} | "
            f"element_id=\"{el.element_id}\" | modalité=\"{el.modality}\""
            + (f" | figure_id=\"{el.figure_id}\"" if el.figure_id else "")
            + (f" | score_rerank={el.rerank_score:.3f}" if el.rerank_score is not None else "")
            + "]"
        )
        body = el.text
        if el.ocr_text and el.ocr_text not in body:
            body += f"\n[Texte OCR détecté sur le schéma] : {el.ocr_text}"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def build_deterministic_fallback_response(packet: EvidencePacket) -> MaintiDocResponse:
    """Synthèse extractive déterministe basée sur les preuves lorsque le serveur Ollama est éteint."""
    if not packet.selected_elements:
        return MaintiDocResponse(
            status="insufficient_evidence",
            answer="Aucune preuve documentaire autorisée n'a été trouvée pour répondre à cette demande.",
            citations=[],
            uncertainties=["Aucun passage ni schéma pertinent dans le périmètre sélectionné."],
            clarification_question="Pouvez-vous préciser le modèle exact de la baie SAN (ex: HPE MSA 2040, Dell PowerVault MD3800f, SAN-LAB 2000) ?",
        )

    top_elements = packet.selected_elements[:3]
    citations: list[CitationReference] = []
    summary_parts: list[str] = []

    for el in top_elements:
        citations.append(
            CitationReference(
                document_id=el.document_id,
                page=el.page,
                element_id=el.element_id,
            )
        )
        snippet = re.sub(r"\s+", " ", el.text).strip()[:360]
        label = f"{el.document_id} (p.{el.page}, `{el.element_id}`)"
        summary_parts.append(f"- **{label}** : {snippet}…")

    answer_text = (
        "Synthèse documentaire extraite des preuves les mieux classées par le pipeline hybride (RRF + Reranker) :\n\n"
        + "\n".join(summary_parts)
    )
    return MaintiDocResponse(
        status="answered",
        answer=answer_text,
        citations=citations,
        uncertainties=[
            "Mode synthèse extractive locale (serveur VLM Ollama hors-ligne ou contourné) : vérifiez visuellement les schémas associés."
        ],
        clarification_question=None,
    )


def _normalize_ollama_host(raw_host: str | None) -> str:
    """Normalise OLLAMA_HOST pour un client HTTP (remplace l'adresse de bind 0.0.0.0 par 127.0.0.1)."""
    from urllib.parse import urlsplit

    host = (raw_host or "").strip()
    if not host:
        return "http://127.0.0.1:11434"
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"

    parts = urlsplit(host)
    hostname = parts.hostname or "127.0.0.1"
    if hostname in {"0.0.0.0", "::"}:
        hostname = "127.0.0.1"
    port = parts.port or (11434 if parts.scheme == "http" else None)
    netloc = f"{hostname}:{port}" if port else hostname
    return f"{parts.scheme}://{netloc}"


def generate_grounded_answer(
    packet: EvidencePacket,
    model_name: str | None = None,
    ollama_host: str | None = None,
    prompt_yaml_path: Path | str = "prompts/answer_v1.yaml",
    num_ctx: int = 8192,
    num_predict: int = 1200,
    fallback_on_error: bool = True,
) -> tuple[MaintiDocResponse, str]:
    """Appelle Ollama avec le paquet de preuves et valide la sortie avec `MaintiDocResponse`."""
    import os

    resolved_model = model_name or os.environ.get("OLLAMA_MODEL", "qwen3:8b")
    resolved_host = _normalize_ollama_host(ollama_host or os.environ.get("OLLAMA_HOST"))
    if not packet.selected_elements:
        resp = build_deterministic_fallback_response(packet)
        return resp, resp.model_dump_json(indent=2)

    system_prompt = (
        "Tu es MaintiDoc, assistant documentaire pour la maintenance SAN. "
        "Réponds en français uniquement d'après les preuves fournies sous forme d'un objet JSON conforme au schéma MaintiDocResponse."
    )
    prompt_path = Path(prompt_yaml_path)
    if prompt_path.is_file():
        loaded = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and loaded.get("system_prompt"):
            system_prompt = str(loaded["system_prompt"])

    allowed_list = [
        {
            "document_id": m["document_id"],
            "page": m["page"],
            "element_id": m["element_id"],
            "modality": m["modality"],
        }
        for m in packet.allowed_citations.values()
    ]
    evidence_str = format_evidence_for_prompt(packet)
    user_prompt = (
        f"QUESTION DU TECHNICIEN :\n{packet.query}\n\n"
        f"PREUVES DOCUMENTAIRES RÉCUPÉRÉES :\n{evidence_str}\n\n"
        f"CITATIONS AUTORISÉES (utilise exclusivement ces triplets document_id / page / element_id) :\n"
        f"{json.dumps(allowed_list, ensure_ascii=False, indent=2)}\n\n"
        "Réponds strictement avec un objet JSON contenant : "
        "`status` ('answered', 'needs_clarification', ou 'insufficient_evidence'), "
        "`answer` (en français), `citations` (liste d'objets {document_id, page, element_id}), "
        "`uncertainties` (liste de chaînes), `clarification_question` (chaîne ou null), `proposed_action` (null)."
    )

    image_bytes_list: list[bytes] = []
    for im_cand in packet.selected_images:
        if im_cand.image_path and Path(im_cand.image_path).is_file():
            image_bytes_list.append(Path(im_cand.image_path).read_bytes())

    try:
        from ollama import Client

        client = Client(host=resolved_host, timeout=180)
        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if image_bytes_list:
            user_msg["images"] = image_bytes_list

        schema = MaintiDocResponse.model_json_schema()
        try:
            result = client.chat(
                model=resolved_model,
                messages=[{"role": "system", "content": system_prompt}, user_msg],
                think=False,
                format=schema,
                options={"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict},
            )
        except Exception:
            # Certains modèles texte seuls (ex: qwen3:8b) refusent le champ `images`
            user_msg.pop("images", None)
            result = client.chat(
                model=resolved_model,
                messages=[{"role": "system", "content": system_prompt}, user_msg],
                think=False,
                format=schema,
                options={"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict},
            )

        raw_content = result.message.content or ""
        default_doc = packet.selected_elements[0].document_id
        parsed = parse_maintidoc_json(raw_content, default_doc_id=default_doc)
        return parsed, raw_content
    except Exception as exc:
        logger.warning("Appel Ollama (%s) non disponible ou échoué : %s", resolved_model, exc)
        if not fallback_on_error:
            raise
        fallback = build_deterministic_fallback_response(packet)
        return fallback, fallback.model_dump_json(indent=2)
