"""Extraction multimodale PyMuPDF + Tableaux structurés + OCR local (Étapes 1 & 2)."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf
from PIL import Image

from maintidoc.models import (
    DocumentManifest,
    EquipmentFamily,
    ExtractedElement,
    ModalityType,
)

logger = logging.getLogger(__name__)


def compute_sha256(data: bytes) -> str:
    """Calcule l'empreinte SHA-256 hexadécimale."""
    return hashlib.sha256(data).hexdigest()


class LocalOCREngine:
    """Moteur OCR local basé sur RapidOCR (ONNX Runtime CPU) avec repli gracieux."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._engine: Any = None
        self._initialized = False

    def _ensure_engine(self) -> Any:
        if not self.enabled:
            return None
        if not self._initialized:
            self._initialized = True
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._engine = RapidOCR()
            except Exception as exc:
                logger.warning("RapidOCR non disponible (%s) — repli sans OCR moteur.", exc)
                self._engine = None
        return self._engine

    def extract_text_from_image_bytes(self, image_bytes: bytes, min_score: float = 0.5) -> str:
        """Extrait le texte présent dans un schéma ou une page scannée via OCR local."""
        engine = self._ensure_engine()
        if engine is None:
            return ""
        try:
            result, _ = engine(image_bytes)
            if not result:
                return ""
            lines: list[str] = []
            for item in result:
                # RapidOCR format: [bbox, text, confidence]
                if len(item) >= 3:
                    txt = str(item[1]).strip()
                    conf = float(item[2])
                    if txt and conf >= min_score:
                        lines.append(txt)
            return " | ".join(lines)
        except Exception as exc:
            logger.debug("Erreur OCR sur image : %s", exc)
            return ""


class MultimodalPDFExtractor:
    """Extracteur PDF industriel conservant provenance, tableaux, schémas et OCR."""

    def __init__(
        self,
        output_dir: Path | str = "data/extracted",
        enable_ocr: bool = True,
        chunk_size: int = 1400,
        chunk_overlap: int = 200,
        min_image_width: int = 115,
        min_image_height: int = 80,
        render_vector_diagrams: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ocr = LocalOCREngine(enabled=enable_ocr)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_image_width = min_image_width
        self.min_image_height = min_image_height
        self.render_vector_diagrams = render_vector_diagrams

    @staticmethod
    def _detect_section_title(page_text: str, page_num: int) -> str:
        """Extrait un titre probable en tête de page pour enrichir le contexte."""
        for line in page_text.splitlines()[:8]:
            clean = re.sub(r"\s+", " ", line).strip()
            if 4 <= len(clean) <= 110 and not clean.isdigit():
                return clean
        return f"Page {page_num}"

    @staticmethod
    def _detect_figure_captions(page_text: str, page_num: int) -> list[str]:
        """Repère les mentions de figures (ex: FIG-01, Figure 12, Schéma 2) sur la page."""
        pattern = re.compile(
            r"((?:FIG-\d+|Figure\s+\d+(?:[.-]\d+)?|Sch[ée]ma\s+\d+)[^\n]{0,110})",
            re.IGNORECASE,
        )
        matches = [re.sub(r"\s+", " ", m.group(1)).strip() for m in pattern.finditer(page_text)]
        seen: list[str] = []
        for m in matches:
            if m not in seen:
                seen.append(m)
        return seen

    def _chunk_page_text(self, text: str) -> list[str]:
        """Découpe un texte long en passages cohérents avec recouvrement."""
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]
        chunks: list[str] = []
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        current = ""
        for para in paragraphs:
            if len(current) + len(para) + 2 <= self.chunk_size:
                current = f"{current}\n\n{para}".strip() if current else para
            else:
                if current:
                    chunks.append(current)
                if len(para) <= self.chunk_size:
                    tail = current[-self.chunk_overlap :] if current and self.chunk_overlap > 0 else ""
                    current = f"{tail}\n{para}".strip() if tail else para
                else:
                    # Découpage par fenêtre glissante si un paragraphe dépasse chunk_size
                    step = max(200, self.chunk_size - self.chunk_overlap)
                    for idx in range(0, len(para), step):
                        sub = para[idx : idx + self.chunk_size].strip()
                        if sub:
                            chunks.append(sub)
                    current = ""
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _clean_and_format_table(
        raw_rows: list[list[Any]],
        page_num: int,
        section_title: str,
    ) -> tuple[list[list[str]], str]:
        """Nettoie les cellules fusionnées/vides et produit une représentation Markdown + analytique."""
        if not raw_rows:
            return [], ""
        width = max(len(r or []) for r in raw_rows)
        if width == 0:
            return [], ""
        cleaned_rows: list[list[str]] = []
        for row in raw_rows:
            norm = [re.sub(r"\s+", " ", str(c or "")).strip() for c in (row or [])]
            norm.extend([""] * (width - len(norm)))
            if any(norm):
                cleaned_rows.append(norm)
        if not cleaned_rows:
            return [], ""

        # Utiliser la première ligne comme en-tête si elle est informative, sinon col_1..col_N
        first_row = cleaned_rows[0]
        if sum(1 for c in first_row if c) >= max(1, width // 2) and len(cleaned_rows) > 1:
            headers = [
                f"{c} ({idx + 1})" if first_row.count(c) > 1 and c else (c or f"col_{idx + 1}")
                for idx, c in enumerate(first_row)
            ]
            data_rows = cleaned_rows[1:]
        else:
            headers = [f"col_{idx + 1}" for idx in range(width)]
            data_rows = cleaned_rows

        df = pd.DataFrame(data_rows if data_rows else cleaned_rows, columns=headers)
        md_table = df.to_markdown(index=False)

        # Résumé linéaire par ligne pour renforcer la recherche BM25 et le reranker
        row_descriptions: list[str] = []
        for r in data_rows[:25]:
            pairs = [f"{headers[i]}: {r[i]}" for i in range(width) if r[i]]
            if pairs:
                row_descriptions.append(" ; ".join(pairs))

        full_text = (
            f"[Tableau Page {page_num} — {section_title}]\n"
            f"{md_table}\n\n"
            + ("\n".join(f"- {line}" for line in row_descriptions) if row_descriptions else "")
        ).strip()
        return cleaned_rows, full_text

    def extract_pdf(
        self,
        pdf_source: Path | str | bytes,
        document_id: str,
        title: str | None = None,
        version: str = "v1.0",
        equipment_type: str = EquipmentFamily.HPE_MSA.value,
        allowed_groups: list[str] | None = None,
        language: str = "fr",
        source_url: str = "",
        max_pages: int | None = None,
        ocr_on_images: bool = True,
    ) -> tuple[DocumentManifest, list[ExtractedElement]]:
        """Extrait textes, tableaux, schémas/images et OCR d'un manuel PDF avec traçabilité."""
        if isinstance(pdf_source, (str, Path)):
            pdf_path = Path(pdf_source)
            pdf_bytes = pdf_path.read_bytes()
            source_filename = pdf_path.name
            doc_title = title or pdf_path.stem.replace("_", " ")
        else:
            pdf_bytes = pdf_source
            source_filename = f"{document_id}.pdf"
            doc_title = title or document_id

        doc_sha = compute_sha256(pdf_bytes)
        groups = allowed_groups or ["tech_n1", "tech_n2", "supervisor", "admin"]

        doc_out = self.output_dir / document_id
        for sub in ("images", "tables", "page_texts"):
            (doc_out / sub).mkdir(parents=True, exist_ok=True)

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        total_pages = len(doc) if max_pages is None else min(len(doc), max_pages)

        elements: list[ExtractedElement] = []
        num_texts = 0
        num_tables = 0
        num_images = 0
        num_ocr = 0
        seen_image_hashes: set[str] = set()

        for page_idx in range(total_pages):
            page = doc[page_idx]
            page_num = page_idx + 1
            raw_text = page.get_text("text", sort=True).strip()
            section_title = self._detect_section_title(raw_text, page_num)
            captions = self._detect_figure_captions(raw_text, page_num)

            # Sauvegarde du texte brut de la page
            (doc_out / "page_texts" / f"page_{page_num:03d}.txt").write_text(
                raw_text, encoding="utf-8"
            )

            # 1. Passages textuels (chunking avec recouvrement)
            chunks = self._chunk_page_text(raw_text)
            for c_idx, chunk in enumerate(chunks, 1):
                eid = (
                    f"p{page_num:02d}_text"
                    if len(chunks) == 1
                    else f"p{page_num:02d}_text_{c_idx:02d}"
                )
                elements.append(
                    ExtractedElement(
                        element_id=eid,
                        document_id=document_id,
                        document_version=version,
                        document_sha256=doc_sha,
                        page=page_num,
                        modality=ModalityType.TEXT,
                        equipment_type=equipment_type,
                        allowed_groups=groups,
                        section_title=section_title,
                        text=chunk,
                    )
                )
                num_texts += 1

            # 2. OCR de page complète si la page est scannée ou quasi dépourvue de texte
            if len(raw_text) < 50 and self.ocr.enabled:
                pix = page.get_pixmap(dpi=150)
                png_bytes = pix.tobytes("png")
                ocr_page_text = self.ocr.extract_text_from_image_bytes(png_bytes)
                if ocr_page_text:
                    eid = f"p{page_num:02d}_ocr_page"
                    elements.append(
                        ExtractedElement(
                            element_id=eid,
                            document_id=document_id,
                            document_version=version,
                            document_sha256=doc_sha,
                            page=page_num,
                            modality=ModalityType.OCR_PAGE,
                            equipment_type=equipment_type,
                            allowed_groups=groups,
                            section_title=section_title,
                            text=f"[Page scannée OCR {page_num}] {ocr_page_text}",
                            ocr_text=ocr_page_text,
                        )
                    )
                    num_ocr += 1

            # 3. Extraction et structuration des tableaux
            try:
                found_tables = page.find_tables()
                for t_idx, table in enumerate(found_tables.tables, 1):
                    raw_rows = table.extract()
                    cleaned_rows, table_text = self._clean_and_format_table(
                        raw_rows, page_num, section_title
                    )
                    if not cleaned_rows or not table_text:
                        continue
                    eid = f"p{page_num:02d}_table_{t_idx:02d}"
                    pd.DataFrame(cleaned_rows).to_csv(
                        doc_out / "tables" / f"{eid}.csv", index=False
                    )
                    (doc_out / "tables" / f"{eid}.md").write_text(
                        table_text, encoding="utf-8"
                    )
                    elements.append(
                        ExtractedElement(
                            element_id=eid,
                            document_id=document_id,
                            document_version=version,
                            document_sha256=doc_sha,
                            page=page_num,
                            modality=ModalityType.TABLE,
                            equipment_type=equipment_type,
                            allowed_groups=groups,
                            section_title=section_title,
                            text=table_text,
                            bbox=[float(x) for x in table.bbox],
                            rows=cleaned_rows,
                        )
                    )
                    num_tables += 1
            except Exception as exc:
                logger.debug("Table detector ignoré p.%d : %s", page_num, exc)

            # 4. Extraction des schémas et figures intégrés + OCR sur les images
            page_extracted_images = 0
            seen_xrefs: set[int] = set()
            for img_idx, img_info in enumerate(page.get_images(full=True), 1):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    payload = doc.extract_image(xref)
                    if not payload or "image" not in payload:
                        continue
                    pil_img = Image.open(io.BytesIO(payload["image"])).convert("RGB")
                    if pil_img.width < self.min_image_width or pil_img.height < self.min_image_height:
                        continue
                    # Écarter les bannières extrêmement fines ou décoratives
                    aspect = pil_img.width / max(1, pil_img.height)
                    if aspect > 9.0 or aspect < 0.11:
                        continue

                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    png_bytes = buf.getvalue()
                    img_sha = compute_sha256(png_bytes)

                    # Éviter d'indexer 20 fois le même petit logo répété sur chaque page
                    if img_sha in seen_image_hashes and (pil_img.width < 260 and pil_img.height < 180):
                        continue
                    seen_image_hashes.add(img_sha)

                    eid = f"p{page_num:02d}_image_{img_idx:02d}"
                    img_path = doc_out / "images" / f"{eid}.png"
                    img_path.write_bytes(png_bytes)

                    # Attribution du figure_id (compatible avec le manuel SAN-MAN-001 et les manuels constructeurs)
                    if document_id == "SAN-MAN-001" and 2 <= page_num <= 6:
                        modality = ModalityType.SCHEMA
                        figure_id = f"FIG-{page_num - 1:02d}"
                    elif captions:
                        modality = ModalityType.SCHEMA
                        figure_id = captions[min(page_extracted_images, len(captions) - 1)].split(":")[0][:32]
                    else:
                        modality = ModalityType.SCHEMA if (pil_img.width >= 220 and page_num > 1) else ModalityType.IMAGE
                        figure_id = f"FIG-P{page_num:02d}-{img_idx:02d}"

                    ocr_txt = ""
                    if ocr_on_images and self.ocr.enabled:
                        ocr_txt = self.ocr.extract_text_from_image_bytes(png_bytes)
                        if ocr_txt:
                            num_ocr += 1

                    caption_context = " ; ".join(captions) if captions else section_title
                    desc_text = (
                        f"[Schéma/Figure {figure_id} — Page {page_num} — {caption_context}] "
                        f"Dimensions {pil_img.width}x{pil_img.height}px."
                    )
                    if ocr_txt:
                        desc_text += f"\nLabels/Texte OCR détectés dans la figure : {ocr_txt}"

                    rects = [list(r) for r in page.get_image_rects(xref)]
                    bbox = [float(x) for x in rects[0]] if rects else []

                    elements.append(
                        ExtractedElement(
                            element_id=eid,
                            document_id=document_id,
                            document_version=version,
                            document_sha256=doc_sha,
                            page=page_num,
                            modality=modality,
                            equipment_type=equipment_type,
                            allowed_groups=groups,
                            section_title=section_title,
                            text=desc_text,
                            ocr_text=ocr_txt,
                            figure_id=figure_id,
                            image_path=str(img_path),
                            image_sha256=img_sha,
                            bbox=bbox,
                            width=pil_img.width,
                            height=pil_img.height,
                        )
                    )
                    num_images += 1
                    page_extracted_images += 1
                except Exception as exc:
                    logger.debug("Image ignorée p.%d xref=%d : %s", page_num, xref, exc)

            # 5. Si la page mentionne une Figure/Schéma et contient des tracés vectoriels sans image bitmap
            if (
                self.render_vector_diagrams
                and page_extracted_images == 0
                and captions
                and len(page.get_drawings()) >= 20
            ):
                try:
                    pix = page.get_pixmap(dpi=140)
                    png_bytes = pix.tobytes("png")
                    img_sha = compute_sha256(png_bytes)
                    eid = f"p{page_num:02d}_vecschema_01"
                    img_path = doc_out / "images" / f"{eid}.png"
                    img_path.write_bytes(png_bytes)
                    figure_id = captions[0].split(":")[0][:32]
                    ocr_txt = (
                        self.ocr.extract_text_from_image_bytes(png_bytes)
                        if (ocr_on_images and self.ocr.enabled)
                        else ""
                    )
                    if ocr_txt:
                        num_ocr += 1
                    caption_context = " ; ".join(captions)
                    desc_text = (
                        f"[Schéma vectoriel {figure_id} — Page {page_num} — {caption_context}] "
                        f"Rendu complet de la page contenant le schéma vectoriel."
                    )
                    if ocr_txt:
                        desc_text += f"\nLabels OCR : {ocr_txt}"

                    elements.append(
                        ExtractedElement(
                            element_id=eid,
                            document_id=document_id,
                            document_version=version,
                            document_sha256=doc_sha,
                            page=page_num,
                            modality=ModalityType.SCHEMA,
                            equipment_type=equipment_type,
                            allowed_groups=groups,
                            section_title=section_title,
                            text=desc_text,
                            ocr_text=ocr_txt,
                            figure_id=figure_id,
                            image_path=str(img_path),
                            image_sha256=img_sha,
                            width=pix.width,
                            height=pix.height,
                        )
                    )
                    num_images += 1
                except Exception as exc:
                    logger.debug("Rendu vectoriel ignoré p.%d : %s", page_num, exc)

        doc.close()

        manifest = DocumentManifest(
            document_id=document_id,
            title=doc_title,
            version=version,
            sha256=doc_sha,
            equipment_type=equipment_type,
            allowed_groups=groups,
            language=language,
            page_count=total_pages,
            num_texts=num_texts,
            num_tables=num_tables,
            num_images=num_images,
            num_ocr_elements=num_ocr,
            source_filename=source_filename,
            source_url=source_url,
        )

        # Sauvegarde JSON locale des artefacts extraits pour inspection et reproductibilité
        (doc_out / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        (doc_out / "elements.json").write_text(
            json.dumps([e.model_dump() for e in elements], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest, elements
