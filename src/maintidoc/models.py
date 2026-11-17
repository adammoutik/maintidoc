"""Modèles de données Pydantic v2 pour MaintiDoc (Étapes 1 & 2)."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ModalityType(str, Enum):
    """Modalités d'éléments extraits et indexés."""
    TEXT = "text"
    TABLE = "table"
    SCHEMA = "schema"
    IMAGE = "image"
    OCR_PAGE = "ocr_page"


class EquipmentFamily(str, Enum):
    """Familles d'équipements SAN couvertes par le corpus."""
    HPE_MSA = "HPE-MSA"
    DELL_POWERVAULT = "DELL-POWERVAULT"
    SAN_LAB = "SAN-LAB-2000"
    GENERIC_SAN = "GENERIC-SAN"


class DocumentManifest(BaseModel):
    """Métadonnées de provenance et de versionnement d'un manuel PDF (Étape 1)."""
    document_id: str = Field(..., description="Identifiant unique du document (ex: HPE-MSA-1050-UG)")
    title: str = Field(..., description="Titre lisible du manuel")
    version: str = Field(default="v1.0", description="Version du document dans le corpus")
    sha256: str = Field(..., description="Empreinte SHA-256 des octets du PDF")
    equipment_type: str = Field(default=EquipmentFamily.HPE_MSA.value, description="Famille d'équipement")
    allowed_groups: list[str] = Field(
        default_factory=lambda: ["tech_n1", "tech_n2", "supervisor", "admin"],
        description="Groupes RBAC autorisés à consulter ce manuel",
    )
    language: str = Field(default="en", description="Langue principale du manuel (fr / en)")
    page_count: int = Field(default=0, ge=0)
    num_texts: int = Field(default=0, ge=0)
    num_tables: int = Field(default=0, ge=0)
    num_images: int = Field(default=0, ge=0)
    num_ocr_elements: int = Field(default=0, ge=0)
    source_filename: str = Field(default="")
    source_url: str = Field(default="")
    ingested_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ExtractedElement(BaseModel):
    """Élément unitaire extrait d'un manuel (texte, tableau, schéma, image ou OCR)."""
    element_id: str = Field(..., description="Identifiant unique de l'élément dans le document (ex: p18_table_01)")
    document_id: str = Field(..., description="Identifiant du document parent")
    document_version: str = Field(default="v1.0", description="Version du document")
    document_sha256: str = Field(..., description="SHA-256 du document parent")
    page: int = Field(..., ge=1, description="Numéro de page (1-indexé)")
    modality: ModalityType = Field(..., description="Type de modalité (text, table, schema, image, ocr_page)")
    equipment_type: str = Field(default=EquipmentFamily.HPE_MSA.value)
    allowed_groups: list[str] = Field(
        default_factory=lambda: ["tech_n1", "tech_n2", "supervisor", "admin"]
    )
    section_title: str = Field(default="", description="Titre de section détecté sur la page")
    text: str = Field(default="", description="Contenu textuel ou représentation Markdown du tableau")
    ocr_text: str = Field(default="", description="Texte extrait par OCR local (pour les schémas, figures ou pages scannées)")
    figure_id: str | None = Field(default=None, description="Identifiant de figure (ex: FIG-01, Fig_p12_01)")
    image_path: str | None = Field(default=None, description="Chemin local vers l'image PNG/JPEG extraite")
    image_sha256: str | None = Field(default=None, description="SHA-256 des octets de l'image")
    bbox: list[float] = Field(default_factory=list, description="Boîte englobante [x0, y0, x1, y1]")
    rows: list[list[str]] = Field(default_factory=list, description="Lignes brutes si tableau")
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)

    @property
    def citation_ref(self) -> str:
        """Référence canonique `document_id:pXX:element_id`."""
        return f"{self.document_id}:p{self.page:02d}:{self.element_id}"

    @property
    def searchable_text(self) -> str:
        """Texte enrichi combinant contenu principal, titre de section et OCR pour indexation/reranking."""
        parts = []
        if self.section_title:
            parts.append(f"[Section: {self.section_title}]")
        if self.figure_id:
            parts.append(f"[Figure: {self.figure_id}]")
        if self.text:
            parts.append(self.text)
        if self.ocr_text:
            parts.append(f"[OCR: {self.ocr_text}]")
        return "\n".join(parts).strip()


class SearchFilter(BaseModel):
    """Filtres de sécurité RBAC et de périmètre appliqués avant la recherche vectorielle."""
    user_id: str = Field(default="tech_demo")
    user_groups: list[str] = Field(default_factory=lambda: ["tech_n1", "tech_n2"])
    equipment_types: list[str] | None = Field(default=None, description="Filtrer par famille d'équipement")
    document_ids: list[str] | None = Field(default=None, description="Filtrer par documents spécifiques")
    modalities: list[str] | None = Field(default=None, description="Filtrer par modalités")


class RetrievalCandidate(BaseModel):
    """Candidat récupéré et reclassé lors de la recherche hybride (Étape 2)."""
    point_id: str
    element_id: str
    document_id: str
    document_version: str = "v1.0"
    page: int
    modality: str
    equipment_type: str
    allowed_groups: list[str] = Field(default_factory=list)
    section_title: str = ""
    text: str = ""
    ocr_text: str = ""
    figure_id: str | None = None
    image_path: str | None = None
    dense_score: float | None = None
    lexical_score: float | None = None
    visual_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    visual_rank: int | None = None
    rrf_score: float = 0.0
    rrf_rank: int = 0
    rerank_score: float | None = None
    final_score: float = 0.0
    final_rank: int = 0
    branches: list[str] = Field(default_factory=list)

    @property
    def citation_ref(self) -> str:
        return f"{self.document_id}:p{self.page:02d}:{self.element_id}"


class PageRRFResult(BaseModel):
    """Score RRF agrégé au niveau de la page (fusion texte + tableau + image)."""
    document_id: str
    page: int
    rrf_score: float
    max_rerank_score: float | None = None
    combined_score: float = 0.0
    contributing_branches: list[str] = Field(default_factory=list)
    element_ids: list[str] = Field(default_factory=list)


class EvidencePacket(BaseModel):
    """Paquet de preuves borné transmis au VLM et utilisé pour valider les citations."""
    query: str
    visual_query: str = ""
    applied_filters: SearchFilter
    selected_elements: list[RetrievalCandidate] = Field(default_factory=list)
    selected_images: list[RetrievalCandidate] = Field(default_factory=list)
    page_ranking: list[PageRRFResult] = Field(default_factory=list)
    allowed_citations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    context_chars_used: int = 0
    retrieval_metrics: dict[str, Any] = Field(default_factory=dict)


class CitationReference(BaseModel):
    """Citation structurée conforme à la section 7 du cahier des charges MaintiDoc."""
    document_id: str = Field(..., description="Identifiant du document cité")
    page: int = Field(..., ge=1, description="Numéro de page exact")
    element_id: str = Field(..., description="Identifiant de l'élément (texte, tableau ou figure)")


class MaintiDocResponse(BaseModel):
    """Schéma Pydantic officiel des sorties structurées MaintiDoc (Section 7 du CDC)."""
    status: Literal["answered", "needs_clarification", "insufficient_evidence"] = Field(
        ..., description="Statut de la réponse"
    )
    answer: str = Field(..., description="Réponse technique sourcée en français")
    citations: list[CitationReference] = Field(
        default_factory=list,
        description="Liste des références exactes soutenant la réponse",
    )
    uncertainties: list[str] = Field(
        default_factory=list,
        description="Incertitudes, limites visuelles ou informations manquantes",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Question de clarification posée au technicien si status != answered",
    )
    proposed_action: dict[str, Any] | None = Field(
        default=None,
        description="Réservé aux étapes ultérieures (brouillon de ticket MCP)",
    )


class CitationCheckDetail(BaseModel):
    """Détail de vérification d'une citation individuelle."""
    citation: CitationReference
    canonical_ref: str
    exists_in_evidence: bool
    page_matches: bool
    rbac_authorized: bool
    lexical_overlap: float = 0.0
    is_valid: bool
    reason: str = ""


class CitationValidationReport(BaseModel):
    """Rapport complet de validation déterministe et d'ancrage des citations (Étape 2)."""
    is_valid: bool
    status_consistent: bool
    total_citations: int
    valid_citations: int
    invalid_citations: int
    mean_grounding_overlap: float
    issues: list[str] = Field(default_factory=list)
    details: list[CitationCheckDetail] = Field(default_factory=list)
