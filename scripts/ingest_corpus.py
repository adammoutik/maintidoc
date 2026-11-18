"""Script d'ingestion et d'indexation du corpus MaintiDoc dans Qdrant (Étapes 1 & 2)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from maintidoc.ingestion.extractor import MultimodalPDFExtractor
from maintidoc.models import EquipmentFamily
from maintidoc.storage.vector_store import EmbeddingManager, MaintiDocVectorStore

# Définition du corpus multi-constructeurs (couvrant plusieurs familles d'équipements SAN)
DEFAULT_CORPUS_SPECS = [
    {
        "filename": "Manuel_Maintenance_SAN_Projet_Integrateur.pdf",
        "document_id": "SAN-MAN-001",
        "title": "Manuel de Maintenance SAN-LAB 2000 (Référence Projet Intégrateur)",
        "version": "v1.0",
        "equipment_type": EquipmentFamily.SAN_LAB.value,
        "allowed_groups": ["tech_n1", "tech_n2", "supervisor", "admin"],
        "language": "fr",
        "source_url": "local://Manuel_Maintenance_SAN_Projet_Integrateur.pdf",
        "max_pages": None,
    },
    {
        "filename": "HPE_MSA_2040_User_Guide.pdf",
        "document_id": "HPE-MSA-2040-UG",
        "title": "HPE Modular Smart Array (MSA) 2040 User Guide (90 pages — Schémas, Câblage & Tableaux LED)",
        "version": "v2.1",
        "equipment_type": EquipmentFamily.HPE_MSA.value,
        "allowed_groups": ["tech_n1", "tech_n2", "supervisor", "admin"],
        "language": "en",
        "source_url": "http://maraelite.shoprenter.hu/custom/maraelite/image/data/PDF/HP/MSA2040/MSA2040_user_guide-min.pdf",
        "max_pages": None,
    },
    {
        "filename": "Dell_PowerVault_MD3800f_Owners_Manual.pdf",
        "document_id": "DELL-MD3800F-OM",
        "title": "Dell PowerVault MD3800f / MD3820f Storage Arrays Owner's Manual (36 pages — Voyants & Maintenance FRU)",
        "version": "v1.4",
        "equipment_type": EquipmentFamily.DELL_POWERVAULT.value,
        "allowed_groups": ["tech_n2", "supervisor", "admin"],  # Exemple RBAC : réservé N2+
        "language": "en",
        "source_url": "https://www.hp-pro.net/netcat_files/301/776/Obzor_Dell_PowerVault_MD3800f_and_MD3820f.pdf",
        "max_pages": None,
    },
    {
        "filename": "HPE_MSA_Troubleshooting_Guide.pdf",
        "document_id": "HPE-MSA-TSG",
        "title": "HPE MSA Storage Troubleshooting & Event Guide",
        "version": "v1.0",
        "equipment_type": EquipmentFamily.HPE_MSA.value,
        "allowed_groups": ["tech_n1", "tech_n2", "supervisor", "admin"],
        "language": "en",
        "source_url": "https://mecdata.it/wp-content/uploads/2022/03/Download_emr_na-c03793459-5.pdf",
        "max_pages": None,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion et indexation Qdrant du corpus MaintiDoc")
    parser.add_argument("--manuals-dir", type=Path, default=ROOT_DIR / "data" / "manuals")
    parser.add_argument("--extracted-dir", type=Path, default=ROOT_DIR / "data" / "extracted")
    parser.add_argument("--store-dir", type=Path, default=ROOT_DIR / "data" / "vector_store")
    parser.add_argument("--text-model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--clip-model", type=str, default="sentence-transformers/clip-ViT-B-32")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--no-ocr", action="store_true", help="Désactiver l'OCR sur les schémas")
    parser.add_argument("--force", action="store_true", help="Forcer la réindexation même si le SHA-256 est identique")
    args = parser.parse_args()

    t0 = time.perf_counter()
    extractor = MultimodalPDFExtractor(
        output_dir=args.extracted_dir,
        enable_ocr=not args.no_ocr,
        render_vector_diagrams=False,
    )
    embedder = EmbeddingManager(
        text_model_name=args.text_model,
        clip_model_name=args.clip_model,
        device=args.device,
    )
    store = MaintiDocVectorStore(
        storage_dir=args.store_dir,
        embedding_manager=embedder,
    )

    summary = []
    for spec in DEFAULT_CORPUS_SPECS:
        pdf_path = args.manuals_dir / spec["filename"]
        if not pdf_path.is_file():
            print(f"[SKIP] Fichier absent : {pdf_path}")
            continue

        print(f"\n>>> Extraction de {spec['document_id']} ({spec['filename']})...")
        manifest, elements = extractor.extract_pdf(
            pdf_source=pdf_path,
            document_id=spec["document_id"],
            title=spec["title"],
            version=spec["version"],
            equipment_type=spec["equipment_type"],
            allowed_groups=spec["allowed_groups"],
            language=spec["language"],
            source_url=spec["source_url"],
            max_pages=spec["max_pages"],
            ocr_on_images=not args.no_ocr,
        )
        print(
            f"    Pages: {manifest.page_count} | Textes: {manifest.num_texts} | "
            f"Tableaux: {manifest.num_tables} | Images/Schémas: {manifest.num_images} | "
            f"Éléments OCR: {manifest.num_ocr_elements}"
        )

        print(f">>> Indexation Qdrant (Textuel BGE-M3 + Visuel CLIP) pour {spec['document_id']}...")
        res = store.upsert_document(manifest, elements, force=args.force)
        print(f"    Résultat Qdrant : {res}")
        summary.append({**manifest.model_dump(), "upsert_result": res})

    stats = store.get_store_statistics()
    elapsed = time.perf_counter() - t0
    print("\n============================================================")
    print(f"INGESTION TERMINÉE en {elapsed:.1f}s")
    print(f"Points collection textuelle ({stats['textual_collection']}) : {stats['textual_points_count']}")
    print(f"Points collection visuelle  ({stats['visual_collection']})  : {stats['visual_points_count']}")
    print(f"Documents enregistrés       : {stats['registered_documents_count']}")
    print("============================================================")

    (args.store_dir / "ingestion_summary.json").write_text(
        json.dumps({"elapsed_seconds": round(elapsed, 2), "stats": stats, "runs": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
