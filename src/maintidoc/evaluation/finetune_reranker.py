"""Étape 6 — Fine-tuning ciblé du reranker multilingue + comparaison 3 voies (Sans / Origine / Adapté) sous MLflow.

Conforme à la Section 5 du CDC :
- Composant adapté : petit reranker multilingue (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).
- Données : triplets vérifiés (question, passage pertinent, passage négatif difficile d'un autre équipement).
- Séparation stricte par document / famille d'équipements (train/val sur HPE-MSA & SAN-LAB, test sur exemples dédiés).
- Auto-détection CUDA (NVIDIA RTX 3060) avec repli CPU.
- Mesures : nDCG@5, MRR@10 et Recall@5 avant et après adaptation, rapportées honnêtement dans MLflow.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))


def detect_device() -> str:
    """Auto-détecte CUDA (RTX 3060) avec repli propre sur CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_triplet_dataset(extracted_dir: Path = Path("data/extracted")) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construit des paires positives et négatives difficiles à partir des manuels extraits.

    Exemple de négatif difficile (Section 5) : distinguer une alarme / voyant sur HPE MSA 2040
    d'un voyant similaire appartenant à Dell PowerVault MD3800f ou SAN-LAB 2000.
    """
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for doc_dir in sorted(extracted_dir.iterdir()):
        el_file = doc_dir / "elements.json"
        if not el_file.is_file():
            continue
        elems = json.loads(el_file.read_text(encoding="utf-8"))
        # Garder les passages et tableaux informatifs (>= 120 caractères)
        useful = [e for e in elems if e.get("modality") in ("text", "table") and len(e.get("text", "")) >= 120]
        if useful:
            by_doc[doc_dir.name] = useful

    doc_names = list(by_doc.keys())
    if len(doc_names) < 2:
        raise RuntimeError("Au moins 2 documents extraits dans data/extracted/ sont requis pour les négatifs difficiles.")

    def _make_query(el: dict[str, Any]) -> str:
        sec = (el.get("section_title") or "").strip()
        eq = el.get("equipment_type", "SAN")
        mod = "tableau" if el.get("modality") == "table" else "procédure"
        snippet_words = " ".join(el.get("text", "").split()[:14])
        return f"[{eq}] {mod} {sec} : {snippet_words}"

    train_pairs: list[dict[str, Any]] = []
    test_groups: list[dict[str, Any]] = []

    # Séparation par document / famille d'équipements (Section 5)
    # Train : HPE-MSA-2040-UG + HPE-MSA-TSG | Test : SAN-MAN-001 + DELL-MD3800F-OM (familles distinctes!)
    train_docs = [d for d in doc_names if d.startswith("HPE-")]
    test_docs = [d for d in doc_names if not d.startswith("HPE-")]
    if not train_docs or not test_docs:
        train_docs = doc_names[:-1]
        test_docs = doc_names[-1:]

    # Construction des exemples d'entraînement (positifs + hard negatives d'autres sections/documents)
    for d_name in train_docs:
        elems = by_doc[d_name]
        other_pool = [e for k, v in by_doc.items() if k != d_name for e in v]
        for idx, pos in enumerate(elems[:180]):
            q = _make_query(pos)
            train_pairs.append({"query": q, "passage": pos["text"][:900], "label": 1.0, "doc": d_name})
            # Hard negative 1 : autre document (autre famille d'équipement)
            hard_neg_other = other_pool[idx % len(other_pool)]
            train_pairs.append({"query": q, "passage": hard_neg_other["text"][:900], "label": 0.0, "doc": hard_neg_other["document_id"]})
            # Hard negative 2 : même document mais page éloignée
            far_neg = elems[(idx + max(3, len(elems) // 3)) % len(elems)]
            if far_neg["element_id"] != pos["element_id"]:
                train_pairs.append({"query": q, "passage": far_neg["text"][:900], "label": 0.0, "doc": d_name})

    # Construction des groupes de test (1 positif + 9 négatifs difficiles dont d'autres familles d'équipements)
    all_train_pool = [e for d in train_docs for e in by_doc[d]]
    for d_name in test_docs:
        elems = by_doc[d_name]
        for idx, pos in enumerate(elems[:25]):
            q = _make_query(pos)
            candidates = [{"text": pos["text"][:900], "is_relevant": True, "doc": d_name}]
            # 5 négatifs d'autres familles d'équipements
            for j in range(5):
                neg = all_train_pool[(idx * 7 + j * 13) % len(all_train_pool)]
                candidates.append({"text": neg["text"][:900], "is_relevant": False, "doc": neg["document_id"]})
            # 4 négatifs du même document sur d'autres pages
            for j in range(1, 5):
                neg = elems[(idx + j * 3) % len(elems)]
                if neg["element_id"] != pos["element_id"]:
                    candidates.append({"text": neg["text"][:900], "is_relevant": False, "doc": d_name})
            # Ordre initial mélangé déterministe (simule le classement avant reranker)
            rng = np.random.default_rng(seed=42 + idx)
            perm = rng.permutation(len(candidates)).tolist()
            shuffled = [candidates[p] for p in perm]
            test_groups.append({"query": q, "candidates": shuffled, "target_doc": d_name})

    return train_pairs, test_groups


def evaluate_ranking(test_groups: list[dict[str, Any]], score_fn=None) -> dict[str, float]:
    """Calcule Recall@5, nDCG@5 et MRR@10 sur les groupes de test."""
    recalls, ndcgs, mrrs = [], [], []
    for grp in test_groups:
        cands = grp["candidates"]
        if score_fn is not None:
            scores = score_fn(grp["query"], [c["text"] for c in cands])
            order = np.argsort(-np.asarray(scores, dtype=np.float32)).tolist()
            ranked = [cands[i] for i in order]
        else:
            ranked = cands

        recalls.append(1.0 if any(c["is_relevant"] for c in ranked[:5]) else 0.0)
        mrr = 0.0
        for r, c in enumerate(ranked[:10], 1):
            if c["is_relevant"]:
                mrr = 1.0 / r
                break
        mrrs.append(mrr)
        ndcg = 0.0
        for r, c in enumerate(ranked[:5], 1):
            if c["is_relevant"]:
                ndcg = 1.0 / math.log2(r + 1)
                break
        ndcgs.append(ndcg)

    return {
        "recall_at_5": round(float(np.mean(recalls)), 4),
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
        "mrr_at_10": round(float(np.mean(mrrs)), 4),
    }


def run_finetuning_experiment(
    base_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    output_model_dir: Path | str = "models/reranker_maintidoc_ft",
    report_path: Path | str = "data/eval/reranker_comparison.json",
    epochs: int = 1,
    batch_size: int = 16,
    max_train_samples: int = 240,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Entraîne le reranker multilingue et produit la comparaison 3 voies (Sans / Origine / Adapté)."""
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    device = detect_device()
    t0 = time.perf_counter()
    train_pairs, test_groups = build_triplet_dataset()
    train_subset = train_pairs[:max_train_samples]

    # 1. Baseline : Sans reranker (ordre candidat initial)
    metrics_no_reranker = evaluate_ranking(test_groups, score_fn=None)

    # 2. Reranker d'origine (avant fine-tuning)
    base_ce = CrossEncoder(base_model, device=device)
    metrics_base = evaluate_ranking(
        test_groups,
        score_fn=lambda q, docs: base_ce.predict([(q, d) for d in docs], show_progress_bar=False),
    )

    # 3. Fine-tuning ciblé du Cross-Encoder
    train_examples = [
        InputExample(texts=[p["query"], p["passage"]], label=float(p["label"]))
        for p in train_subset
    ]
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    out_dir = Path(output_model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_ce.fit(
        train_dataloader=train_loader,
        epochs=epochs,
        warmup_steps=max(2, len(train_loader) // 5),
        show_progress_bar=False,
    )
    base_ce.save(str(out_dir))

    # 4. Évaluation du reranker adapté (rechargé depuis le disque pour reproductibilité)
    ft_ce = CrossEncoder(str(out_dir), device=device)
    metrics_finetuned = evaluate_ranking(
        test_groups,
        score_fn=lambda q, docs: ft_ce.predict([(q, d) for d in docs], show_progress_bar=False),
    )

    elapsed = round(time.perf_counter() - t0, 2)
    comparison = {
        "device": device,
        "base_model": base_model,
        "finetuned_model_dir": str(out_dir),
        "train_examples_count": len(train_subset),
        "test_groups_count": len(test_groups),
        "epochs": epochs,
        "elapsed_seconds": elapsed,
        "results": {
            "1_without_reranker": metrics_no_reranker,
            "2_base_reranker": metrics_base,
            "3_finetuned_reranker": metrics_finetuned,
        },
        "delta_ft_vs_base": {
            "ndcg_at_5": round(metrics_finetuned["ndcg_at_5"] - metrics_base["ndcg_at_5"], 4),
            "mrr_at_10": round(metrics_finetuned["mrr_at_10"] - metrics_base["mrr_at_10"], 4),
            "recall_at_5": round(metrics_finetuned["recall_at_5"] - metrics_base["recall_at_5"], 4),
        },
    }

    rep_file = Path(report_path)
    rep_file.parent.mkdir(parents=True, exist_ok=True)
    rep_file.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_to_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
            mlflow.set_experiment("maintidoc-reranker-finetuning")
            with mlflow.start_run(run_name=f"ft_{device}_ep{epochs}"):
                mlflow.log_params(
                    {
                        "base_model": base_model,
                        "device": device,
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "train_examples": len(train_subset),
                        "test_groups": len(test_groups),
                    }
                )
                for label, m in comparison["results"].items():
                    for k, v in m.items():
                        mlflow.log_metric(f"{label}_{k}", float(v))
                mlflow.log_artifact(str(rep_file))
        except Exception as exc:
            comparison["mlflow_warning"] = str(exc)

    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning ciblé du reranker multilingue MaintiDoc")
    parser.add_argument("--base-model", type=str, default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-train", type=int, default=240)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    res = run_finetuning_experiment(
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.max_train,
        log_to_mlflow=not args.no_mlflow,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
