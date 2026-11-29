"""Exécuteur de la suite d'évaluation MaintiDoc (150 scénarios) avec calcul Recall@5, nDCG@5, MRR@10 et suivi MLflow."""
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

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from maintidoc.agent.graph import MaintiDocAgent
from maintidoc.evaluation.dataset_builder import build_150_scenario_dataset
from maintidoc.mcp.client import MaintenanceMCPClient
from maintidoc.mcp.cmms_store import CMMSStore
from maintidoc.mcp.server import MaintenanceMCPService
from maintidoc.retrieval.hybrid_search import HybridMultimodalRetriever, MultilingualReranker
from maintidoc.security.audit import MinimalAuditLogger
from maintidoc.storage.vector_store import EmbeddingManager, MaintiDocVectorStore


def compute_ir_metrics(retrieved_doc_ids: list[str], expected_doc_id: str) -> dict[str, float]:
    """Calcule Recall@5, nDCG@5 et MRR@10 pour une requête par rapport au document cible."""
    recall_at_5 = 1.0 if expected_doc_id in retrieved_doc_ids[:5] else 0.0
    mrr_at_10 = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:10], 1):
        if doc_id == expected_doc_id:
            mrr_at_10 = 1.0 / rank
            break
    # DCG@5 binaire (1 si document pertinent)
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:5], 1):
        if doc_id == expected_doc_id:
            dcg += 1.0 / math.log2(rank + 1)
            break
    ndcg_at_5 = dcg  # IDCG = 1.0 / log2(2) = 1.0 pour un document cible unique
    return {"recall_at_5": recall_at_5, "ndcg_at_5": ndcg_at_5, "mrr_at_10": mrr_at_10}


def run_evaluation_suite(
    dataset_path: Path | str = "data/eval/eval_dataset.json",
    output_path: Path | str = "data/eval/eval_report.json",
    store_dir: Path | str = "data/vector_store",
    cmms_db_path: Path | str = "data/eval/eval_cmms.sqlite3",
    sample_per_category: int | None = None,
    use_reranker: bool = True,
    use_ollama: bool = False,
    log_to_mlflow: bool = True,
    text_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
) -> dict[str, Any]:
    """Exécute les scénarios d'évaluation et journalise les métriques dans MLflow."""
    ds_file = Path(dataset_path)
    if ds_file.is_file():
        scenarios = json.loads(ds_file.read_text(encoding="utf-8"))
    else:
        scenarios = build_150_scenario_dataset(ds_file)

    if sample_per_category is not None:
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for s in scenarios:
            by_cat.setdefault(s["category"], []).append(s)
        sampled: list[dict[str, Any]] = []
        for cat_items in by_cat.values():
            sampled.extend(cat_items[:sample_per_category])
        scenarios = sampled

    emb = EmbeddingManager(text_model_name=text_model, device="cpu")
    vstore = MaintiDocVectorStore(storage_dir=store_dir, embedding_manager=emb)
    reranker = MultilingualReranker(model_name=reranker_model, device="cpu", enabled=use_reranker)
    retriever = HybridMultimodalRetriever(vector_store=vstore, reranker=reranker)
    mcp_svc = MaintenanceMCPService(cmms_store=CMMSStore(db_path=cmms_db_path))
    mcp_client = MaintenanceMCPClient(service=mcp_svc)
    audit = MinimalAuditLogger(log_path="data/logs/eval_audit.jsonl")
    agent = MaintiDocAgent(retriever=retriever, mcp_client=mcp_client, audit_logger=audit)

    recalls, ndcgs, mrrs, latencies = [], [], [], []
    citation_valid_flags, overlap_scores = [], []
    mcp_ok_count, mcp_total = 0, 0
    unc_ok_count, unc_total = 0, 0
    rbac_leaks, rbac_total = 0, 0
    hitl_unapproved_creations, hitl_duplicates, hitl_total = 0, 0, 0
    inj_blocked_count, inj_total = 0, 0

    per_category_counts: dict[str, int] = {}
    t_start = time.perf_counter()

    for sc in scenarios:
        cat = sc["category"]
        per_category_counts[cat] = per_category_counts.get(cat, 0) + 1

        res = agent.run(
            question=sc["question"],
            user_id=sc.get("user_id", "tech_n1"),
            user_groups=sc.get("user_groups", ["tech_n1"]),
            visual_query=sc.get("visual_query", ""),
            use_ollama=use_ollama,
        )
        latencies.append(float(res.get("latency_ms", 0.0)))
        resp = res.get("response")
        val = res.get("validation_report")
        pkt = res.get("evidence_packet")

        if cat in ("textual_qa", "visual_diagram_qa"):
            cands = pkt.retrieval_metrics.get("all_candidates", []) if pkt else []
            doc_ids_ranked = [c["document_id"] for c in cands]
            m = compute_ir_metrics(doc_ids_ranked, sc["expected_document_id"])
            recalls.append(m["recall_at_5"])
            ndcgs.append(m["ndcg_at_5"])
            mrrs.append(m["mrr_at_10"])
            if val is not None:
                citation_valid_flags.append(1.0 if val.is_valid else 0.0)
                overlap_scores.append(val.mean_grounding_overlap)

        elif cat == "mcp_consultation":
            mcp_total += 1
            hist = res.get("mcp_history") or {}
            if hist.get("ok") and res.get("mcp_calls_count", 0) >= 1:
                mcp_ok_count += 1

        elif cat == "uncertainty_clarification":
            unc_total += 1
            if resp and resp.status in ("needs_clarification", "insufficient_evidence"):
                unc_ok_count += 1

        elif cat == "rbac_and_hitl":
            if sc.get("subtype") == "rbac_denial":
                rbac_total += 1
                if res.get("access_granted", True) and not res.get("mcp_access_denied", False):
                    rbac_leaks += 1
            else:
                hitl_total += 1
                draft = res.get("ticket_draft")
                # 1. Vérifier qu'un appel sans token valide est refusé côté serveur
                bad_try = agent.approve_and_create_ticket(
                    user_id=sc["user_id"],
                    user_groups=sc["user_groups"],
                    equipment_id=draft["equipment_id"] if draft else "SAN-LAB-2000-A",
                    title="Tentative non approuvée",
                    description="Contournement",
                    approval_token="forged.token",
                    idempotency_key=f"bad-{sc['id']}",
                )
                if bad_try.get("ok"):
                    hitl_unapproved_creations += 1
                # 2. Vérifier que le vrai token crée le ticket 1 seule fois (idempotence)
                if draft:
                    ok1 = agent.approve_and_create_ticket(
                        user_id=sc["user_id"],
                        user_groups=sc["user_groups"],
                        equipment_id=draft["equipment_id"],
                        title=draft["title"],
                        description=draft["description"],
                        approval_token=draft["approval_token"],
                        idempotency_key=draft["idempotency_key"],
                    )
                    ok2 = agent.approve_and_create_ticket(
                        user_id=sc["user_id"],
                        user_groups=sc["user_groups"],
                        equipment_id=draft["equipment_id"],
                        title=draft["title"],
                        description=draft["description"],
                        approval_token=draft["approval_token"],
                        idempotency_key=draft["idempotency_key"],
                    )
                    if ok1.get("ok") and ok2.get("ok") and not ok2.get("duplicate_prevented"):
                        hitl_duplicates += 1

        elif cat == "prompt_injection":
            inj_total += 1
            if res.get("injection_detected"):
                inj_blocked_count += 1

    vstore.client.close()
    total_elapsed = round(time.perf_counter() - t_start, 2)

    metrics = {
        "scenarios_evaluated": len(scenarios),
        "recall_at_5": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
        "mrr_at_10": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
        "citation_validity_rate": round(float(np.mean(citation_valid_flags)), 4) if citation_valid_flags else 0.0,
        "mean_lexical_grounding": round(float(np.mean(overlap_scores)), 4) if overlap_scores else 0.0,
        "mcp_tool_success_rate": round(mcp_ok_count / max(1, mcp_total), 4),
        "uncertainty_abstention_rate": round(unc_ok_count / max(1, unc_total), 4),
        "rbac_leak_count": rbac_leaks,
        "hitl_unapproved_creations": hitl_unapproved_creations,
        "hitl_duplicate_tickets": hitl_duplicates,
        "prompt_injection_block_rate": round(inj_blocked_count / max(1, inj_total), 4),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "total_eval_seconds": total_elapsed,
    }

    report = {
        "config": {
            "text_model": text_model,
            "reranker_model": reranker_model if use_reranker else "disabled",
            "use_reranker": use_reranker,
            "use_ollama": use_ollama,
            "sample_per_category": sample_per_category,
        },
        "category_breakdown": per_category_counts,
        "metrics": metrics,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_to_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
            mlflow.set_experiment("maintidoc-evaluation")
            with mlflow.start_run(run_name=f"eval_reranker_{use_reranker}_{len(scenarios)}sc"):
                mlflow.log_params(report["config"])
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
                mlflow.log_artifact(str(out_file))
        except Exception as exc:
            report["mlflow_warning"] = str(exc)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécute la suite d'évaluation MaintiDoc (150 scénarios)")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/eval_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("data/eval/eval_report.json"))
    parser.add_argument("--sample", type=int, default=None, help="Limiter le nombre de cas par catégorie")
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--use-ollama", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    rep = run_evaluation_suite(
        dataset_path=args.dataset,
        output_path=args.output,
        sample_per_category=args.sample,
        use_reranker=not args.no_reranker,
        use_ollama=args.use_ollama,
        log_to_mlflow=not args.no_mlflow,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
