"""Synchronise les vecteurs et payloads du Qdrant local (disque) vers le serveur Qdrant Docker.

Usage :
    python scripts/sync_local_to_qdrant_server.py --qdrant-url http://127.0.0.1:6333
"""
from __future__ import annotations

import argparse
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


def normalize_payload_paths(payload: dict) -> dict:
    """Convertit les chemins Windows absolus (image_path) en chemins POSIX relatifs portables."""
    updated = dict(payload)
    img_path = updated.get("image_path")
    doc_id = updated.get("document_id")
    elem_id = updated.get("element_id")
    if img_path and isinstance(img_path, str):
        norm = img_path.replace("\\", "/")
        if "data/extracted/" in norm:
            updated["image_path"] = "data/extracted/" + norm.split("data/extracted/", 1)[1].lstrip("/")
        elif doc_id and elem_id:
            updated["image_path"] = f"data/extracted/{doc_id}/images/{elem_id}.png"
    return updated


def sync_collection(local_client: QdrantClient, remote_client: QdrantClient, name: str) -> int:
    local_cols = {c.name for c in local_client.get_collections().collections}
    if name not in local_cols:
        print(f"[SKIP] Collection locale absente : {name}")
        return 0

    info = local_client.get_collection(name)
    vec_cfg = info.config.params.vectors
    dim = int(getattr(vec_cfg, "size", 384))
    distance = getattr(vec_cfg, "distance", qmodels.Distance.COSINE)

    remote_cols = {c.name for c in remote_client.get_collections().collections}
    if name in remote_cols:
        r_info = remote_client.get_collection(name)
        r_dim = getattr(r_info.config.params.vectors, "size", None)
        if r_dim is not None and int(r_dim) != dim:
            remote_client.delete_collection(name)
            remote_cols.remove(name)

    if name not in remote_cols:
        remote_client.create_collection(
            collection_name=name,
            vectors_config=qmodels.VectorParams(size=dim, distance=distance),
        )

    total = 0
    offset = None
    while True:
        points, next_offset = local_client.scroll(
            collection_name=name,
            limit=128,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        if not points:
            break
        structs = [
            qmodels.PointStruct(
                id=pt.id,
                vector=pt.vector,
                payload=normalize_payload_paths(dict(pt.payload or {})),
            )
            for pt in points
        ]
        remote_client.upsert(collection_name=name, points=structs)
        total += len(structs)
        if next_offset is None:
            break
        offset = next_offset
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync local Qdrant disk store to Qdrant HTTP server")
    parser.add_argument("--local-dir", type=Path, default=Path("data/vector_store/qdrant_db"))
    parser.add_argument("--qdrant-url", type=str, default="http://127.0.0.1:6333")
    args = parser.parse_args()

    local_client = QdrantClient(path=str(args.local_dir))
    remote_client = QdrantClient(url=args.qdrant_url, timeout=30)

    for col in ("maintidoc_textual", "maintidoc_visual"):
        count = sync_collection(local_client, remote_client, col)
        print(f"Synced {col}: {count} points -> {args.qdrant_url}")


if __name__ == "__main__":
    main()
