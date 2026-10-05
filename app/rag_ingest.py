"""Builds the offline Qdrant guideline index.

    python -m app.rag_ingest                 # embed every guideline into storage/qdrant_db
    python -m app.rag_ingest --download-only # fetch the embedding model into the cache, then stop
    python -m app.rag_ingest --list          # print the guideline IDs that would be indexed

After the embedding model is cached (FASTEMBED_CACHE_DIR), ingestion and retrieval need no network.
Drop licensed source documents (DSM-5-TR excerpts, C-SSRS manual, institutional protocols) into
assets/guidelines/sources/ or assets/protocols/ and re-run to add them.
Stop the backend first: the embedded Qdrant store allows one process at a time.
"""
import os
import sys
import json
import uuid
import shutil
import hashlib
import argparse
from datetime import datetime, timezone
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from app.guidelines import load_corpus
from app.knowledge_base import (
    COLLECTION_NAME, STORAGE_DIR, MANIFEST_PATH, EMBEDDING_MODEL_NAME, FASTEMBED_CACHE_DIR,
    load_embedding_model,
)

POINT_NAMESPACE = uuid.UUID("6f1c2a8e-3d7b-4c55-9b0e-0a6a5b6d7e21")
BATCH_SIZE = 64


def point_id(guideline_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, guideline_id))


def embedding_text(entry: dict) -> str:
    return f"{entry['title']}: {entry['text']}"


def ingest_all_guidelines(model_name: str = EMBEDDING_MODEL_NAME, embed_model=None) -> dict:
    """Rebuilds the collection from scratch and writes a manifest describing it."""
    documents = load_corpus()
    if not documents:
        raise SystemExit("No guideline documents found under assets/guidelines or assets/protocols.")

    print(f"Loading embedding model {model_name} (cache: {FASTEMBED_CACHE_DIR})...")
    embed_model = embed_model or load_embedding_model(model_name)

    print(f"Embedding {len(documents)} guideline chunks...")
    vectors = [v.tolist() for v in embed_model.embed([embedding_text(d) for d in documents], batch_size=BATCH_SIZE)]
    dim = len(vectors[0])

    # Build into a fresh folder so a failed run never leaves a half-written index behind.
    tmp_dir = f"{STORAGE_DIR}.building"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    client = QdrantClient(path=tmp_dir)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=point_id(doc["guideline_id"]), vector=vec, payload=doc)
        for doc, vec in zip(documents, vectors)
    ]
    for start in range(0, len(points), BATCH_SIZE):
        client.upsert(collection_name=COLLECTION_NAME, points=points[start:start + BATCH_SIZE])
    client.close()

    manifest = {
        "collection": COLLECTION_NAME,
        "embedding_model": model_name,
        "vector_size": dim,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "document_count": len(documents),
        "guidelines": {
            d["guideline_id"]: hashlib.sha256(embedding_text(d).encode("utf-8")).hexdigest()[:16]
            for d in documents
        },
    }
    with open(os.path.join(tmp_dir, os.path.basename(MANIFEST_PATH)), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    shutil.rmtree(STORAGE_DIR, ignore_errors=True)
    os.makedirs(os.path.dirname(STORAGE_DIR) or ".", exist_ok=True)
    os.replace(tmp_dir, STORAGE_DIR)
    print(f"Ingestion complete. {len(points)} guideline chunks indexed in {STORAGE_DIR}.")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=EMBEDDING_MODEL_NAME, help="FastEmbed model name")
    parser.add_argument("--download-only", action="store_true", help="cache the embedding model and exit")
    parser.add_argument("--list", action="store_true", help="list guideline IDs and exit")
    args = parser.parse_args(argv)

    if args.list:
        for doc in load_corpus():
            print(f"{doc['guideline_id']:<36} {doc['title']}  [{doc['origin']}]")
        return 0
    if args.download_only:
        list(load_embedding_model(args.model).embed(["warm up"]))
        print(f"Cached {args.model} in {FASTEMBED_CACHE_DIR}.")
        return 0
    ingest_all_guidelines(args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
