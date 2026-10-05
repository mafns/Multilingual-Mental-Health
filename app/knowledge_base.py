import os
import json
import logging
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from fastembed import TextEmbedding

from app.guidelines import lexical_search

log = logging.getLogger("rag")

COLLECTION_NAME = "clinical_guidelines"
STORAGE_DIR = os.getenv("RAG_STORAGE_DIR", os.path.join("storage", "qdrant_db"))
MANIFEST_PATH = os.path.join(STORAGE_DIR, "manifest.json")
# Multilingual so Hindi, Arabic and Filipino patient speech lands near the English guideline text.
EMBEDDING_MODEL_NAME = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
LEGACY_EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Pre-populate this folder (python -m app.rag_ingest --download-only) to run fully offline.
FASTEMBED_CACHE_DIR = os.getenv("FASTEMBED_CACHE_DIR", os.path.join("storage", "fastembed_cache"))

_client: Optional[QdrantClient] = None
_embed_model: Optional[TextEmbedding] = None
_vector_unavailable = False


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> TextEmbedding:
    return TextEmbedding(model_name=model_name, cache_dir=FASTEMBED_CACHE_DIR)


def read_manifest() -> Dict[str, Any]:
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def get_rag_components():
    """Opens the local embedded Qdrant index and the FastEmbed model it was built with."""
    global _client, _embed_model
    if _client is None:
        if not os.path.isdir(STORAGE_DIR):
            raise FileNotFoundError(f"No guideline index at {STORAGE_DIR}. Run: python -m app.rag_ingest")
        _client = QdrantClient(path=STORAGE_DIR)
        if not _client.collection_exists(COLLECTION_NAME):
            raise FileNotFoundError(f"Collection {COLLECTION_NAME} missing. Run: python -m app.rag_ingest")

    if _embed_model is None:
        # Query with the model the index was built with, or the vectors will not be comparable.
        # Indexes from before the manifest existed were built with bge-small-en.
        model_name = read_manifest().get("embedding_model", LEGACY_EMBEDDING_MODEL_NAME)
        if model_name != EMBEDDING_MODEL_NAME:
            log.warning("Index was built with %s but RAG_EMBEDDING_MODEL is %s; querying with %s. "
                        "Re-run python -m app.rag_ingest to switch.", model_name, EMBEDDING_MODEL_NAME, model_name)
        _embed_model = load_embedding_model(model_name)

    return _client, _embed_model


def _vector_search(query_text: str, top_k: int) -> List[Dict[str, Any]]:
    client, embed_model = get_rag_components()
    query_vector = list(embed_model.embed([query_text]))[0].tolist()

    # Qdrant v1.10+ uses query_points(); older builds use search()
    if hasattr(client, "query_points"):
        search_results = client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, limit=top_k
        ).points
    else:
        search_results = client.search(
            collection_name=COLLECTION_NAME, query_vector=query_vector, limit=top_k
        )

    return [{**(hit.payload or {}), "score": round(hit.score, 3)} for hit in search_results]


def search_clinical_evidence(query_text: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Retrieves diagnostic criteria and research relevant to patient speech.

    Falls back to keyword retrieval over the bundled corpus when the vector index or the
    embedding model is unavailable, so the evaluator always has citable guidelines.
    """
    global _vector_unavailable
    if not query_text.strip():
        return []
    if not _vector_unavailable:
        try:
            hits = _vector_search(query_text, top_k)
            if hits:
                return hits
        except Exception:
            _vector_unavailable = True
            log.exception("Vector guideline search unavailable; using keyword search over the bundled corpus.")
    return lexical_search(query_text, top_k=top_k)


def format_evidence_for_prompt(evidence_docs: List[Dict[str, Any]]) -> str:
    """Formats retrieved hits into structured prompt context."""
    if not evidence_docs:
        return "NO VECTOR GUIDELINES RETRIEVED. Rely on standard APA clinical baseline."

    formatted = []
    for doc in evidence_docs:
        formatted.append(
            f"--- GUIDELINE: {doc['guideline_id']} ({doc['title']}) ---\n"
            f"RELEVANT TEXT: {doc['text']}\n"
        )
    allowed = ", ".join(doc["guideline_id"] for doc in evidence_docs)
    formatted.append(f"ALLOWED guideline_id VALUES: {allowed}")
    return "\n".join(formatted)
