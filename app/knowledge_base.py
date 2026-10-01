import os
import logging
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from fastembed import TextEmbedding

log = logging.getLogger("rag")

COLLECTION_NAME = "clinical_guidelines"
STORAGE_DIR = "storage/qdrant_db"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

_client: Optional[QdrantClient] = None
_embed_model: Optional[TextEmbedding] = None

def get_rag_components():
    """Initializes local embedded Qdrant client and FastEmbed model."""
    global _client, _embed_model
    if _client is None:
        os.makedirs(STORAGE_DIR, exist_ok=True)
        _client = QdrantClient(path=STORAGE_DIR)
        
        # Verify collection exists with 384-dim Cosine space
        collections = [c.name for c in _client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            _client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)
            )

    if _embed_model is None:
        _embed_model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME)

    return _client, _embed_model

def search_clinical_evidence(query_text: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Retrieves authoritative diagnostic criteria and research relevant to patient speech."""
    try:
        client, embed_model = get_rag_components()
        query_vector = list(embed_model.embed([query_text]))[0].tolist()

        # Qdrant v1.10+ uses query_points(); older builds use search()
        if hasattr(client, "query_points"):
            response = client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                limit=top_k
            )
            search_results = response.points
        elif hasattr(client, "search"):
            search_results = client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vector,
                limit=top_k
            )
        else:
            raise AttributeError("QdrantClient instance exposes neither query_points nor search.")

        evidence_docs = []
        for hit in search_results:
            payload = hit.payload or {}
            evidence_docs.append({
                "guideline_id": payload.get("guideline_id", "GEN-REF"),
                "title": payload.get("title", ""),
                "cluster": payload.get("cluster", ""),
                "text": payload.get("text", ""),
                "score": round(hit.score, 3)
            })
        return evidence_docs
    except Exception:
        log.exception("Clinical RAG retrieval failed. Returning fallback empty context.")
        return []

def format_evidence_for_prompt(evidence_docs: List[Dict[str, Any]]) -> str:
    """Formats retrieved vector hits into structured prompt context."""
    if not evidence_docs:
        return "NO VECTOR GUIDELINES RETRIEVED. Rely on standard APA clinical baseline."

    formatted = []
    for doc in evidence_docs:
        formatted.append(
            f"--- GUIDELINE: {doc['guideline_id']} ({doc['title']}) ---\n"
            f"RELEVANT TEXT: {doc['text']}\n"
        )
    return "\n".join(formatted)