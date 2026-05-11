import os
from typing import List, Dict, Tuple
from dotenv import load_dotenv

from qdrant_client import QdrantClient, models
from FlagEmbedding import BGEM3FlagModel, FlagReranker

# Load environment variables
load_dotenv()

# Global placeholders for lazy loading
_bge_m3 = None
_reranker = None
_qdrant = None

def get_qdrant():
    """
    Lazy-loads the Qdrant embedded client on first use.
    This prevents a DB lock at import time so the eval harness
    can import retriever.py while the API server is running.
    """
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(path="local_qdrant")
    return _qdrant

def get_models():
    """
    Lazy loads the heavy models only when first needed.
    This prevents OOM errors during server startup and reloads.
    """
    global _bge_m3, _reranker
    if _bge_m3 is None:
        print("Loading BGE-M3 model (this may take a moment)...")
        _bge_m3 = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    if _reranker is None:
        print("Loading Reranker model...")
        _reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
    return _bge_m3, _reranker


def compute_confidence(chunks: List[Dict], is_reranked: bool = True) -> str:
    """
    Computes confidence score based on the retrieved chunks.

    Uses different thresholds depending on scoring range:
      - is_reranked=True  → reranker scores (range roughly -5 to +5)
      - is_reranked=False → cosine similarity scores (range 0 to 1)
    """
    if len(chunks) == 0:
        return "none"

    top_score = chunks[0].get("score", 0.0)

    if is_reranked:
        # Reranker (bge-reranker-v2-m3) output range: typically -5 to +5
        if len(chunks) >= 3 and top_score >= 2.5:
            return "high"
        if len(chunks) >= 2 and top_score >= 0.5:
            return "medium"
    else:
        # Cosine similarity range: 0 to 1
        if len(chunks) >= 3 and top_score >= 0.75:
            return "high"
        if len(chunks) >= 2 and top_score >= 0.55:
            return "medium"

    return "low"


def retrieve(query: str, config: str = "hybrid_reranker") -> Tuple[List[Dict], str]:
    """
    Retrieves chunks from Qdrant using the specified search config.
    Returns (chunks, confidence_label).
    """
    bge_m3, reranker = get_models()
    qdrant = get_qdrant()

    if config == "dense_only":
        embeddings = bge_m3.encode(query, return_dense=True)
        # Handle depending on return type
        dense_vec = embeddings["dense_vecs"] if isinstance(embeddings, dict) else embeddings

        search_result = qdrant.query_points(
            collection_name="arxiv_papers",
            query=dense_vec.tolist(),
            using="dense",
            limit=5
        ).points
        
        chunks = []
        for point in search_result:
            payload = point.payload or {}
            chunks.append({
                "chunk_text": payload.get("chunk_text", payload.get("text", "")),
                "title": payload.get("title", ""),
                "paper_id": payload.get("paper_id", ""),
                "url": payload.get("url", ""),
                "score": point.score,
                "section": payload.get("section", ""),
                "page_number": payload.get("page_number", ""),
                "authors": payload.get("authors", [])
            })
            
        confidence = compute_confidence(chunks, is_reranked=False)
        return chunks, confidence

    # For hybrid and hybrid_reranker
    embeddings = bge_m3.encode(query, return_dense=True, return_sparse=True)
    dense_vec = embeddings["dense_vecs"]
    lexical_weights = embeddings["lexical_weights"]
    
    sparse_vec = models.SparseVector(
        indices=[int(k) for k in lexical_weights.keys()],
        values=[float(v) for v in lexical_weights.values()]
    )
    
    limit = 20 if config == "hybrid_reranker" else 5
    
    prefetch = [
        models.Prefetch(query=dense_vec.tolist(), using="dense", limit=20),
        models.Prefetch(query=sparse_vec, using="sparse", limit=20)
    ]
    
    search_result = qdrant.query_points(
        collection_name="arxiv_papers",
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit
    ).points
    
    chunks = []
    for point in search_result:
        payload = point.payload or {}
        chunks.append({
            "chunk_text": payload.get("chunk_text", payload.get("text", "")),
            "title": payload.get("title", ""),
            "paper_id": payload.get("paper_id", ""),
            "url": payload.get("url", ""),
            "score": point.score,
            "section": payload.get("section", ""),
            "page_number": payload.get("page_number", ""),
            "authors": payload.get("authors", [])
        })
        
    if config == "hybrid_reranker" and chunks:
        pairs = [[query, chunk["chunk_text"]] for chunk in chunks]
        scores = reranker.compute_score(pairs)
        
        # FlagReranker might return a single float if len(pairs) == 1
        if not isinstance(scores, list):
            scores = [scores]
            
        for chunk, score in zip(chunks, scores):
            chunk["score"] = score
            
        # Sort by reranker score descending
        chunks.sort(key=lambda x: x["score"], reverse=True)
        # Take top 5
        chunks = chunks[:5]
        
    confidence = compute_confidence(chunks, is_reranked=(config == "hybrid_reranker"))
    return chunks, confidence
