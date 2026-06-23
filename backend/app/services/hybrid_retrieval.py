"""
hybrid_retrieval.py
-------------------
Three-stage retrieval pipeline:
  1. Vector search (pgvector) — semantic similarity
  2. BM25 keyword search — exact term matching
  3. RRF merge — combine both ranked lists
  4. Cross-encoder reranker — re-score top candidates as (query, chunk) pairs

Why a reranker?
- Vector and BM25 embed query and chunk independently — they can't see both
  together when scoring. A cross-encoder reads the full (query, chunk) pair
  like a reading comprehension model, making it far more accurate at judging
  whether a specific chunk actually answers the specific question.
- Cost: slower (one forward pass per candidate) but only runs on the small
  shortlist after RRF, so latency stays acceptable.
"""

import re
from functools import lru_cache
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session
from sqlalchemy import cast
from pgvector.sqlalchemy import Vector

from app.db.models import DocumentChunk
from app.services.embeddings import embed_query
from app.core.config import settings

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

@lru_cache(maxsize=1)
def _get_reranker():
    """Lazy-load the cross-encoder reranker (singleton)."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER_MODEL)


def _tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _reciprocal_rank_fusion(
    vector_hits: list[DocumentChunk],
    bm25_hits: list[DocumentChunk],
    k: int = 60,
) -> list[DocumentChunk]:
    """
    Merge two ranked lists into one using Reciprocal Rank Fusion.

    RRF formula for each document:
        score = 1 / (k + rank_in_vector_list) + 1 / (k + rank_in_bm25_list)

    k=60 is the standard value from the original RRF paper. It dampens the
    impact of very high ranks so a document ranked #1 in one list but absent
    from the other still scores well.

    Documents that appear in both lists get scores from both terms added
    together — this is how RRF rewards agreement between the two methods.
    """
    scores: dict[int, float] = {}  # chunk.id → combined RRF score
    id_to_chunk: dict[int, DocumentChunk] = {}

    for rank, chunk in enumerate(vector_hits, start=1):
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
        id_to_chunk[chunk.id] = chunk

    for rank, chunk in enumerate(bm25_hits, start=1):
        scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
        id_to_chunk[chunk.id] = chunk

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [id_to_chunk[cid] for cid in sorted_ids]


def retrieve_chunks_hybrid(
    query: str,
    db: Session,
    top_k: int = None,
    bm25_candidates: int = 40,
    rerank_candidates: int = 40,
    document_filter: list[str] = None,
) -> list[DocumentChunk]:
    """
    Hybrid retrieval: vector search + BM25 + RRF + cross-encoder reranking.

    Parameters
    ----------
    query             : the user's question
    db                : SQLAlchemy session
    top_k             : how many results to return (defaults to settings.top_k)
    bm25_candidates   : how many chunks BM25 considers before ranking
    rerank_candidates : how many RRF-merged candidates to pass to the reranker
                        (cast a wide net, then rerank down to top_k)
    """
    if top_k is None:
        top_k = settings.top_k

    # ── Step 1: Vector search ──────────────────────────────────────────────
    query_embedding = embed_query(query)
    vector_q = db.query(DocumentChunk)
    if document_filter:
        vector_q = vector_q.filter(DocumentChunk.document_name.in_(document_filter))
    vector_hits = (
        vector_q
        .order_by(
            DocumentChunk.embedding.op("<->")(cast(query_embedding, Vector(384)))
        )
        .limit(rerank_candidates)
        .all()
    )

    # ── Step 2: BM25 search ────────────────────────────────────────────────
    chunk_q = db.query(DocumentChunk)
    if document_filter:
        chunk_q = chunk_q.filter(DocumentChunk.document_name.in_(document_filter))
    all_chunks = chunk_q.all()
    tokenized_corpus = [_tokenize(chunk.content) for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = _tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    scored = sorted(
        zip(bm25_scores, all_chunks),
        key=lambda x: x[0],
        reverse=True,
    )
    bm25_hits = [chunk for _, chunk in scored[:bm25_candidates]]

    # ── Step 3: Reciprocal Rank Fusion ─────────────────────────────────────
    merged = _reciprocal_rank_fusion(vector_hits, bm25_hits)
    candidates = merged[:rerank_candidates]

    # ── Step 4: Cross-encoder reranking ────────────────────────────────────
    # The cross-encoder reads (query, chunk) as a pair — unlike vector search
    # which embeds them separately. This lets it judge whether this specific
    # chunk actually answers this specific question, making it much better at
    # distinguishing e.g. "CloudBase liability cap" from "SecureStack liability
    # cap" when both chunks look similar to the query embedding alone.
    reranker = _get_reranker()
    pairs = [(query, chunk.content) for chunk in candidates]
    scores = reranker.predict(pairs)

    reranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in reranked[:top_k]]
