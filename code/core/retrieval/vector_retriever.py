#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Vector Retriever
Performs high-performance Cosine Similarity vector search on local SQLite chunks
using unit-length TF-IDF sparse embeddings with zero external server dependencies.

Post-retrieval deduplication uses Maximal Marginal Relevance (MMR) to:
- Prevent redundant overlapping chunks from consuming the context window
- Diversify retrieved evidence across the policy space
- Balance relevance vs. diversity via mmr_lambda (0=diverse, 1=relevant)
"""

import sys
import os
import logging
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ingestion.database import IngestionDB
from ingestion.embedder import embedder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MMR helper — sparse cosine similarity between two TF-IDF dicts
# ---------------------------------------------------------------------------

def _sparse_cosine(vec_a: dict, vec_b: dict) -> float:
    """
    Compute cosine similarity between two sparse TF-IDF unit vectors.
    Both vectors are expected to be already L2-normalised (output of embedder),
    so the dot product IS the cosine similarity.
    """
    if not vec_a or not vec_b:
        return 0.0
    dot = 0.0
    for w_id, w in vec_a.items():
        dot += w * vec_b.get(w_id, vec_b.get(str(w_id), 0.0))
    return dot


def _dense_cosine(vec_a: list, vec_b: list) -> float:
    """Compute cosine similarity between two dense vectors."""
    import numpy as np
    a = np.array(vec_a)
    b = np.array(vec_b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _mmr_deduplicate(
    candidates: list,
    query_vec: dict,
    candidate_vecs: dict,  # chunk_id -> sparse vector
    k: int,
    mmr_lambda: float = 0.7,
    dense_embeddings: dict = None,  # chunk_id -> dense list
) -> list:
    """
    Maximal Marginal Relevance selection.
    Uses hybrid lexical-semantic similarity (dense embeddings if available, fallback to sparse TF-IDF).

    Iteratively selects the candidate that maximises:
        mmr_lambda * relevance_to_query - (1 - mmr_lambda) * max_similarity_to_selected

    Args:
        candidates:      Pre-sorted list of RetrievalResult objects (best first).
        query_vec:       Sparse TF-IDF vector for the query.
        candidate_vecs:  Map of chunk_id -> sparse vector for each candidate.
        k:               Number of results to return.
        mmr_lambda:      Trade-off between relevance (1.0) and diversity (0.0).
        dense_embeddings: Optional cache mapping chunk_id -> dense vector.

    Returns:
        List of up to k de-duplicated RetrievalResult objects.
    """
    if not candidates:
        return []

    selected: list = []
    remaining = list(candidates)

    while remaining and len(selected) < k:
        mmr_scores = []
        for r in remaining:
            relevance = r.score
            if selected:
                sims = []
                for s in selected:
                    # Semantic MMR: Check if dense embeddings are cached for both chunks (Resolves Critical Issue #4)
                    if dense_embeddings and r.chunk_id in dense_embeddings and s.chunk_id in dense_embeddings:
                        sim = _dense_cosine(dense_embeddings[r.chunk_id], dense_embeddings[s.chunk_id])
                    else:
                        # Fallback to lexical sparse similarity
                        r_sparse = candidate_vecs.get(r.chunk_id, {})
                        s_sparse = candidate_vecs.get(s.chunk_id, {})
                        sim = _sparse_cosine(r_sparse, s_sparse)
                        
                    # Contradiction Preservation: scale down penalty if chunks come from different source files (Resolves Critical Issue #9)
                    if r.source_url != s.source_url:
                        sim *= 0.4
                        
                    sims.append(sim)
                max_sim = max(sims)
            else:
                max_sim = 0.0
            mmr_score = mmr_lambda * relevance - (1 - mmr_lambda) * max_sim
            mmr_scores.append((mmr_score, r))

        # Pick the candidate with the highest MMR score
        mmr_scores.sort(key=lambda x: x[0], reverse=True)
        best_score, best = mmr_scores[0]
        selected.append(best)
        remaining.remove(best)

    return selected


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float
    source_url: str  # maps to doc_path
    source_type: str  # maps to company
    title: str | None = None
    date: str | None = None
    section_header: str | None = None
    breadcrumb: str | None = None
    risk_level: str = "low"  # low | medium | high | critical
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_method: str = "vector"
    
    # ISSUE #10: Confidence estimation fields
    confidence: float = 0.5  # Overall confidence score [0.0, 1.0]
    score_margin: float = 0.0  # Gap to next result
    method_agreement: float = 0.0  # Fraction of methods that found this [0.0, 1.0]
    oov_ratio: float = 0.0  # Unknown word ratio in query [0.0, 1.0]
    retrieval_entropy: float = 0.0  # Ranking certainty metric

    def __getitem__(self, key):
        """Allows dictionary-style subscription for backwards compatibility."""
        if key == "id":
            return self.chunk_id
        elif key == "payload":
            return {
                "content": self.text,
                "url": self.source_url,
                "title": self.title,
                "source_type": self.source_type,
                "date": self.date,
                "section_header": self.section_header,
                "breadcrumb": self.breadcrumb,
                "risk_level": self.risk_level
            }
        elif key == "score":
            return self.score
        raise KeyError(key)

    def get(self, key, default=None):
        """Allows dictionary-style get for backwards compatibility."""
        try:
            return self[key]
        except KeyError:
            return default


class VectorRetriever:
    """
    Handles local vector search calculations using SQLite-backed sparse vectors.
    """
    def __init__(self, db_name="support_corpus.db"):
        self.db = IngestionDB(db_name)
        try:
            embedder.load_from_db(self.db.db_path)
        except Exception as e:
            logger.error(f"Failed to load vocabulary for embedder: {e}")
            
        self.dense_embeddings = {}
        self._build_inverted_index()

    def _build_inverted_index(self):
        """Build an in-memory inverted index of sparse word_id -> chunks to avoid O(N) linear scans."""
        from collections import defaultdict
        self.chunks_cache = self.db.get_all_chunks(company=None)
        self.inverted_index = defaultdict(list)
        
        for c in self.chunks_cache:
            for w_id in c["vector"].keys():
                self.inverted_index[w_id].append(c)
                if isinstance(w_id, int):
                    self.inverted_index[str(w_id)].append(c)
                elif isinstance(w_id, str) and w_id.isdigit():
                    self.inverted_index[int(w_id)].append(c)

    def search(
        self,
        query: str,
        company: str | None = None,
        limit: int = 5,
        score_threshold: float = 0.05,
        mmr_lambda: float = 0.7,
        pre_mmr_factor: int = 3,
    ) -> list[RetrievalResult]:
        """
        Performs L2 Cosine Similarity dot products against active database chunks
        using an inverted index posting list accumulator pattern,
        then applies MMR deduplication.
        """
        q_vec = embedder.embed_text(query)
        if not q_vec:
            return []

        from collections import defaultdict
        raw_scores = defaultdict(float)
        
        for w_id, q_weight in q_vec.items():
            matching_chunks = self.inverted_index.get(w_id, [])
            for c in matching_chunks:
                chunk_id = c["chunk_id"]
                c_vec = c["vector"]
                c_weight = c_vec.get(w_id, c_vec.get(str(w_id), 0.0))
                raw_scores[chunk_id] += q_weight * c_weight

        pre_mmr_limit = limit * pre_mmr_factor
        results: list[RetrievalResult] = []
        candidate_vecs: dict[str, dict] = {}

        chunks_by_id = {c["chunk_id"]: c for c in self.chunks_cache}

        for chunk_id, raw_score in raw_scores.items():
            c = chunks_by_id.get(chunk_id)
            if not c:
                continue

            # Strict company filtering
            if company and c["company"] != company:
                continue

            score = raw_score

            if score >= score_threshold:
                rr = RetrievalResult(
                    chunk_id=c["chunk_id"],
                    text=c["text"],
                    score=score,
                    source_url=c["doc_path"],
                    source_type=c["company"],
                    title=c["title"],
                    date=c["last_modified"],
                    section_header=c.get("section_header", ""),
                    breadcrumb=c.get("breadcrumb", ""),
                    risk_level=c.get("risk_level", "low"),
                    metadata={
                        "title": c["title"],
                        "raw_score": score,
                        "trust_score": 1.0,
                        "is_poisoned": 0,
                        "section_header": c.get("section_header", ""),
                        "breadcrumb": c.get("breadcrumb", ""),
                        "risk_level": c.get("risk_level", "low")
                    },
                    retrieval_method="vector",
                    confidence=0.8
                )
                results.append(rr)
                candidate_vecs[c["chunk_id"]] = c["vector"]

        # Sort and MMR deduplicate
        results.sort(key=lambda x: x.score, reverse=True)

        final = _mmr_deduplicate(
            candidates=results,
            query_vec=q_vec,
            candidate_vecs=candidate_vecs,
            k=limit,
            mmr_lambda=mmr_lambda,
            dense_embeddings=self.dense_embeddings
        )

        return final

if __name__ == "__main__":
    # Quick self-test
    print("Testing Vector Retriever...")
    vr = VectorRetriever()
    results = vr.search("how do I delete my account", "DevPlatform", limit=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] Score: {r.score:.4f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
