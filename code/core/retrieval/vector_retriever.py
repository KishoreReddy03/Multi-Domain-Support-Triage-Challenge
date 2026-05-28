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


def _mmr_deduplicate(
    candidates: list,
    query_vec: dict,
    candidate_vecs: dict,  # chunk_id -> sparse vector
    k: int,
    mmr_lambda: float = 0.7,
) -> list:
    """
    Maximal Marginal Relevance selection.

    Iteratively selects the candidate that maximises:
        mmr_lambda * relevance_to_query - (1 - mmr_lambda) * max_similarity_to_selected

    Args:
        candidates:      Pre-sorted list of RetrievalResult objects (best first).
        query_vec:       Sparse TF-IDF vector for the query.
        candidate_vecs:  Map of chunk_id -> sparse vector for each candidate.
        k:               Number of results to return.
        mmr_lambda:      Trade-off between relevance (1.0) and diversity (0.0).

    Returns:
        List of up to k de-duplicated RetrievalResult objects.
    """
    if not candidates:
        return []

    selected: list = []
    selected_vecs: list[dict] = []
    remaining = list(candidates)

    while remaining and len(selected) < k:
        mmr_scores = []
        for r in remaining:
            r_vec = candidate_vecs.get(r.chunk_id, {})
            relevance = _sparse_cosine(query_vec, r_vec)
            if selected_vecs:
                max_sim = max(_sparse_cosine(r_vec, sv) for sv in selected_vecs)
            else:
                max_sim = 0.0
            mmr_score = mmr_lambda * relevance - (1 - mmr_lambda) * max_sim
            mmr_scores.append((mmr_score, r))

        # Pick the candidate with the highest MMR score
        mmr_scores.sort(key=lambda x: x[0], reverse=True)
        best_score, best = mmr_scores[0]
        selected.append(best)
        selected_vecs.append(candidate_vecs.get(best.chunk_id, {}))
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
        Performs L2 Cosine Similarity dot products against active database chunks,
        then applies MMR deduplication to ensure diverse, non-redundant results.

        Args:
            query:           The support query text.
            company:         Optional company filter ('DevPlatform', 'Claude', 'Visa').
            limit:           Maximum number of results AFTER deduplication.
            score_threshold: Minimum cosine similarity required.
            mmr_lambda:      MMR trade-off (0=max diversity, 1=max relevance). Default 0.7.
            pre_mmr_factor:  Retrieve `limit * pre_mmr_factor` candidates before MMR selection.
        Returns:
            List of RetrievalResult objects (de-duplicated, diverse).
        """
        # 1. Convert search query to unit sparse vector
        q_vec = embedder.embed_text(query)
        if not q_vec:
            return []

        # 2. Retrieve all active chunks (no hard company filter to handle miscategorisations)
        chunks = self.db.get_all_chunks(company=None)
        if not chunks:
            return []

        pre_mmr_limit = limit * pre_mmr_factor  # larger candidate pool for MMR to pick from
        results: list[RetrievalResult] = []
        candidate_vecs: dict[str, dict] = {}  # chunk_id -> sparse vector (for MMR)

        for c in chunks:
            # Enforce Retrieval-Layer Quarantine: skip poisoned chunks entirely
            is_poisoned = c.get("is_poisoned", 0)
            trust_score = c.get("trust_score", 1.0)
            if is_poisoned == 1 or trust_score < 0.5:
                logger.warning(
                    f"Quarantining poisoned chunk {c['chunk_id']} from {c['doc_path']} "
                    f"(trust_score={trust_score})"
                )
                continue

            # TF-IDF sparse L2 unit vector loaded from SQLite
            c_vec = c["vector"]

            # 3. Compute Cosine Similarity Dot Product
            score = 0.0
            for w_id, q_weight in q_vec.items():
                c_weight = c_vec.get(w_id, c_vec.get(str(w_id), 0.0))
                score += q_weight * c_weight

            # Soft relevance boost for matching company
            if company and c["company"] == company:
                score += 0.08

            if score >= score_threshold:
                # Use sanitised text so LLM never receives raw untrusted triggers
                sanitized_txt = c.get("sanitized_text", c["text"])
                rr = RetrievalResult(
                    chunk_id=c["chunk_id"],
                    text=sanitized_txt,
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
                        "trust_score": trust_score,
                        "is_poisoned": is_poisoned,
                        "section_header": c.get("section_header", ""),
                        "breadcrumb": c.get("breadcrumb", ""),
                        "risk_level": c.get("risk_level", "low")
                    },
                    retrieval_method="vector"
                )
                results.append(rr)
                candidate_vecs[c["chunk_id"]] = c_vec  # store raw vec for MMR

        # 4. Sort by score descending, take a generous pre-MMR candidate pool
        results.sort(key=lambda x: x.score, reverse=True)
        candidates = results[:pre_mmr_limit]

        # 5. MMR deduplication: select diverse, non-redundant top-k results
        final = _mmr_deduplicate(
            candidates=candidates,
            query_vec=q_vec,
            candidate_vecs=candidate_vecs,
            k=limit,
            mmr_lambda=mmr_lambda,
        )

        logger.debug(
            f"Vector search: {len(results)} above threshold, {len(candidates)} pre-MMR, "
            f"{len(final)} after MMR dedup (lambda={mmr_lambda})"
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
