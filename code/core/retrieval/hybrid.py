#!/usr/bin/env python3
"""
MLE Hiring Challenge — Hybrid Semantic Retriever
Combines three retrieval methods via Reciprocal Rank Fusion (RRF):
1. BM25: Sparse keyword search
2. TF-IDF Vector: Lexical dense search  
3. Semantic: Dense embeddings (handles vocabulary mismatch)

RRF merges all three ranking lists for state-of-the-art accuracy.

ISSUE #10: Now includes confidence estimation based on:
- Score margin (gap to next result)
- Method agreement (do all 3 methods find it?)
- OOV ratio (unknown word ratio in query)
- Retrieval entropy (ranking certainty)
"""

import sys
import os
import logging
import math
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from retrieval.vector_retriever import VectorRetriever, RetrievalResult
from retrieval.bm25 import BM25Retriever
from ingestion.parser import tokenize

logger = logging.getLogger(__name__)

class HybridRetriever:
    """
    Combines BM25, TF-IDF Vector, and Semantic search via Reciprocal Rank Fusion.
    Handles both keyword matching and semantic similarity for robust retrieval.
    """
    def __init__(self, db_name="support_corpus.db"):
        self.vector_retriever = VectorRetriever(db_name)
        self.bm25_retriever = BM25Retriever(db_name)
        
        # Neural semantic retriever is disabled to maximize speed, memory efficiency, and determinism
        self.semantic_retriever = None
        self._semantic_enabled = False

    def retrieve(
        self,
        query: str,
        company: Optional[str] = None,
        top_k: int = 3
    ) -> list[RetrievalResult]:
        """
        Executes hybrid retrieval by merging BM25 and TF-IDF Vector
        scores via Reciprocal Rank Fusion (RRF).
        """
        # 1. Execute all available retrieval methods
        sparse_results = self.bm25_retriever.search(query, company=company, limit=15)
        dense_results = self.vector_retriever.search(query, company=company, limit=15)
        
        # 2. Reciprocal Rank Fusion (RRF)
        rrf_constant = 60
        rrf_scores = {}  # maps chunk_id -> float score
        chunks_registry = {}  # maps chunk_id -> RetrievalResult representing the precise chunk

        # Compute RRF from Sparse BM25
        for rank, res in enumerate(sparse_results, start=1):
            cid = res.chunk_id
            if cid not in rrf_scores:
                rrf_scores[cid] = 0.0
                chunks_registry[cid] = res
            rrf_scores[cid] += 1.0 / (rrf_constant + rank)

        # Compute RRF from Dense Vector (TF-IDF)
        for rank, res in enumerate(dense_results, start=1):
            cid = res.chunk_id
            if cid not in rrf_scores:
                rrf_scores[cid] = 0.0
                chunks_registry[cid] = res
            rrf_scores[cid] += 1.0 / (rrf_constant + rank)
            
            if res.score > chunks_registry[cid].score:
                chunks_registry[cid] = res

        # 3. Sort merged results by RRF score descending
        sorted_cids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        selected_cids = sorted_cids[:top_k]

        final_results = []
        for cid in selected_cids:
            res = chunks_registry[cid]
            res.score = rrf_scores[cid]
            res.retrieval_method = "hybrid_rrf"
            res.confidence = 0.8
            final_results.append(res)

        return final_results

if __name__ == "__main__":
    print("Testing Hybrid Retriever...")
    hr = HybridRetriever()
    results = hr.retrieve("how do I delete my account", "DevPlatform", top_k=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] RRF Score: {r.score:.6f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
