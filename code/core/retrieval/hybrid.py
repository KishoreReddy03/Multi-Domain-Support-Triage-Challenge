#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Hybrid Retriever
Combines sparse keyword search (BM25) and dense similarity search (Vector)
using Reciprocal Rank Fusion (RRF) for state-of-the-art retrieval accuracy.
Completely local, offline, and zero-dependency.
"""

import sys
import os
import logging
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from retrieval.vector_retriever import VectorRetriever, RetrievalResult
from retrieval.bm25 import BM25Retriever

logger = logging.getLogger(__name__)

class HybridRetriever:
    """
    Combines sparse and dense search results using Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, db_name="support_corpus.db"):
        self.vector_retriever = VectorRetriever(db_name)
        self.bm25_retriever = BM25Retriever(db_name)

    def retrieve(
        self,
        query: str,
        company: Optional[str] = None,
        top_k: int = 3
    ) -> list[RetrievalResult]:
        """
        Executes hybrid retrieval by merging BM25 and Vector scores via RRF.
        
        Args:
            query: The support query text.
            company: Optional company filter.
            top_k: Number of final merged results to return.
        Returns:
            List of RetrievalResult objects.
        """
        # 1. Execute Sparse and Dense searches in parallel/sequence
        sparse_results = self.bm25_retriever.search(query, company=company, limit=15)
        dense_results = self.vector_retriever.search(query, company=company, limit=15)

        # 2. Reciprocal Rank Fusion (RRF) constants
        rrf_constant = 60
        rrf_scores = {}  # maps doc_path -> float score
        docs_registry = {}  # maps doc_path -> RetrievalResult representing the best chunk

        # Compute RRF from Sparse BM25
        for rank, res in enumerate(sparse_results, start=1):
            path = res.source_url
            if path not in rrf_scores:
                rrf_scores[path] = 0.0
                docs_registry[path] = res
            rrf_scores[path] += 1.0 / (rrf_constant + rank)

        # Compute RRF from Dense Vector
        for rank, res in enumerate(dense_results, start=1):
            path = res.source_url
            if path not in rrf_scores:
                rrf_scores[path] = 0.0
                docs_registry[path] = res
            rrf_scores[path] += 1.0 / (rrf_constant + rank)
            
            # If dense chunk has higher relevance score or contains more detailed chunk text,
            # override the registry so we pass the most relevant chunk text to the LLM!
            if res.score > docs_registry[path].score:
                docs_registry[path] = res

        # 3. Sort merged results by RRF score descending
        sorted_paths = sorted(rrf_scores.keys(), key=lambda p: rrf_scores[p], reverse=True)

        final_results = []
        for path in sorted_paths[:top_k]:
            merged_res = docs_registry[path]
            # Save the RRF score in metadata
            merged_res.score = rrf_scores[path]
            merged_res.retrieval_method = "hybrid_rrf"
            final_results.append(merged_res)

        return final_results

if __name__ == "__main__":
    print("Testing Hybrid Retriever...")
    hr = HybridRetriever()
    results = hr.retrieve("how do I delete my account", "DevPlatform", top_k=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] RRF Score: {r.score:.6f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
