#!/usr/bin/env python3
"""
MLE Hiring Challenge — Hybrid Semantic Retriever
Combines three retrieval methods via Reciprocal Rank Fusion (RRF):
1. BM25: Sparse keyword search
2. TF-IDF Vector: Lexical dense search  
3. Semantic: Dense embeddings (handles vocabulary mismatch)

RRF merges all three ranking lists for state-of-the-art accuracy.
"""

import sys
import os
import logging
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from retrieval.vector_retriever import VectorRetriever, RetrievalResult
from retrieval.bm25 import BM25Retriever
from retrieval.semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)

class HybridRetriever:
    """
    Combines BM25, TF-IDF Vector, and Semantic search via Reciprocal Rank Fusion.
    Handles both keyword matching and semantic similarity for robust retrieval.
    """
    def __init__(self, db_name="support_corpus.db"):
        self.vector_retriever = VectorRetriever(db_name)
        self.bm25_retriever = BM25Retriever(db_name)
        
        # Initialize semantic retriever (lazy loads embeddings on first search)
        try:
            self.semantic_retriever = SemanticRetriever(db_name)
            self._semantic_enabled = True
        except Exception as e:
            logger.warning(f"Semantic retriever initialization failed: {e}. Falling back to BM25+Vector.")
            self.semantic_retriever = None
            self._semantic_enabled = False

    def retrieve(
        self,
        query: str,
        company: Optional[str] = None,
        top_k: int = 3
    ) -> list[RetrievalResult]:
        """
        Executes hybrid retrieval by merging BM25, TF-IDF Vector, and Semantic 
        scores via Reciprocal Rank Fusion (RRF).
        
        Args:
            query: The support query text.
            company: Optional company filter.
            top_k: Number of final merged results to return.
        Returns:
            List of RetrievalResult objects.
        """
        # 1. Execute all available retrieval methods
        sparse_results = self.bm25_retriever.search(query, company=company, limit=15)
        dense_results = self.vector_retriever.search(query, company=company, limit=15)
        
        semantic_results = []
        if self._semantic_enabled:
            try:
                semantic_results = self.semantic_retriever.search(query, company=company, limit=15)
            except Exception as e:
                logger.warning(f"Semantic search failed: {e}. Continuing with BM25+Vector only.")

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

        # Compute RRF from Dense Vector (TF-IDF)
        for rank, res in enumerate(dense_results, start=1):
            path = res.source_url
            if path not in rrf_scores:
                rrf_scores[path] = 0.0
                docs_registry[path] = res
            rrf_scores[path] += 1.0 / (rrf_constant + rank)
            
            if res.score > docs_registry[path].score:
                docs_registry[path] = res

        # Compute RRF from Semantic search
        for rank, res in enumerate(semantic_results, start=1):
            path = res.source_url
            if path not in rrf_scores:
                rrf_scores[path] = 0.0
                docs_registry[path] = res
            rrf_scores[path] += 1.0 / (rrf_constant + rank)
            
            if res.score > docs_registry[path].score:
                docs_registry[path] = res

        # 3. Sort merged results by RRF score descending
        sorted_paths = sorted(rrf_scores.keys(), key=lambda p: rrf_scores[p], reverse=True)

        final_results = []
        for path in sorted_paths[:top_k]:
            merged_res = docs_registry[path]
            # Save the RRF score in metadata
            merged_res.score = rrf_scores[path]
            merged_res.retrieval_method = "hybrid_rrf_semantic"
            final_results.append(merged_res)

        return final_results

if __name__ == "__main__":
    print("Testing Hybrid Retriever...")
    hr = HybridRetriever()
    results = hr.retrieve("how do I delete my account", "DevPlatform", top_k=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] RRF Score: {r.score:.6f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
