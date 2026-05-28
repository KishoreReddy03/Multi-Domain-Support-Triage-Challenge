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
        
        ISSUE #10: Also computes confidence metrics:
        - score_margin: Gap to next result
        - method_agreement: How many methods found this?
        - oov_ratio: Unknown word ratio in query
        - retrieval_entropy: Ranking certainty
        
        Args:
            query: The support query text.
            company: Optional company filter.
            top_k: Number of final merged results to return.
        Returns:
            List of RetrievalResult objects with confidence metrics.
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
        for i, path in enumerate(sorted_paths[:top_k]):
            merged_res = docs_registry[path]
            # Save the RRF score in metadata
            merged_res.score = rrf_scores[path]
            merged_res.retrieval_method = "hybrid_rrf_semantic"
            
            # ISSUE #10: Compute confidence metrics for each result
            # Score margin: gap to next result (higher = more confident)
            if i + 1 < len(sorted_paths):
                next_score = rrf_scores[sorted_paths[i + 1]]
                merged_res.score_margin = merged_res.score - next_score
            else:
                merged_res.score_margin = merged_res.score  # Last result
            
            # Method agreement: how many retrieval methods found this doc?
            agreement_count = 0
            if any(r.source_url == path for r in sparse_results):
                agreement_count += 1
            if any(r.source_url == path for r in dense_results):
                agreement_count += 1
            if any(r.source_url == path for r in semantic_results):
                agreement_count += 1
            
            merged_res.method_agreement = agreement_count / 3.0
            
            # OOV ratio: proportion of unknown words in query
            try:
                _, oov_ratio = self.vector_retriever.embedder.embed_text_with_confidence(query)
                merged_res.oov_ratio = oov_ratio
            except Exception:
                merged_res.oov_ratio = 0.0
            
            # Entropy: ranking certainty (penalize if top-1 not clearly dominant)
            if len(sorted_paths) > 1:
                top_score = rrf_scores[sorted_paths[0]]
                total_entropy = 0.0
                for other_path in sorted_paths[:3]:
                    score = rrf_scores[other_path]
                    ratio = score / top_score if top_score > 0 else 0.0
                    if ratio > 0:
                        total_entropy -= ratio * math.log(ratio + 1e-6)
                merged_res.retrieval_entropy = total_entropy
            else:
                merged_res.retrieval_entropy = 0.0
            
            # Final confidence: combine all signals (Bayesian)
            merged_res.confidence = self._compute_confidence(
                score=merged_res.score,
                margin=merged_res.score_margin,
                agreement=merged_res.method_agreement,
                oov_ratio=merged_res.oov_ratio,
                entropy=merged_res.retrieval_entropy
            )
            
            final_results.append(merged_res)

        return final_results
    
    @staticmethod
    def _compute_confidence(score, margin, agreement, oov_ratio, entropy):
        """
        Bayesian confidence estimation combining multiple signals.
        
        Returns: float in [0.0, 1.0] representing retrieval confidence.
        """
        # Base confidence from score (normalized to [0, 1])
        base = min(score, 1.0)
        
        # Margin bonus (clear winner)
        margin_bonus = 0.1 * min(margin / 0.5, 1.0)  # Up to +0.1
        
        # Agreement bonus (consensus from multiple methods)
        agreement_bonus = 0.15 * agreement  # Up to +0.15
        
        # OOV penalty (unknown terms reduce confidence)
        oov_penalty = -0.2 * oov_ratio  # Up to -0.2
        
        # Entropy penalty (uncertain ranking)
        entropy_penalty = -0.1 * min(entropy, 1.0)  # Up to -0.1
        
        confidence = base + margin_bonus + agreement_bonus + oov_penalty + entropy_penalty
        
        return max(0.0, min(1.0, confidence))

if __name__ == "__main__":
    print("Testing Hybrid Retriever...")
    hr = HybridRetriever()
    results = hr.retrieve("how do I delete my account", "DevPlatform", top_k=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] RRF Score: {r.score:.6f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
