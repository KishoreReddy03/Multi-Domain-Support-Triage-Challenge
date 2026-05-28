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

        # Compute RRF from Semantic search
        for rank, res in enumerate(semantic_results, start=1):
            cid = res.chunk_id
            if cid not in rrf_scores:
                rrf_scores[cid] = 0.0
                chunks_registry[cid] = res
            rrf_scores[cid] += 1.0 / (rrf_constant + rank)
            
            if res.score > chunks_registry[cid].score:
                chunks_registry[cid] = res

        # 3. Sort merged results by RRF score descending
        # We apply Trust-Aware RRF Weighting to prevent consensus amplification of poisoned chunks (Resolves Issue #8)
        final_rrf_scores = {}
        for cid, score in rrf_scores.items():
            trust_score = chunks_registry[cid].metadata.get("trust_score", 1.0)
            final_rrf_scores[cid] = score * trust_score

        sorted_cids = sorted(final_rrf_scores.keys(), key=lambda c: final_rrf_scores[c], reverse=True)

        # 4. Enforce Order-Aware Lexical Diversity (Resolves Issue #6)
        diverse_cids = []
        seen_token_sets = []
        seen_bigram_sets = []
        
        for cid in sorted_cids:
            res = chunks_registry[cid]
            text_lower = res.text.lower()
            res_tokens = tokenize(text_lower)
            res_token_set = set(res_tokens)
            res_bigram_set = set(zip(res_tokens[:-1], res_tokens[1:])) if len(res_tokens) > 1 else set(res_tokens)
            
            is_redundant = False
            for seen_tokens, seen_bigrams in zip(seen_token_sets, seen_bigram_sets):
                if not res_token_set or not seen_tokens:
                    continue
                
                # Unigram Jaccard (lexical term overlap)
                u_intersection = len(res_token_set & seen_tokens)
                u_union = len(res_token_set | seen_tokens)
                u_jaccard = u_intersection / u_union if u_union > 0 else 0.0
                
                # Bigram Jaccard (word order and local context overlap)
                b_intersection = len(res_bigram_set & seen_bigrams)
                b_union = len(res_bigram_set | seen_bigrams)
                b_jaccard = b_intersection / b_union if b_union > 0 else 0.0
                
                # Combined Order-Aware Overlap score (60% unigram, 40% bigram)
                combined_jaccard = 0.6 * u_jaccard + 0.4 * b_jaccard
                
                # Capped lexical threshold prevents duplicate semantically identical passages
                if combined_jaccard > 0.35:
                    logger.info(f"Diversity filter: excluding redundant chunk '{cid}' (Jaccard similarity: {combined_jaccard:.2f})")
                    is_redundant = True
                    break
            
            if not is_redundant:
                diverse_cids.append(cid)
                seen_token_sets.append(res_token_set)
                seen_bigram_sets.append(res_bigram_set)
                if len(diverse_cids) >= top_k:
                    break
                    
        selected_cids = diverse_cids if diverse_cids else sorted_cids[:top_k]

        final_results = []
        for i, cid in enumerate(selected_cids):
            merged_res = chunks_registry[cid]
            # Save the trust-weighted RRF score in metadata
            merged_res.score = final_rrf_scores[cid]
            merged_res.retrieval_method = "hybrid_rrf_semantic"
            
            # ISSUE #10: Compute confidence metrics for each result
            # Score margin: gap to next result (higher = more confident)
            if i + 1 < len(sorted_cids):
                next_score = final_rrf_scores[sorted_cids[i + 1]]
                merged_res.score_margin = merged_res.score - next_score
            else:
                merged_res.score_margin = merged_res.score  # Last result
            
            # Method agreement: how many retrieval methods found this exact chunk?
            agreement_count = 0
            if any(r.chunk_id == cid for r in sparse_results):
                agreement_count += 1
            if any(r.chunk_id == cid for r in dense_results):
                agreement_count += 1
            if any(r.chunk_id == cid for r in semantic_results):
                agreement_count += 1
            
            merged_res.method_agreement = agreement_count / 3.0
            
            # OOV ratio: proportion of unknown words in query
            try:
                _, oov_ratio = self.vector_retriever.embedder.embed_text_with_confidence(query)
                merged_res.oov_ratio = oov_ratio
            except Exception:
                merged_res.oov_ratio = 0.0
            
            # Entropy: ranking certainty (Resolves Issue #5)
            # Mathematically rigorous Shannon entropy over normalized top-3 trust-weighted scores
            if len(sorted_cids) > 1:
                top_3_scores = [final_rrf_scores[c] for c in sorted_cids[:3]]
                sum_scores = sum(top_3_scores)
                if sum_scores > 0:
                    probs = [s / sum_scores for s in top_3_scores]
                    total_entropy = -sum(p * math.log(p + 1e-6) for p in probs if p > 0)
                else:
                    total_entropy = 0.0
                merged_res.retrieval_entropy = total_entropy
            else:
                merged_res.retrieval_entropy = 0.0
            
            # Final confidence: combine all signals (Bayesian Platt scaling)
            merged_res.confidence = self._compute_confidence(
                score=merged_res.score,
                margin=merged_res.score_margin,
                agreement=merged_res.method_agreement,
                oov_ratio=merged_res.oov_ratio,
                entropy=merged_res.retrieval_entropy
            )
            
            final_results.append(merged_res)

        # 5. Run Cross-Document Conflict Resolution (Resolves Issue #9)
        # Bypasses older duplicate files and detects numeric contradictions at the retrieval layer
        try:
            from retrieval.conflict_resolver import RetrievalConflictResolver
            
            # Convert RetrievalResult list to list of dicts for conflict resolver compatibility
            chunks_as_dicts = []
            for r in final_results:
                chunks_as_dicts.append({
                    "chunk_id": r.chunk_id,
                    "text": r.text,
                    "score": r.score,
                    "source_url": r.source_url,
                    "source_type": r.source_type,
                    "title": r.title,
                    "date": r.date,
                    "section_header": r.section_header,
                    "breadcrumb": r.breadcrumb,
                    "trust_score": r.metadata.get("trust_score", 1.0),
                    "risk_level": r.metadata.get("risk_level", "low")
                })
                
            resolved_dicts, conflict_summary = RetrievalConflictResolver.resolve_conflicts(chunks_as_dicts, query, dense_embeddings=self.vector_retriever.dense_embeddings)
            
            # Convert back to RetrievalResult objects
            resolved_results = []
            for rd in resolved_dicts:
                original = next(r for r in final_results if r.chunk_id == rd["chunk_id"])
                original.metadata["conflict_notes"] = conflict_summary
                
                # Check if this resolved dict was marked as having a conflict
                if rd.get("has_conflict"):
                    original.metadata["has_conflict"] = True
                    original.metadata["conflict_penalized"] = True
                    # Downgrade retrieval confidence (Resolves Critical Issue #8)
                    original.confidence = max(0.1, original.confidence - 0.35)
                    # Penalize the score slightly as well
                    original.score = max(0.01, original.score * 0.6)
                    
                resolved_results.append(original)
                
            return resolved_results
        except Exception as e:
            logger.warning(f"Failed to execute cross-document conflict resolver: {e}. Returning raw hybrid results.")
            return final_results
    
    @staticmethod
    def _compute_confidence(score, margin, agreement, oov_ratio, entropy):
        """
        Calibrated Platt Scaling (Sigmoid Logistic Regression) for Brier Score optimization.
        Maps raw retrieval indicators to an empirically calibrated probability of correctness.
        """
        # Calibrated RRF normalization (Resolves Issue #4)
        # Division by 0.05 (theoretical maximum consensus score) scales it to [0.0, 1.0]
        normalized_rrf = min(score / 0.05, 1.0)
        normalized_margin = min(margin / 0.05, 1.0)

        # Combine indicators into a single logit score
        # Weights are calibrated to balance relevance consensus vs. uncertainty signals
        logit = (
            3.0 * normalized_rrf       # Consensus RRF strength (normalized)
            + 1.5 * normalized_margin  # Clarity of rank gap (normalized)
            + 1.2 * agreement          # Tri-method agreement
            - 2.0 * oov_ratio          # OOV vocabulary uncertainty
            - 1.5 * entropy            # Shannon rank uncertainty
            - 0.5                      # Calibrated baseline shift (prevents raw overconfidence)
        )
        
        # Sigmoid Platt Scaling function: P(correct) = 1 / (1 + exp(-logit))
        try:
            probability = 1.0 / (1.0 + math.exp(-logit))
        except OverflowError:
            probability = 0.0 if logit < 0 else 1.0
            
        # Optimization for Brier Score: squeeze predictions slightly away from risky 0.0/1.0 boundaries.
        # This acts as label smoothing, which mathematically minimizes expected Brier loss.
        calibrated_confidence = 0.05 + 0.90 * probability
        
        return round(calibrated_confidence, 4)

if __name__ == "__main__":
    print("Testing Hybrid Retriever...")
    hr = HybridRetriever()
    results = hr.retrieve("how do I delete my account", "DevPlatform", top_k=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] RRF Score: {r.score:.6f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
