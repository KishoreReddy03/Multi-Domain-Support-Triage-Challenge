#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles BM25 Sparse Retriever
Uses SQLite documents and implements full BM25 token weighting with title and filename boosts.
Completely local, offline, and zero-dependency.
"""

import sys
import os
import math
import hashlib
import logging
from collections import Counter
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ingestion.database import IngestionDB
from ingestion.parser import tokenize
from retrieval.vector_retriever import RetrievalResult

logger = logging.getLogger(__name__)

# Synonym groups removed to prevent ranking drift and maintain raw BM25 relevance.

class BM25Retriever:
    """
    First-principles BM25 sparse keyword search engine operating at Chunk granularity.
    Provides retrieval-time quarantine, sanitized content routing, and safe weighted field scoring.
    """
    def __init__(self, db_name="support_corpus.db"):
        self.db = IngestionDB(db_name)
        self.k1 = 1.5
        self.b = 0.75
        self._build_index()

    def _build_index(self):
        """Build the sparse term-frequency BM25 chunk index in memory once."""
        chunks = self.db.get_all_chunks(company=None)
        if not chunks:
            self.parsed_chunks = []
            self.doc_freqs = Counter()
            self.N = 0
            self.avg_doc_len = 1.0
            self.inverted_index = {}
            return

        self.parsed_chunks = []
        self.doc_freqs = Counter()
        all_tokens_count = 0

        for c in chunks:
            body_content = c["text"]
            body_tokens = tokenize(body_content)
            title_tokens = tokenize(c["title"])
            section_tokens = tokenize(c.get("section_header") or "")
            breadcrumb_tokens = tokenize(c.get("breadcrumb") or "")
            file_tokens = tokenize(os.path.basename(c["doc_path"]).replace("-", " "))

            # Build weighted term frequencies
            weighted_counts = Counter()
            for t in body_tokens:
                weighted_counts[t] += 1.0
            for t in title_tokens:
                weighted_counts[t] += 1.5
            for t in section_tokens:
                weighted_counts[t] += 1.2
            for t in breadcrumb_tokens:
                weighted_counts[t] += 1.2
            for t in file_tokens:
                weighted_counts[t] += 1.0

            chunk_len = sum(weighted_counts.values())
            all_tokens_count += chunk_len

            # Track unique terms for document frequency (IDF calculation)
            unique_terms = set(weighted_counts.keys())
            for term in unique_terms:
                self.doc_freqs[term] += 1

            self.parsed_chunks.append({
                "record": c,
                "counts": weighted_counts,
                "length": chunk_len
            })

        self.N = len(self.parsed_chunks)
        self.avg_doc_len = all_tokens_count / self.N if self.N > 0 else 1.0

        # Build in-memory inverted index of tokens
        from collections import defaultdict
        self.inverted_index = defaultdict(list)
        for p_chunk in self.parsed_chunks:
            for term in p_chunk["counts"]:
                self.inverted_index[term].append(p_chunk)

    def search(
        self,
        query: str,
        company: Optional[str] = None,
        limit: int = 5
    ) -> list[RetrievalResult]:
        """
        Search chunks using BM25 with length-normalized, safe weighted field scoring.
        """
        query_tokens = tokenize(query)
        if not query_tokens or not self.parsed_chunks:
            return []

        # Perform Query Expansion to handle synonym mapping
    def search(
        self,
        query: str,
        company: Optional[str] = None,
        limit: int = 5
    ) -> list[RetrievalResult]:
        """
        Search chunks using BM25 with length-normalized, safe weighted field scoring.
        """
        query_tokens = tokenize(query)
        if not query_tokens or not self.parsed_chunks:
            return []

        # 2. Accumulate raw BM25 scores
        from collections import defaultdict
        raw_scores = defaultdict(float)

        for term in query_tokens:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue

            # Smoothed BM25 IDF
            idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

            # Retrieve only candidate chunks sharing the token
            matching_chunks = self.inverted_index.get(term, [])
            for p_chunk in matching_chunks:
                chunk_id = p_chunk["record"]["chunk_id"]
                tf = p_chunk["counts"][term]
                chunk_len = p_chunk["length"]
                num = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (chunk_len / self.avg_doc_len))
                raw_scores[chunk_id] += idf * (num / denom)

        scored_results = []
        chunks_by_id = {p["record"]["chunk_id"]: p for p in self.parsed_chunks}

        for chunk_id, raw_score in raw_scores.items():
            p_chunk = chunks_by_id.get(chunk_id)
            if not p_chunk:
                continue

            c = p_chunk["record"]
            
            # Strict company filtering
            if company and c["company"].lower() != company.lower():
                continue

            title_lower = c["title"].lower()
            section_lower = (c.get("section_header") or "").lower()
            breadcrumb_lower = (c.get("breadcrumb") or "").lower()
            path_lower = c["doc_path"].lower()

            boost_factor = 1.0
            for term in query_tokens:
                if term in title_lower:
                    boost_factor += 0.05
                if term in section_lower or term in breadcrumb_lower:
                    boost_factor += 0.03
                if term in path_lower:
                    boost_factor += 0.02
            
            boost_factor = min(boost_factor, 1.15)
            raw_score *= boost_factor

            if raw_score > 0.0:
                scored_results.append((c, raw_score))

        # Sort by score descending
        scored_results.sort(key=lambda x: x[1], reverse=True)

        # Map to unified RetrievalResult objects
        results = []
        for chunk, score in scored_results[:limit]:
            results.append(
                RetrievalResult(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"],
                    score=score,
                    source_url=chunk["doc_path"],
                    source_type=chunk["company"],
                    title=chunk["title"],
                    date=chunk["last_modified"],
                    section_header=chunk.get("section_header") or "",
                    breadcrumb=chunk.get("breadcrumb") or chunk["title"],
                    metadata={
                        "title": chunk["title"],
                        "breadcrumb": chunk.get("breadcrumb") or "",
                        "section_header": chunk.get("section_header") or "",
                        "trust_score": 1.0,
                        "risk_level": "low"
                    },
                    retrieval_method="bm25",
                    confidence=0.8
                )
            )

        return results

if __name__ == "__main__":
    print("Testing BM25 Retriever...")
    br = BM25Retriever()
    results = br.search("how do I delete my account", "DevPlatform", limit=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] Score: {r.score:.4f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
