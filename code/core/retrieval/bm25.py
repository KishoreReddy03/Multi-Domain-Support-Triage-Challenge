#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles BM25 Sparse Retriever
Uses SQLite documents and implements full BM25 token weighting with title and filename boosts.
Completely local, offline, and zero-dependency.
"""

import sys
import os
import math
import logging
from collections import Counter
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ingestion.database import IngestionDB
from ingestion.parser import tokenize
from retrieval.vector_retriever import RetrievalResult

logger = logging.getLogger(__name__)

class BM25Retriever:
    """
    First-principles BM25 sparse keyword search engine.
    """
    def __init__(self, db_name="support_corpus.db"):
        self.db = IngestionDB(db_name)
        self.k1 = 1.5
        self.b = 0.75

    def search(
        self,
        query: str,
        company: Optional[str] = None,
        limit: int = 5
    ) -> list[RetrievalResult]:
        """
        Search documents in SQLite using BM25.
        
        Args:
            query: The search query string.
            company: Optional company filter.
            limit: Maximum retrieval count.
        Returns:
            List of RetrievalResult objects.
        """
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # 1. Fetch documents globally (ignoring hard filters to handle miscategorizations)
        documents = self.db.get_all_documents(company=None)
        if not documents:
            return []

        N = len(documents)
        
        # 2. Tokenize and index documents in-memory
        parsed_docs = []
        doc_freqs = Counter()
        all_tokens_count = 0

        for d in documents:
            # Enforce Retrieval-Layer Quarantine: skip untrusted or quarantined documents
            if d.get("safety_flag", 0) == 2 or d.get("trust_level", "trusted") == "untrusted":
                logger.warning(f"Quarantining poisoned document in BM25: {d['path']}")
                continue

            body_tokens = tokenize(d["content"])
            title_tokens = tokenize(d["title"])
            file_tokens = tokenize(os.path.basename(d["path"]).replace("-", " "))
            
            # Form unified tokens list with title/filename multiplier boosts
            combined_tokens = body_tokens + title_tokens * 3 + file_tokens * 5
            doc_len = len(combined_tokens)
            all_tokens_count += doc_len
            
            unique_terms = set(combined_tokens)
            for term in unique_terms:
                doc_freqs[term] += 1
                
            parsed_docs.append({
                "record": d,
                "tokens": combined_tokens,
                "length": doc_len,
                "counts": Counter(combined_tokens)
            })

        avg_doc_len = all_tokens_count / N if N > 0 else 1.0

        # 3. Calculate BM25 scores
        scored_results = []
        for p_doc in parsed_docs:
            score = 0.0
            doc_len = p_doc["length"]
            term_counts = p_doc["counts"]
            
            for term in query_tokens:
                df = doc_freqs.get(term, 0)
                if df == 0:
                    continue
                
                # Smoothed BM25 IDF
                idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
                
                tf = term_counts[term]
                num = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avg_doc_len))
                
                score += idf * (num / denom)

            # Metadata exact-word boosts
            title_lower = p_doc["record"]["title"].lower()
            path_lower = p_doc["record"]["path"].lower()
            for term in query_tokens:
                if term in title_lower:
                    score += 1.5
                if term in path_lower:
                    score += 2.5

            # Apply soft relevance boost if the document matches the query company
            doc_company = p_doc["record"]["company"]
            if company and doc_company == company:
                score += 3.0

            if score > 0.0:
                scored_results.append((p_doc["record"], score))

        # Sort by score descending
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        # 4. Map to unified RetrievalResult objects
        results = []
        for doc, score in scored_results[:limit]:
            sanitized_body = doc.get("sanitized_content", doc["content"])
            results.append(
                RetrievalResult(
                    chunk_id=f"doc_{hash(doc['path'])}",
                    text=sanitized_body,
                    score=score,
                    source_url=doc["path"],
                    source_type=doc["company"],
                    title=doc["title"],
                    date=doc["last_modified"],
                    section_header="",
                    breadcrumb=doc["title"],
                    metadata={
                        "title": doc["title"]
                    },
                    retrieval_method="bm25"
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
