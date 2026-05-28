#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Vector Retriever
Performs high-performance Cosine Similarity vector search on local SQLite chunks
using unit-length TF-IDF sparse embeddings with zero external server dependencies.
"""

import sys
import os
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ingestion.database import IngestionDB
from ingestion.embedder import embedder

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float
    source_url: str  # maps to doc_path
    source_type: str  # maps to company
    title: Optional[str] = None
    date: Optional[str] = None
    section_header: Optional[str] = None
    breadcrumb: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_method: str = "vector"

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
                "breadcrumb": self.breadcrumb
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
        company: Optional[str] = None,
        limit: int = 5,
        score_threshold: float = 0.05
    ) -> list[RetrievalResult]:
        """
        Performs L2 Cosine Similarity dot products against active database chunks.
        
        Args:
            query: The support query text.
            company: Optional company filter ('DevPlatform', 'Claude', 'Visa').
            limit: Maximum retrieval count.
            score_threshold: Minimum cosine similarity required.
        Returns:
            List of RetrievalResult objects.
        """
        # 1. Convert search query to unit sparse vector
        # This resolves to: {word_id: weight}
        q_vec = embedder.embed_text(query)
        if not q_vec:
            return []

        # 2. Retrieve all active chunks globally (ignoring hard filters to handle miscategorizations)
        chunks = self.db.get_all_chunks(company=None)
        if not chunks:
            return []

        results = []
        for c in chunks:
            # Enforce Retrieval-Layer Quarantine: skip poisoned chunks entirely
            is_poisoned = c.get("is_poisoned", 0)
            trust_score = c.get("trust_score", 1.0)
            if is_poisoned == 1 or trust_score < 0.5:
                logger.warning(f"Quarantining poisoned chunk {c['chunk_id']} from {c['doc_path']} (score: {trust_score})")
                continue

            # TF-IDF sparse L2 unit vector loaded from SQLite JSON
            c_vec = c["vector"]
            
            # 3. Compute Cosine Similarity Dot Product
            # Lookup word_id as integer (binary format) or fall back to string lookup (JSON backward compatibility)
            score = 0.0
            for w_id, q_weight in q_vec.items():
                c_weight = c_vec.get(w_id, c_vec.get(str(w_id), 0.0))
                score += q_weight * c_weight
            
            # Apply direct boost multipliers if query words appear in document title or path
            title_lower = c["title"].lower()
            path_lower = c["doc_path"].lower()
            query_lower = query.lower()
            
            # Apply soft relevance boost if the chunk matches the target company
            if company and c["company"] == company:
                score += 0.08

            if score >= score_threshold:
                # Use sanitized text to ensure LLM never receives raw untrusted triggers
                sanitized_txt = c.get("sanitized_text", c["text"])
                results.append(
                    RetrievalResult(
                        chunk_id=c["chunk_id"],
                        text=sanitized_txt,
                        score=score,
                        source_url=c["doc_path"],
                        source_type=c["company"],
                        title=c["title"],
                        date=c["last_modified"],
                        section_header=c.get("section_header", ""),
                        breadcrumb=c.get("breadcrumb", ""),
                        metadata={
                            "title": c["title"],
                            "raw_score": score,
                            "trust_score": trust_score,
                            "is_poisoned": is_poisoned,
                            "section_header": c.get("section_header", ""),
                            "breadcrumb": c.get("breadcrumb", "")
                        },
                        retrieval_method="vector"
                    )
                )

        # Sort by score descending and limit results
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]

if __name__ == "__main__":
    # Quick self-test
    print("Testing Vector Retriever...")
    vr = VectorRetriever()
    results = vr.search("how do I delete my account", "DevPlatform", limit=2)
    for i, r in enumerate(results):
        print(f"\n[{i+1}] Score: {r.score:.4f} | Path: {r.source_url} | Title: {r.title}")
        print(f"    Text: {repr(r.text[:120])}")
