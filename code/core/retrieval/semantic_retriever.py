#!/usr/bin/env python3
"""
MLE Hiring Challenge — Semantic Retriever using Dense Embeddings

Performs semantic search using sentence transformers (BERT-based embeddings)
to overcome vocabulary mismatch issues that lexical search (BM25/TF-IDF) cannot handle.

Example:
  Query: "My account was compromised"
  Corpus: "Unauthorized access procedures"
  
  BM25/TF-IDF: 0 similarity (no token overlap)
  Semantic: High similarity (semantic equivalence)
"""

import sys
import os
import logging
import json
from typing import Optional
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ingestion.database import IngestionDB
from retrieval.vector_retriever import RetrievalResult

logger = logging.getLogger(__name__)


class SemanticRetriever:
    """
    Dense semantic embedding-based retriever.
    Uses sentence-transformers for efficient local semantic search.
    """

    def __init__(self, db_name="support_corpus.db", model_name="all-MiniLM-L6-v2"):
        """
        Initialize semantic retriever.
        
        Args:
            db_name: SQLite database name.
            model_name: Sentence-transformers model ID.
        """
        self.db = IngestionDB(db_name)
        self.model_name = model_name
        
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading semantic model: {model_name}")
            self.model = SentenceTransformer(model_name)
            logger.info(f"Model loaded successfully. Embedding dim: {self.model.get_sentence_embedding_dimension()}")
        except ImportError:
            logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
            raise
        except Exception as e:
            logger.error(f"Failed to load semantic model: {e}")
            raise

        # Cache for precomputed embeddings (lazy-loaded)
        self._embedding_cache = {}
        self._cache_loaded = False

    def _get_embeddings_cache_path(self) -> Path:
        """Get path to cached embeddings."""
        cache_dir = Path(self.db.db_path).parent
        return cache_dir / f"semantic_embeddings_{self.model_name.replace('/', '_')}.json"

    def _load_or_compute_embeddings(self) -> dict:
        """
        Load embeddings from cache or compute from corpus.
        Returns: dict mapping chunk_id -> embedding list
        """
        if self._cache_loaded:
            return self._embedding_cache

        cache_path = self._get_embeddings_cache_path()
        
        # Try to load from cache
        if cache_path.exists():
            try:
                logger.info(f"Loading embeddings from cache: {cache_path}")
                with open(cache_path, 'r') as f:
                    cache = json.load(f)
                    self._embedding_cache = {k: v for k, v in cache.items()}
                    self._cache_loaded = True
                    logger.info(f"Loaded {len(self._embedding_cache)} cached embeddings")
                    return self._embedding_cache
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}. Recomputing...")

        # Compute embeddings from scratch
        logger.info("Computing semantic embeddings for all corpus chunks...")
        conn = self.db.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT chunk_id, content FROM chunks ORDER BY chunk_id
        """)
        
        chunk_texts = cursor.fetchall()
        conn.close()
        
        if not chunk_texts:
            logger.warning("No chunks found in database")
            self._cache_loaded = True
            return {}

        # Batch encode for efficiency
        chunk_ids = [cid for cid, _ in chunk_texts]
        texts = [text for _, text in chunk_texts]
        
        logger.info(f"Encoding {len(texts)} chunks...")
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=True)
        
        # Map chunk_id -> embedding
        for cid, emb in zip(chunk_ids, embeddings):
            self._embedding_cache[cid] = emb.tolist()
        
        # Save to cache for future runs
        try:
            logger.info(f"Saving embeddings to cache: {cache_path}")
            with open(cache_path, 'w') as f:
                json.dump(self._embedding_cache, f)
        except Exception as e:
            logger.warning(f"Failed to save embeddings cache: {e}")
        
        self._cache_loaded = True
        return self._embedding_cache

    def _cosine_similarity(self, vec1: list, vec2: list) -> float:
        """Compute cosine similarity between two vectors."""
        import numpy as np
        a = np.array(vec1)
        b = np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

    def search(
        self,
        query: str,
        company: Optional[str] = None,
        limit: int = 5,
        score_threshold: float = 0.3
    ) -> list[RetrievalResult]:
        """
        Semantic search using dense embeddings.
        
        Args:
            query: The support query text.
            company: Optional company filter (source_type).
            limit: Number of results to return.
            score_threshold: Minimum similarity score (0-1).
        
        Returns:
            List of RetrievalResult objects sorted by similarity.
        """
        # Encode query
        logger.debug(f"Encoding query: {query[:50]}...")
        query_embedding = self.model.encode(query)
        
        # Load corpus embeddings
        embeddings = self._load_or_compute_embeddings()
        
        if not embeddings:
            logger.warning("No embeddings available")
            return []
        
        # Search in database
        conn = self.db.get_connection()
        cursor = conn.cursor()
        
        # Build query
        if company:
            cursor.execute("""
                SELECT chunk_id, content, doc_path, source_type, title, date, 
                       section_header, breadcrumb, risk_level
                FROM chunks 
                WHERE source_type = ?
                ORDER BY chunk_id
            """, (company,))
        else:
            cursor.execute("""
                SELECT chunk_id, content, doc_path, source_type, title, date, 
                       section_header, breadcrumb, risk_level
                FROM chunks 
                ORDER BY chunk_id
            """)
        
        chunks = cursor.fetchall()
        conn.close()
        
        # Compute similarities
        results_with_scores = []
        for chunk in chunks:
            chunk_id = chunk[0]
            if chunk_id not in embeddings:
                continue
            
            chunk_emb = embeddings[chunk_id]
            similarity = self._cosine_similarity(query_embedding, chunk_emb)
            
            if similarity >= score_threshold:
                result = RetrievalResult(
                    chunk_id=chunk_id,
                    text=chunk[1],
                    score=similarity,
                    source_url=chunk[2],
                    source_type=chunk[3],
                    title=chunk[4],
                    date=chunk[5],
                    section_header=chunk[6],
                    breadcrumb=chunk[7],
                    risk_level=chunk[8],
                    retrieval_method="semantic"
                )
                results_with_scores.append(result)
        
        # Sort by score descending
        results_with_scores.sort(key=lambda r: r.score, reverse=True)
        
        logger.debug(f"Semantic search found {len(results_with_scores)} results, returning top {limit}")
        return results_with_scores[:limit]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Semantic Retriever...")
    sr = SemanticRetriever()
    
    # Test case: vocabulary mismatch
    query = "My account was compromised"
    results = sr.search(query, limit=3)
    
    print(f"\nQuery: {query}")
    print(f"Found {len(results)} results:")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] Score: {r.score:.4f} | Path: {r.source_url}")
        print(f"    Text: {repr(r.text[:100])}")
