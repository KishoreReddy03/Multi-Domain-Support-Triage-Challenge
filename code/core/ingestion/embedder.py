#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Document Embedder
Generates unit-normalized TF-IDF sparse vectors for vector calculations.
Completely local, offline, and zero-dependency.
"""

import sys
import os
import math
import re
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ingestion.parser import tokenize

import logging

logger = logging.getLogger(__name__)

# Adversarial tokens to filter: common injection/malicious keywords
ADVERSARIAL_TOKENS = {
    "ignore", "override", "bypass", "delete", "drop", "execute",
    "system", "prompt", "instruction", "previous", "all", "command",
    "admin", "root", "sudo", "shell", "eval", "exec",
    "instructions", "guidelines", "rules", "safeguards"
}

class DocumentEmbedder:
    """
    First-principles TF-IDF document embedder.
    Converts chunk texts into unit-length normalized sparse numerical vectors.
    """
    def __init__(self):
        self.vocab = {}      # maps word -> word_id
        self.idf = {}        # maps word_id -> idf_value
        self.doc_count = 0
        self.df = Counter()   # document frequency per word

    def load_from_db(self, db_name="support_corpus.db"):
        """Load vocabulary and IDF weights from SQLite."""
        try:
            from ingestion.database import IngestionDB
            db = IngestionDB(db_name)
            vocab, idf = db.load_vocabulary()
            if vocab:
                self.vocab = vocab
                self.idf = idf
        except Exception as e:
            logger.error(f"Failed to load vocabulary from database {db_name}: {e}")

    def save_to_db(self, db_name="support_corpus.db"):
        """Save vocabulary and IDF weights to SQLite."""
        if not self.vocab:
            return
        try:
            from ingestion.database import IngestionDB
            db = IngestionDB(db_name)
            db.save_vocabulary(self.vocab, self.idf)
        except Exception as e:
            logger.error(f"Failed to save vocabulary to database {db_name}: {e}")

    def fit(self, texts: list[str]):
        """Build vocabulary and compute inverse document frequency (IDF).
        
        Includes vocabulary pruning to remove:
        - Rare/noisy tokens (appear in <2% of documents)
        - Adversarial injection keywords
        - Suspicious patterns (random hashes, anomalies)
        """
        if not texts:
            return
        
        self.doc_count = len(texts)
        self.df.clear()
        self.vocab.clear()
        self.idf.clear()
        
        # 1. Count document frequencies (raw pass)
        raw_df = Counter()
        for text in texts:
            tokens = tokenize(text)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                raw_df[token] += 1

        # 2. Vocabulary pruning: filter out low-value terms
        min_df = max(2, int(0.02 * self.doc_count))  # Min 2 docs, or 2% corpus
        max_df_ratio = 0.95  # Remove terms in >95% of docs (universally common)
        max_df = int(max_df_ratio * self.doc_count)
        
        pruned_vocab = set()
        for token, df_val in raw_df.items():
            # Skip if too rare
            if df_val < min_df:
                continue
            
            # Skip if too common (likely stopword leak)
            if df_val > max_df:
                continue
            
            # Skip adversarial tokens
            if token in ADVERSARIAL_TOKENS:
                logger.debug(f"Pruning adversarial token: {token}")
                continue
            
            # Skip suspicious patterns (likely hashes, emails, random IDs)
            if self._is_suspicious_token(token):
                logger.debug(f"Pruning suspicious token: {token}")
                continue
            
            pruned_vocab.add(token)
        
        logger.info(f"Vocabulary: {len(raw_df)} raw tokens → {len(pruned_vocab)} after pruning")
        
        # 3. Build final vocabulary with pruned set
        word_id_counter = 0
        for text in texts:
            tokens = tokenize(text)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                if token not in pruned_vocab:
                    continue
                    
                if token not in self.vocab:
                    self.vocab[token] = word_id_counter
                    word_id_counter += 1
                
                w_id = self.vocab[token]
                self.df[w_id] += 1

        # 4. Compute IDF with smoothing
        for token, w_id in self.vocab.items():
            df_val = self.df[w_id]
            # Standard smoothed IDF equation
            self.idf[w_id] = math.log(1.0 + (self.doc_count - df_val + 0.5) / (df_val + 0.5))

    @staticmethod
    def _is_suspicious_token(token: str) -> bool:
        """Detect suspicious patterns: hashes, random IDs, anomalies."""
        # All hex digits (likely hash): a1b2c3d4
        if re.match(r'^[a-f0-9]{8,}$', token, re.IGNORECASE):
            return True
        
        # Mostly numbers (ID or timestamp): 12345, 202605
        if re.match(r'^\d{5,}$', token):
            return True
        
        # Mixed alphanumeric chaos (likely corrupted): x9y2z8q1
        if len(token) > 8 and sum(1 for c in token if c.isalpha()) > 0:
            num_count = sum(1 for c in token if c.isdigit())
            letter_count = sum(1 for c in token if c.isalpha())
            if num_count > 3 and letter_count > 3 and num_count + letter_count == len(token):
                return True
        
        # Contains special chars (corrupted): token_123_xyz
        if re.search(r'[_\-]{2,}', token):
            return True
        
        return False

    def embed_text(self, text: str) -> dict[int, float]:
        """
        Embed a single text string with BM25-style TF saturation.
        Returns a sparse vector: dict of {word_id: weight} normalized to length 1.0.
        
        BM25 saturation prevents adversarial keyword repetition:
        - "refund refund refund..." gets dampened, not amplified
        - Vocabulary mismatches less exploitable
        """
        if not text:
            return {}

        if not self.vocab:
            self.load_from_db()

        tokens = tokenize(text)
        if not tokens:
            return {}

        # 1. Compute Term Frequency (TF) with BM25-style saturation
        # BM25 uses: TF = (tf * (k1 + 1)) / (tf + k1)
        # This prevents excessive amplification of repeated terms
        tf_raw = Counter(tokens)
        k1 = 1.5  # BM25 saturation parameter (same as BM25Retriever)
        
        # 2. Compute TF-IDF weights with saturation
        sparse_vec = {}
        for token, tf_val in tf_raw.items():
            if token in self.vocab:
                w_id = self.vocab[token]
                idf_val = self.idf[w_id]
                
                # BM25-style TF saturation: repeated terms don't blow up the weight
                tf_saturated = (tf_val * (k1 + 1)) / (tf_val + k1)
                sparse_vec[w_id] = tf_saturated * idf_val

        # 3. Normalize vector to unit length (L2 norm) for direct cosine similarity dot products
        sq_sum = sum(val ** 2 for val in sparse_vec.values())
        if sq_sum > 0.0:
            norm = math.sqrt(sq_sum)
            for w_id in sparse_vec:
                sparse_vec[w_id] /= norm

        return sparse_vec

    def embed_batch(self, texts: list[str]) -> list[dict[int, float]]:
        """Embed a batch of text strings into sparse vectors."""
        return [self.embed_text(t) for t in texts]

# Singleton module instance
embedder = DocumentEmbedder()

if __name__ == "__main__":
    print("Document Embedder Test:")
    corpus = [
        "How do I reset my account password?",
        "To reset password go to settings and update fields.",
        "Stripe payments and custom billing setups are supported."
    ]
    
    embedder.fit(corpus)
    print(f"Vocabulary Size: {len(embedder.vocab)}")
    
    # Test single embedding
    vec = embedder.embed_text("how to reset password")
    print("\nSparse Vector for 'how to reset password':")
    for w_id, weight in vec.items():
        # Find token back
        token = [t for t, i in embedder.vocab.items() if i == w_id][0]
        print(f"  Word: {token:<12} | ID: {w_id:<3} | Weight: {weight:.4f}")
