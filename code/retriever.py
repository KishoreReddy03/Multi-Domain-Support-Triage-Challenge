#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles BM25 Retriever
Pure Python implementation with no external dependencies.
"""

import os
import re
import math
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on", "at", "for",
    "with", "is", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
    "me", "you", "him", "them", "us", "i", "we", "he", "she", "it", "they"
}

def tokenize(text):
    """Clean and tokenize text."""
    if not text:
        return []
    # Lowercase and find all alphanumeric words
    words = re.findall(r'[a-zA-Z0-9]+', text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]

class BM25Retriever:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.documents = []  # list of dicts: {path, title, content, tokens, len}
        self.doc_freqs = Counter()
        self.avg_doc_len = 0
        self.k1 = 1.5
        self.b = 0.75
        self._build_index()

    def _build_index(self):
        """Walk data_dir, read all markdown files, and index them."""
        if not os.path.exists(self.data_dir):
            return

        all_tokens_count = 0
        doc_id = 0

        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if not file.endswith(".md"):
                    continue
                
                abs_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_path, os.path.dirname(self.data_dir))
                # Normalize path to use forward slashes
                rel_path = rel_path.replace("\\", "/")

                try:
                    with open(abs_path, "r", encoding="utf-8") as f:
                        text = f.read()
                except Exception as e:
                    # Fallback to ignore read errors gracefully
                    continue

                # Parse frontmatter / title if present
                title = ""
                title_match = re.search(r'^title:\s*"(.*?)"', text, re.MULTILINE)
                if title_match:
                    title = title_match.group(1)
                else:
                    # Try markdown header
                    header_match = re.search(r'^#\s+(.*?)$', text, re.MULTILINE)
                    if header_match:
                        title = header_match.group(1)
                    else:
                        title = os.path.splitext(file)[0].replace("-", " ").title()

                # Clean content to build tokens
                body_tokens = tokenize(text)
                title_tokens = tokenize(title)
                
                # Tokenize filename and path for extra weight
                file_tokens = tokenize(file.replace("-", " "))
                
                # Multipliers to make title/file highly significant in search
                combined_tokens = body_tokens + title_tokens * 3 + file_tokens * 5
                
                doc_len = len(combined_tokens)
                if doc_len == 0:
                    continue

                # Add to index
                self.documents.append({
                    "path": rel_path,
                    "title": title,
                    "content": text,
                    "tokens": combined_tokens,
                    "length": doc_len
                })

                # Record document frequencies (unique terms per document)
                unique_terms = set(combined_tokens)
                for term in unique_terms:
                    self.doc_freqs[term] += 1

                all_tokens_count += doc_len
                doc_id += 1

        if doc_id > 0:
            self.avg_doc_len = all_tokens_count / doc_id

    def retrieve(self, query, company=None, top_k=3):
        """Retrieve top_k documents using BM25, optionally filtering by company."""
        if not self.documents:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # Filter by company subdirectory if company is specified
        filtered_docs = []
        if company:
            company_lower = company.lower()
            if "devplatform" in company_lower:
                prefix = "data/devplatform/"
            elif "claude" in company_lower:
                prefix = "data/claude/"
            elif "visa" in company_lower:
                prefix = "data/visa/"
            else:
                prefix = None
            
            if prefix:
                filtered_docs = [d for d in self.documents if d["path"].startswith(prefix)]
            else:
                filtered_docs = self.documents
        else:
            filtered_docs = self.documents

        if not filtered_docs:
            # Fallback to all documents if filter yields nothing
            filtered_docs = self.documents

        scores = []
        N = len(self.documents)  # Use global corpus size for IDF stability

        for doc in filtered_docs:
            score = 0.0
            doc_tokens = doc["tokens"]
            doc_len = doc["length"]
            term_counts = Counter(doc_tokens)

            for term in query_tokens:
                df = self.doc_freqs.get(term, 0)
                if df == 0:
                    continue

                # BM25 IDF with smoothing
                idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
                
                tf = term_counts[term]
                # BM25 tf score
                num = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                
                score += idf * (num / denom)
            
            # Substantial bonus if query terms appear in the filename or title
            title_lower = doc["title"].lower()
            path_lower = doc["path"].lower()
            for term in query_tokens:
                if term in title_lower:
                    score += 2.0
                if term in path_lower:
                    score += 3.0

            if score > 0.0:
                scores.append((doc, score))

        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        return [item[0] for item in scores[:top_k]]

if __name__ == "__main__":
    # Quick self-test
    retriever = BM25Retriever()
    print(f"Indexed {len(retriever.documents)} documents. Avg doc length: {retriever.avg_doc_len:.2f}")
    
    # Test query
    results = retriever.retrieve("how do I delete my account", "DevPlatform", top_k=2)
    print("\nTest Search Results for 'how do I delete my account' (DevPlatform):")
    for doc in results:
        print(f"- {doc['path']} ({doc['title']})")
