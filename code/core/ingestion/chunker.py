#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Semantic Chunker
Intelligently chunks support guides into manageable sliding-window blocks
to ensure high retrieval density and keep LLM context scopes highly focused.
"""

import hashlib
from dataclasses import dataclass
from typing import Any

@dataclass
class Chunk:
    chunk_id: str
    doc_path: str
    text: str
    title: str
    company: str
    last_modified: str

class SemanticChunker:
    """
    Intelligent sliding-window chunking for Multi-Domain support documentation.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _generate_id(self, doc_path: str, text: str) -> str:
        """Deterministic ID based on document path and chunk text."""
        return hashlib.sha256(f"{doc_path}:{text}".encode('utf-8')).hexdigest()

    def chunk_document(self, doc: dict) -> list[Chunk]:
        """
        Splits a document dict into overlapping Chunks.
        
        Args:
            doc: dict containing 'path', 'title', 'content', 'company', 'last_modified'
        Returns:
            list of Chunk dataclass instances
        """
        text = doc.get("content", "").strip()
        if not text:
            return []

        doc_path = doc.get("path", "unknown")
        title = doc.get("title", "Untitled")
        company = doc.get("company", "Unknown")
        last_modified = doc.get("last_modified", "")

        chunks = []
        
        # If the document is small, treat it as a single chunk
        if len(text) <= self.chunk_size:
            chunk_id = self._generate_id(doc_path, text)
            return [Chunk(
                chunk_id=chunk_id,
                doc_path=doc_path,
                text=text,
                title=title,
                company=company,
                last_modified=last_modified
            )]

        # Sliding window chunking
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            
            # Avoid cutting off mid-word by rolling back slightly if possible
            if end < len(text):
                # Look for last space or newline in the final 30 chars
                fallback_boundary = text[end-30:end]
                space_match = list(re_find_spaces := [i for i, c in enumerate(fallback_boundary) if c in (' ', '\n')])
                if space_match:
                    end = end - 30 + space_match[-1]

            chunk_text = text[start:end].strip()
            if len(chunk_text) > 20:  # Ignore tiny leftover fragment chunks
                chunk_id = self._generate_id(doc_path, chunk_text)
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    doc_path=doc_path,
                    text=chunk_text,
                    title=title,
                    company=company,
                    last_modified=last_modified
                ))
            
            # Advance window
            start += self.chunk_size - self.chunk_overlap

        return chunks

# Singleton module instance
chunker = SemanticChunker()

if __name__ == "__main__":
    print("Semantic Chunker Test:")
    test_doc = {
        "path": "devplatform/test-settings/test-expiration.md",
        "title": "Test Expiration Policy",
        "content": "Line 1: This is a test of the semantic sliding window chunker. " * 30,
        "company": "DevPlatform",
        "last_modified": "2026-05-25"
    }
    
    chunks = chunker.chunk_document(test_doc)
    print(f"Generated {len(chunks)} chunks:")
    for i, c in enumerate(chunks):
        print(f" Chunk {i+1} (ID: {c.chunk_id[:12]}...): Size={len(c.text)} chars | Text preview: {repr(c.text[:80])}")
