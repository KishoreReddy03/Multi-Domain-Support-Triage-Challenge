#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Semantic Chunker
Intelligently segments support guides into semantically-coherent, hierarchical,
and header-aware units instead of naive character sliding windows.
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
    section_header: str = ""
    breadcrumb: str = ""

class SemanticChunker:
    """
    First-principles Hierarchical, Header-aware, and Semantic-section Chunker.
    Preserves logical document structure (headers, procedures, warnings, and lists)
    to eliminate noisy retrieval, semantic mixing, and policy confusion.
    """
    def __init__(self, chunk_size: int = 1200, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _generate_id(self, doc_path: str, text: str, idx: int) -> str:
        """Deterministic ID based on document path, chunk text, and sequential index."""
        return hashlib.sha256(f"{doc_path}:{text}:{idx}".encode('utf-8')).hexdigest()

    def chunk_document(self, doc: dict) -> list[Chunk]:
        """
        Splits a document dict into semantically-coherent, header-aware Chunks.
        
        Args:
            doc: dict containing 'path', 'title', 'content', 'company', 'last_modified'
        Returns:
            list of Chunk dataclass instances
        """
        import re
        content = doc.get("content", "").strip()
        if not content:
            return []

        doc_path = doc.get("path", "unknown")
        title = doc.get("title", "Untitled")
        company = doc.get("company", "Unknown")
        last_modified = doc.get("last_modified", "")

        # 1. Parse document hierarchical structure by splitting on markdown headers
        # Matches #, ##, ###, ####, #####, ###### at start of string or after a newline
        header_pattern = re.compile(r'(^|\n)(?=#{1,6}\s+)')
        parts = header_pattern.split(content)
        
        # Clean parts and build section list
        raw_sections = []
        
        # Re-assemble split parts
        i = 0
        while i < len(parts):
            part = parts[i].strip()
            if not part:
                i += 1
                continue
            
            # If part starts with a header, extract the header line and the body
            if part.startswith("#"):
                lines = part.split("\n", 1)
                header_line = lines[0].strip()
                body = lines[1].strip() if len(lines) > 1 else ""
                raw_sections.append({
                    "header": header_line,
                    "body": body
                })
            else:
                # Part has no header (likely text before the first header)
                raw_sections.append({
                    "header": "",
                    "body": part
                })
            i += 1

        chunks = []
        chunk_idx = 0
        
        # 2. Iterate and split sections that exceed self.chunk_size, keeping hierarchical context
        for sec in raw_sections:
            header_text = sec["header"]
            body_text = sec["body"]
            
            # Prepare clean section header and hierarchical ancestry path (breadcrumb)
            clean_header = header_text.lstrip("#").strip() if header_text else ""
            breadcrumb = title
            if clean_header:
                breadcrumb = f"{title} > {clean_header}"
            
            # Prepare structural context prefix (e.g. "[Visa Guide > Chargebacks]")
            context_prefix = f"[{breadcrumb}]\n" if title else ""

            # Entire section content including header
            full_section_content = f"{header_text}\n{body_text}".strip() if header_text else body_text
            
            # If the entire section fits, keep it intact to preserve absolute cohesion
            if len(context_prefix) + len(full_section_content) <= self.chunk_size:
                chunk_text = f"{context_prefix}{full_section_content}".strip()
                if len(chunk_text) > 20:
                    chunk_id = self._generate_id(doc_path, chunk_text, chunk_idx)
                    chunk_idx += 1
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        doc_path=doc_path,
                        text=chunk_text,
                        title=title,
                        company=company,
                        last_modified=last_modified,
                        section_header=clean_header,
                        breadcrumb=breadcrumb
                    ))
            else:
                # The section is too large and needs splitting by paragraphs to prevent token blowup
                paragraphs = re.split(r'\n\n+', body_text)
                
                current_chunk_body = ""
                for para in paragraphs:
                    para = para.strip()
                    if not para:
                        continue
                    
                    # Test if adding this paragraph would exceed the chunk size
                    current_len = len(context_prefix) + len(header_text) + len(current_chunk_body) + len(para) + 2
                    if current_len <= self.chunk_size:
                        if current_chunk_body:
                            current_chunk_body += "\n\n" + para
                        else:
                            current_chunk_body = para
                    else:
                        # Emit current chunk
                        if current_chunk_body:
                            chunk_body = f"{header_text}\n{current_chunk_body}".strip() if header_text else current_chunk_body
                            chunk_text = f"{context_prefix}{chunk_body}".strip()
                            chunk_id = self._generate_id(doc_path, chunk_text, chunk_idx)
                            chunk_idx += 1
                            chunks.append(Chunk(
                                chunk_id=chunk_id,
                                doc_path=doc_path,
                                text=chunk_text,
                                title=title,
                                company=company,
                                last_modified=last_modified,
                                section_header=clean_header,
                                breadcrumb=breadcrumb
                            ))
                        
                        # Handle extremely large single paragraph
                        if len(context_prefix) + len(header_text) + len(para) > self.chunk_size:
                            # Split by sentences
                            sentences = re.split(r'(?<=[.!?])\s+', para)
                            sub_body = ""
                            for sent in sentences:
                                if len(context_prefix) + len(header_text) + len(sub_body) + len(sent) <= self.chunk_size:
                                    if sub_body:
                                        sub_body += " " + sent
                                    else:
                                        sub_body = sent
                                else:
                                    # Emit sub paragraph chunk
                                    if sub_body:
                                        chunk_body = f"{header_text}\n{sub_body}".strip() if header_text else sub_body
                                        chunk_text = f"{context_prefix}{chunk_body}".strip()
                                        chunk_id = self._generate_id(doc_path, chunk_text, chunk_idx)
                                        chunk_idx += 1
                                        chunks.append(Chunk(
                                            chunk_id=chunk_id,
                                            doc_path=doc_path,
                                            text=chunk_text,
                                            title=title,
                                            company=company,
                                            last_modified=last_modified,
                                            section_header=clean_header,
                                            breadcrumb=breadcrumb
                                        ))
                                    sub_body = sent
                            current_chunk_body = sub_body
                        else:
                            current_chunk_body = para

                # Emit final leftover block
                if current_chunk_body:
                    chunk_body = f"{header_text}\n{current_chunk_body}".strip() if header_text else current_chunk_body
                    chunk_text = f"{context_prefix}{chunk_body}".strip()
                    chunk_id = self._generate_id(doc_path, chunk_text, chunk_idx)
                    chunk_idx += 1
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        doc_path=doc_path,
                        text=chunk_text,
                        title=title,
                        company=company,
                        last_modified=last_modified,
                        section_header=clean_header,
                        breadcrumb=breadcrumb
                    ))

        # Fallback to pure document if no chunks were emitted for some reason
        if not chunks:
            chunk_text = f"[{title}]\n{content}".strip()
            chunk_id = self._generate_id(doc_path, chunk_text, chunk_idx)
            chunk_idx += 1
            chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_path=doc_path,
                text=chunk_text,
                title=title,
                company=company,
                last_modified=last_modified,
                section_header="",
                breadcrumb=title
            ))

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
