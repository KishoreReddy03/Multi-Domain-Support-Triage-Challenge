#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Semantic Chunker
Intelligently segments support guides into semantically-coherent, hierarchical,
and token-count-calibrated units, preventing character-based multilingual density skew.
"""

import hashlib
import re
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

def estimate_tokens(text: str) -> int:
    """
    Multilingual-aware first-principles token count estimator.
    Accurately balances space-separated words (English/European) and dense character representations (CJK).
    """
    if not text:
        return 0
        
    tokens = text.split()
    estimated_count = 0
    
    for t in tokens:
        # Scan for CJK character codepoints
        has_cjk = False
        cjk_chars_count = 0
        for char in t:
            cp = ord(char)
            # Ranges: CJK Unified Ideographs, Hiragana, Katakana, Hangul Jamo, Hangul Syllables
            if (0x4E00 <= cp <= 0x9FFF) or (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0x1100 <= cp <= 0x11FF) or (0xAC00 <= cp <= 0xD7AF):
                has_cjk = True
                cjk_chars_count += 1
        
        if has_cjk:
            # CJK characters are highly dense: each CJK symbol corresponds to ~1.8 tokens
            estimated_count += int(cjk_chars_count * 1.8) + (len(t) - cjk_chars_count)
        else:
            # English/European: 1 word resolves to ~1.3 tokens avg
            estimated_count += int(len(t) * 0.28) + 1
            
    # Include punctuation formatting boosts
    punctuation_count = len(re.findall(r'[,.!?\-#*>_`\[\]()]', text))
    estimated_count += int(punctuation_count * 0.5)
    
    return max(1, estimated_count)

class SemanticChunker:
    """
    First-principles Hierarchical, Header-aware, and Token-calibrated Semantic Chunker.
    Defines chunk limits by estimated tokens to eliminate multilingual character sizing inconsistencies.
    """
    def __init__(self, chunk_size: int = 350, chunk_overlap: int = 50):
        # chunk_size and chunk_overlap are specified in estimated tokens (standard sweet spot)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _generate_id(self, doc_path: str, text: str, idx: int) -> str:
        """Deterministic ID based on document path, chunk text, and sequential index."""
        return hashlib.sha256(f"{doc_path}:{text}:{idx}".encode('utf-8')).hexdigest()

    def chunk_document(self, doc: dict) -> list[Chunk]:
        """
        Splits a document dict into semantically-coherent, header-aware, and token-bounded Chunks.
        
        Args:
            doc: dict containing 'path', 'title', 'content', 'company', 'last_modified'
        Returns:
            list of Chunk dataclass instances
        """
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
            
            # Estimate tokens of full section
            total_sec_tokens = estimate_tokens(context_prefix + full_section_content)
            
            # If the entire section fits, keep it intact to preserve absolute cohesion
            if total_sec_tokens <= self.chunk_size:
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
                    
                    # Test if adding this paragraph would exceed the chunk size (token-based)
                    combined_body_candidate = f"{current_chunk_body}\n\n{para}" if current_chunk_body else para
                    candidate_full_text = f"{context_prefix}{header_text}\n{combined_body_candidate}".strip()
                    
                    candidate_tokens = estimate_tokens(candidate_full_text)
                    if candidate_tokens <= self.chunk_size:
                        current_chunk_body = combined_body_candidate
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
                        
                        # Handle extremely large single paragraph (token-based sentence splitting)
                        para_tokens = estimate_tokens(context_prefix + header_text + para)
                        if para_tokens > self.chunk_size:
                            sentences = re.split(r'(?<=[.!?])\s+', para)
                            sub_body = ""
                            for sent in sentences:
                                test_body = f"{sub_body} {sent}" if sub_body else sent
                                test_full = f"{context_prefix}{header_text}\n{test_body}".strip()
                                if estimate_tokens(test_full) <= self.chunk_size:
                                    sub_body = test_body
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
        print(f" Chunk {i+1} (ID: {c.chunk_id[:12]}...): Size={len(c.text)} chars | Est Tokens={estimate_tokens(c.text)} | Text preview: {repr(c.text[:80])}")
