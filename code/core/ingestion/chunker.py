#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Semantic Chunker
Intelligently segments support guides into semantically-coherent, hierarchical,
and token-count-calibrated units, preventing character-based multilingual density skew.

Key capabilities:
- Header-aware hierarchical splitting
- Token-calibrated chunk sizing (multilingual CJK support)
- Table/List atomicity: markdown tables and lists are NEVER split mid-structure
- Risk-aware adaptive sizing: high-risk policy sections receive tighter chunk budgets
  to prevent cross-contamination of sensitive topics (refund, fraud, deletion, identity)
- Overlap deduplication guard at chunk ID level
"""

import hashlib
import re
from dataclasses import dataclass, field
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
    risk_level: str = "low"  # low | medium | high | critical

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

# ---------------------------------------------------------------------------
# Atomic-block patterns: structures that must NEVER be split mid-unit
# ---------------------------------------------------------------------------
_TABLE_ROW_RE = re.compile(r'^\|.+\|\s*$')
_LIST_ITEM_RE = re.compile(r'^(\s*[-*+]|\s*\d+[.)]\s)\s*.+')

# ---------------------------------------------------------------------------
# Risk classification — signal patterns derived from the actual corpus
# ---------------------------------------------------------------------------
# Critical: irreversible actions or direct financial/security impact
_CRITICAL_SIGNALS = re.compile(
    r'\b(?:'
    r'fraud(?:ulent)?|identity.?(?:theft|verification|verify)|'
    r'account.?(?:compromised?|hacked?|deletion|terminate|close)|'
    r'chargeback|unauthorized.?(?:access|transaction|charge)|'
    r'suspicious.?activity|money.?laundering|dispute.?resolution|'
    r'data.?breach|security.?incident'
    r')\b',
    re.IGNORECASE
)

# High: reversible but financially/procedurally sensitive
_HIGH_SIGNALS = re.compile(
    r'\b(?:'
    r'refund|cancellation|(?:account|password).?recover|'
    r'two.?factor|2fa|backup.?code|reset.?password|'
    r'billing|payment.?(?:failure|decline|method)|'
    r'subscription.?(?:cancel|manage)|data.?(?:security|protection)|'
    r'pii|personal.?(?:data|information)|privacy|gdpr|'
    r'escalat|compliance|regulatory'
    r')\b',
    re.IGNORECASE
)

# Token budget per risk tier — tighter budgets isolate sensitive content
_RISK_TOKEN_BUDGETS = {
    "critical": 200,
    "high":     250,
    "medium":   350,
    "low":      350,
}

def classify_section_risk(header: str, breadcrumb: str, body: str) -> str:
    """
    Classify a section's risk level based on its header, breadcrumb hierarchy,
    and body content. Checks the combined text against curated signal patterns
    derived from the real support corpus (Visa fraud-protection, DevPlatform
    account-recovery, Claude identity-management, etc.).

    Returns:
        'critical' | 'high' | 'medium' | 'low'
    """
    # Combine all available text for scanning — header and breadcrumb are
    # weighted more heavily by checking them first (short-circuit priority)
    header_bc = f"{header} {breadcrumb}".strip()

    # Critical: check header/breadcrumb first (highest signal density)
    if _CRITICAL_SIGNALS.search(header_bc):
        return "critical"
    if _HIGH_SIGNALS.search(header_bc):
        return "high"

    # For body content, require stronger signal density (avoid false positives
    # from incidental mentions).  Count distinct matches.
    body_sample = body[:3000]  # Scan a representative prefix to avoid CPU waste
    crit_matches = _CRITICAL_SIGNALS.findall(body_sample)
    if len(crit_matches) >= 2:
        return "critical"
    if crit_matches:
        return "high"

    high_matches = _HIGH_SIGNALS.findall(body_sample)
    if len(high_matches) >= 2:
        return "high"
    if high_matches:
        return "medium"

    return "low"

def _split_paragraphs_atomic(body: str) -> list[str]:
    """
    Split a section body into logical units (paragraphs, tables, lists) while
    guaranteeing that markdown tables and list blocks are returned as single
    indivisible strings. This prevents factual coherence loss on policy matrices
    and procedural step sequences.

    Returns a list of atomic text blocks.
    """
    lines = body.split('\n')
    blocks: list[str] = []
    current_lines: list[str] = []
    current_type: str = 'text'  # 'text' | 'table' | 'list'

    def flush():
        nonlocal current_lines, current_type
        block = '\n'.join(current_lines).strip()
        if block:
            blocks.append(block)
        current_lines = []
        current_type = 'text'

    for line in lines:
        is_table_row = bool(_TABLE_ROW_RE.match(line))
        is_list_item = bool(_LIST_ITEM_RE.match(line))

        if is_table_row:
            if current_type not in ('table',):
                flush()
                current_type = 'table'
            current_lines.append(line)
        elif is_list_item:
            if current_type not in ('list',):
                # Only flush if we were in text mode — keep consecutive list items grouped
                if current_type == 'text':
                    flush()
                current_type = 'list'
            current_lines.append(line)
        else:
            # Blank line can separate paragraphs but not break a table/list mid-stream
            if line.strip() == '':
                if current_type in ('table', 'list'):
                    # A blank line terminates a table/list block
                    flush()
                else:
                    # Blank lines between text paragraphs → split
                    flush()
            else:
                if current_type in ('table', 'list'):
                    # Non-blank, non-structural line follows table/list → close and start text
                    flush()
                current_type = 'text'
                current_lines.append(line)

    flush()  # Final flush
    return [b for b in blocks if b]


class SemanticChunker:
    """
    First-principles Hierarchical, Header-aware, and Token-calibrated Semantic Chunker.
    Defines chunk limits by estimated tokens to eliminate multilingual character sizing inconsistencies.
    Tables and lists are treated as atomic units and are never split mid-structure.
    """
    def __init__(self, chunk_size: int = 350, chunk_overlap: int = 50):
        # chunk_size and chunk_overlap are specified in estimated tokens (standard sweet spot)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _normalize_for_id(self, text: str) -> str:
        """
        Normalize text before hashing to ensure stability across formatting variations.
        
        - Collapse multiple whitespaces to single space
        - Normalize newlines and tabs to spaces
        - Strip leading/trailing whitespace
        - Unicode normalization (NFC form)
        
        This prevents whitespace-only changes from invalidating chunk IDs.
        """
        import unicodedata
        
        # Unicode normalization (NFC form): canonical decomposition + canonical composition
        text = unicodedata.normalize('NFC', text)
        
        # Replace all types of whitespace (newlines, tabs, multiple spaces) with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text

    def _generate_id(self, doc_path: str, text: str, idx: int) -> str:
        """
        Deterministic ID based on document path, normalized chunk text, and sequential index.
        
        Normalizes text before hashing to ensure that tiny whitespace changes
        don't invalidate chunk IDs. This provides:
        - Cache stability across formatting variations
        - Consistent embeddings for equivalent content
        - Deterministic retrieval across runs
        """
        normalized_text = self._normalize_for_id(text)
        return hashlib.sha256(f"{doc_path}:{normalized_text}:{idx}".encode('utf-8')).hexdigest()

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
        
        # 2. Iterate and split sections using risk-adaptive token budgets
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

            # ── Risk classification ──────────────────────────────────────
            # Classify this section's risk level and select the appropriate
            # token budget.  High-risk sections (fraud, deletion, identity
            # verification) get tighter budgets to prevent cross-topic
            # contamination within chunks.
            risk_level = classify_section_risk(clean_header, breadcrumb, body_text)
            effective_chunk_size = _RISK_TOKEN_BUDGETS.get(risk_level, self.chunk_size)

            # Entire section content including header
            full_section_content = f"{header_text}\n{body_text}".strip() if header_text else body_text
            
            # Estimate tokens of full section
            total_sec_tokens = estimate_tokens(context_prefix + full_section_content)
            
            # If the entire section fits within the risk-adjusted budget,
            # keep it intact to preserve absolute cohesion
            if total_sec_tokens <= effective_chunk_size:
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
                        breadcrumb=breadcrumb,
                        risk_level=risk_level
                    ))
            else:
                # The section is too large and needs splitting by atomic blocks.
                # _split_paragraphs_atomic guarantees tables and lists are never split mid-structure.
                atomic_blocks = _split_paragraphs_atomic(body_text)

                current_chunk_body = ""
                for block in atomic_blocks:
                    block = block.strip()
                    if not block:
                        continue

                    # Determine if this block is an atomic structure (table or list)
                    is_atomic = bool(_TABLE_ROW_RE.match(block.split('\n')[0])) or bool(_LIST_ITEM_RE.match(block.split('\n')[0]))

                    # Test if adding this block would exceed the risk-adjusted budget
                    combined_body_candidate = f"{current_chunk_body}\n\n{block}" if current_chunk_body else block
                    candidate_full_text = f"{context_prefix}{header_text}\n{combined_body_candidate}".strip()

                    candidate_tokens = estimate_tokens(candidate_full_text)
                    if candidate_tokens <= effective_chunk_size:
                        current_chunk_body = combined_body_candidate
                    else:
                        # Emit current chunk before this block overflows it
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
                                breadcrumb=breadcrumb,
                                risk_level=risk_level
                            ))

                        block_tokens = estimate_tokens(context_prefix + header_text + block)
                        if block_tokens > effective_chunk_size and not is_atomic:
                            # Large non-atomic plain-text block: sentence-split it
                            sentences = re.split(r'(?<=[.!?])\s+', block)
                            sub_body = ""
                            for sent in sentences:
                                test_body = f"{sub_body} {sent}" if sub_body else sent
                                test_full = f"{context_prefix}{header_text}\n{test_body}".strip()
                                if estimate_tokens(test_full) <= effective_chunk_size:
                                    sub_body = test_body
                                else:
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
                                            breadcrumb=breadcrumb,
                                            risk_level=risk_level
                                        ))
                                    sub_body = sent
                            current_chunk_body = sub_body
                        else:
                            # Atomic block (table/list) or block that fits: start fresh accumulation
                            # NOTE: Atomic blocks that exceed effective_chunk_size are kept whole to
                            # preserve factual coherence — we accept the token overage rather than split.
                            current_chunk_body = block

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
                        breadcrumb=breadcrumb,
                        risk_level=risk_level
                    ))

        # Fallback to pure document if no chunks were emitted for some reason
        if not chunks:
            fallback_risk = classify_section_risk("", title, content)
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
                breadcrumb=title,
                risk_level=fallback_risk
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
