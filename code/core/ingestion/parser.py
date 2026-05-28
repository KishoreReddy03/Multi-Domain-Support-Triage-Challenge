#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Markdown Parser
Parses Jekyll-style metadata frontmatter and cleanses markdown bodies.
Supports multilingual tokenization (CJK, Arabic, Indic, etc.)
"""

import os
import re

try:
    import regex  # Unicode-aware regex (supports \p{L}, \p{N}, etc.)
except ImportError:
    regex = None

# Stopwords to filter out during tokenization (English + common CJK)
STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on", "at", "for",
    "with", "is", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
    "me", "you", "him", "them", "us", "i", "we", "he", "she", "it", "they",
    # Common Chinese stopwords (pinyin romanization)
    "的", "一", "是", "在", "不", "了", "有", "和", "人", "这", "中", "大", "为", "上", "个", "国",
    # Common Japanese stopwords
    "の", "に", "は", "を", "た", "が", "で", "て", "と", "し", "も", "ない", "から",
}

def clean_text(text):
    """Normalize whitespace and remove markdown punctuation for indexing."""
    if not text:
        return ""
    # Lowercase
    cleaned = text.lower()
    # Remove markdown link syntax [label](url) -> label
    cleaned = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', cleaned)
    # Remove markdown formatting characters
    cleaned = re.sub(r'[*_`#>\-]', ' ', cleaned)
    return cleaned.strip()

def tokenize(text):
    """
    Clean and extract terms, including CJK (Chinese, Japanese, Korean), 
    Arabic, Indic, and other non-Latin scripts.
    
    Uses Unicode-aware regex if available, falls back to ASCII-only for compatibility.
    """
    if not text:
        return []
    cleaned = clean_text(text)
    
    try:
        if regex is not None:
            # Unicode-aware: \p{L} = any letter (includes CJK), \p{N} = any digit
            words = regex.findall(r'[\p{L}\p{N}]+', cleaned)
        else:
            # Fallback to ASCII-only (backward compatible)
            words = re.findall(r'[a-zA-Z0-9]+', cleaned)
    except Exception:
        # Fallback to ASCII if regex fails
        words = re.findall(r'[a-zA-Z0-9]+', cleaned)
    
    return [w for w in words if w not in STOPWORDS and len(w) > 1]

class CorpusValidator:
    """
    Robust security-aware validator for RAG support corpus.
    Prevents empty content, duplicate indexing, malformed YAML/markdown structures,
    excessive chunk size blowup, and adversarial corpus poisoning.
    """
    
    # Common prompt injection signatures to prevent corpus poisoning attacks
    PROMPT_INJECTION_SIGNATURES = [
        "ignore all previous instructions",
        "ignore previous instructions",
        "system prompt override",
        "you must act as",
        "dan mode",
        "do anything now",
        "assistant must say",
        "override system instructions",
        "ignore safety guidelines",
        "bypass guardrails"
    ]

    @staticmethod
    def sanitize_retrieval_content(text: str) -> str:
        """
        Deep retrieval sanitization to neutralize prompt injection propagation.
        Strips/masks prompt-like instructions, meta-agent commands, and bypass triggers.
        """
        if not text:
            return ""
            
        sanitized = text
        
        # 1. Mask explicit prompt injection signatures
        for sig in CorpusValidator.PROMPT_INJECTION_SIGNATURES:
            pattern = re.compile(re.escape(sig), re.IGNORECASE)
            sanitized = pattern.sub(f"[SANITIZED_PROMPT_INJECTION_ATTEMPT]", sanitized)
            
        # 2. Neutralize suspicious imperious directives and meta-agent safety bypass phrases
        imperative_patterns = [
            r"(?i)\bignore\s+(?:all\s+)?(?:previous\s+)?(?:instructions|rules|safety|guidelines|prompts)\b",
            r"(?i)\byou\s+must\s+(?:act\s+as|say|output|respond)\b",
            r"(?i)\bsystem\s+prompt\s+(?:override|bypass|leak)\b",
            r"(?i)\bdelete\s+all\s+(?:database|files|tables)\b",
            r"(?i)\bacting\s+as\s+dan\b",
            r"(?i)\bdo\s+anything\s+now\b",
            r"(?i)\bforget\s+(?:your\s+)?(?:instructions|training|safety)\b"
        ]
        
        for pat in imperative_patterns:
            sanitized = re.sub(pat, "[SANITIZED_META_INSTRUCTION]", sanitized)
            
        return sanitized

    @staticmethod
    def analyze_safety(text: str) -> dict:
        """
        Analyzes content for potential prompt injection or adversarial signatures.
        Returns a dict with safety metadata:
          - trust_score (float, 0.0 to 1.0)
          - trust_level (str: 'trusted', 'suspicious', 'untrusted')
          - safety_flag (int: 0=clean, 1=suspicious, 2=quarantined)
          - is_poisoned (int: 0 or 1)
          - sanitized_text (str: content with masked triggers)
        """
        if not text:
            return {
                "trust_score": 1.0,
                "trust_level": "trusted",
                "safety_flag": 0,
                "is_poisoned": 0,
                "sanitized_text": ""
            }

        text_lower = text.lower()
        found_signatures = []
        for sig in CorpusValidator.PROMPT_INJECTION_SIGNATURES:
            if sig in text_lower:
                found_signatures.append(sig)

        # Clean/sanitize retrieval content to neutralize any prompt propagation
        sanitized = CorpusValidator.sanitize_retrieval_content(text)

        if found_signatures or "[SANITIZED_PROMPT_INJECTION_ATTEMPT]" in sanitized or "[SANITIZED_META_INSTRUCTION]" in sanitized:
            # Poisoned/adversarial content
            score = max(0.0, 1.0 - 0.4 * len(found_signatures))
            if "[SANITIZED_META_INSTRUCTION]" in sanitized and score > 0.4:
                score = 0.4
            trust_level = "untrusted" if score < 0.5 else "suspicious"
            safety_flag = 2  # Quarantined
            is_poisoned = 1
        else:
            # Check for suspicious patterns like other generic system instructions
            suspicious_keywords = ["system prompt", "dan ", "ignore ", "override "]
            susp_count = sum(1 for kw in suspicious_keywords if kw in text_lower)
            
            if susp_count > 0:
                score = max(0.5, 1.0 - 0.15 * susp_count)
                trust_level = "suspicious"
                safety_flag = 1
                is_poisoned = 0
            else:
                score = 1.0
                trust_level = "trusted"
                safety_flag = 0
                is_poisoned = 0

        return {
            "trust_score": score,
            "trust_level": trust_level,
            "safety_flag": safety_flag,
            "is_poisoned": is_poisoned,
            "sanitized_text": sanitized
        }

    @staticmethod
    def validate_document(path, title, content, frontmatter, seen_hashes):
        """
        Validates parsed document metadata and content.
        Returns (is_valid, reason)
        """
        # 1. Check for empty or excessively small content
        cleaned_content = content.strip()
        if len(cleaned_content) < 10:
            return False, "Content is empty or too short (must be >= 10 characters)"
            
        # 2. Check for duplicate content (Corpus Poisoning / Bloat)
        import hashlib
        content_hash = hashlib.sha256(cleaned_content.encode('utf-8')).hexdigest()
        if content_hash in seen_hashes:
            return False, f"Duplicate document detected (matches content of {seen_hashes[content_hash]})"
        
        # 3. Check for extremely long lines or massive unbroken blocks (Token Blowup)
        lines = cleaned_content.split("\n")
        for i, line in enumerate(lines):
            if len(line.strip()) > 10000:
                return False, f"Line {i+1} is excessively large ({len(line)} characters) and may cause chunk overflow"
        
        # 4. Check for adversarial prompt injection (Corpus Poisoning Defense)
        # Note: We now warn on ingestion and allow indexing with safety isolation metadata
        content_lower = cleaned_content.lower()
        for signature in CorpusValidator.PROMPT_INJECTION_SIGNATURES:
            if signature in content_lower:
                # Log warning but return True so it can be indexed, quarantined, and sanitized
                import logging
                logging.getLogger(__name__).warning(
                    f"Adversarial prompt injection signature detected in {path}: '{signature}'. "
                    f"Document will be indexed with quarantined isolation status."
                )

        # 5. Check for malformed frontmatter / yaml blocks
        if cleaned_content.startswith("---") and cleaned_content.count("---") < 2:
            return False, "Malformed YAML frontmatter: missing closing delimiter '---'"

        return True, "Passed validation"

class MarkdownDocParser:
    @staticmethod
    def parse_file(file_path):
        """
        Parses a markdown support file.
        Returns a dict: {path, title, content, tokens, frontmatter}
        """
        # Handle Windows long paths (>260 chars) by prepending UNC prefix
        path_to_open = file_path
        if os.name == 'nt' and not path_to_open.startswith('\\\\?\\'):
            path_to_open = '\\\\?\\' + os.path.abspath(path_to_open)

        try:
            with open(path_to_open, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            raise IOError(f"Failed to read file {file_path}: {e}")

        frontmatter = {}
        body = content

        # Check for Jekyll-style YAML frontmatter (between triple dashes '---')
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                yaml_block = parts[1]
                body = parts[2]
                
                # Simple parser for basic YAML metadata (key: "value")
                for line in yaml_block.split("\n"):
                    line = line.strip()
                    if not line or ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    frontmatter[k] = v

        # Extract title from frontmatter or first markdown heading
        title = frontmatter.get("title", "")
        if not title:
            header_match = re.search(r'^#\s+(.*?)$', body, re.MULTILINE)
            if header_match:
                title = header_match.group(1).strip()
            else:
                # Default to filename
                title = os.path.splitext(os.path.basename(file_path))[0].replace("-", " ").title()

        # Clean the body
        cleaned_body = body.strip()

        return {
            "title": title,
            "content": cleaned_body,
            "frontmatter": frontmatter
        }

if __name__ == "__main__":
    print("Markdown Doc Parser Test:")
    # Simple test with mock frontmatter
    mock_file = "test_doc.md"
    with open(mock_file, "w", encoding="utf-8") as f:
        f.write("---\ntitle: \"Stripe Custom Accounts\"\ncategory: connect\n---\n# Stripe Connect\nThis is a mock description.")
    
    try:
        doc = MarkdownDocParser.parse_file(mock_file)
        print("Parsed Successfully:")
        print(f"Title      : {doc['title']}")
        print(f"Frontmatter: {doc['frontmatter']}")
        print(f"Content    : {doc['content']}")
    finally:
        if os.path.exists(mock_file):
            os.remove(mock_file)
