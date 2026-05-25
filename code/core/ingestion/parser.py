#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Markdown Parser
Parses Jekyll-style metadata frontmatter and cleanses markdown bodies.
"""

import os
import re

# Stopwords to filter out during tokenization
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on", "at", "for",
    "with", "is", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
    "me", "you", "him", "them", "us", "i", "we", "he", "she", "it", "they"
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
    """Clean and extract key alphanumeric terms."""
    if not text:
        return []
    cleaned = clean_text(text)
    words = re.findall(r'[a-zA-Z0-9]+', cleaned)
    return [w for w in words if w not in STOPWORDS and len(w) > 1]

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
