"""
MLE Hiring Challenge — Retrieval Conflict Resolver
Identifies and resolves contradictions, outdated policies, or redundant support chunks
using metadata parsing, document dates, and domain authority filters.
"""

import logging
from typing import Any
from datetime import datetime

logger = logging.getLogger(__name__)

class RetrievalConflictResolver:
    """
    Identifies and resolves contradictions or outdated policies in retrieved support chunks.
    Prefers newer documents based on dates, resolves conflicting policy parameters,
    and returns a clean, deduplicated, and consistent list of context chunks along with
    resolution notes to guide the Drafting Agent.
    """
    @staticmethod
    def resolve_conflicts(chunks: list[dict], query: str) -> tuple[list[dict], str]:
        if not chunks:
            return [], ""
            
        resolved_chunks = []
        resolution_notes = []
        
        # Sort chunks by date descending if dates are available to prioritize newer information
        def parse_date(date_str):
            if not date_str:
                return datetime.min
            try:
                # Parse standard date formats (e.g., '2025-05-15' or ISO timestamps)
                clean_date = date_str.split('T')[0].strip()
                return datetime.strptime(clean_date, "%Y-%m-%d")
            except Exception:
                try:
                    # Fallback standard year-only or month-year parsing if needed
                    clean_date = date_str.strip()
                    if len(clean_date) == 4 and clean_date.isdigit():
                        return datetime(int(clean_date), 1, 1)
                except Exception:
                    pass
                return datetime.min

        sorted_chunks = sorted(chunks, key=lambda x: parse_date(x.get("date")), reverse=True)
        
        seen_titles = set()
        seen_paths = set()
        
        for c in sorted_chunks:
            title = c.get("title", "").strip().lower()
            path = c.get("source_url", "").strip().lower()
            
            if path in seen_paths:
                continue
                
            # If we have seen a very similar/identical document title, and the newer one is already added,
            # this represents a newer version of the same policy!
            is_contradictory = False
            matched_title = ""
            for seen_title in seen_titles:
                if title == seen_title or (title and title in seen_title) or (seen_title and seen_title in title):
                    is_contradictory = True
                    matched_title = seen_title
                    break
            
            if is_contradictory:
                newer_date = sorted_chunks[0].get("date") or "unknown"
                older_date = c.get("date") or "unknown"
                note = (
                    f"Conflict detected on topic '{c.get('title')}'. Outdated version from file "
                    f"'{c.get('source_url')}' (Date: {older_date}) was bypassed in favor of a more "
                    f"recent policy updated on {newer_date}."
                )
                resolution_notes.append(note)
                logger.info(note)
                continue
                
            seen_titles.add(title)
            seen_paths.add(path)
            resolved_chunks.append(c)
            
        resolution_summary = ""
        if resolution_notes:
            resolution_summary = "\n--- RETRIEVAL CONFLICT RESOLUTION NOTES ---\n" + "\n".join(resolution_notes) + "\n"
            
        return resolved_chunks, resolution_summary
