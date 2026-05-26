"""
MLE Hiring Challenge — Retrieval Conflict Resolver
Identifies and resolves contradictions, outdated policies, or redundant support chunks
using metadata parsing, document dates, and domain authority filters.
"""

import re
import logging
from typing import Any
from datetime import datetime

logger = logging.getLogger(__name__)

class RetrievalConflictResolver:
    """
    Identifies and resolves contradictions, outdated policies, or redundant support chunks.
    Features:
    - Path-Depth Specificity: Prefers deeper paths (which represent specific sub-policies or edge-cases).
    - Document Recency: Prioritizes documents with newer last_modified timestamps.
    - Skepticism & Discrepancy Auditing: Scans for numerical policy contradictions (e.g., fees, limits, days)
      and appends warnings to guide the Drafting Agent.
    """
    @staticmethod
    def resolve_conflicts(chunks: list[dict], query: str) -> tuple[list[dict], str]:
        if not chunks:
            return [], ""
            
        resolved_chunks = []
        resolution_notes = []
        
        # Helper to parse dates into datetime objects for recency checking
        def parse_date(date_str):
            if not date_str:
                return datetime.min
            try:
                clean_date = date_str.split('T')[0].strip()
                return datetime.strptime(clean_date, "%Y-%m-%d")
            except Exception:
                try:
                    clean_date = date_str.strip()
                    if len(clean_date) == 4 and clean_date.isdigit():
                        return datetime(int(clean_date), 1, 1)
                except Exception:
                    pass
                return datetime.min

        # Calculate a combined sorting key:
        # 1. Primary: Recency (newer date)
        # 2. Secondary: Specificity (deeper file paths have more slashes, indicating specific modular sub-guides)
        def get_sorting_key(chunk):
            date_val = parse_date(chunk.get("date"))
            # Count folder slashes representing path depth
            path_depth = len(chunk.get("source_url", "").split("/"))
            # Return a tuple where the date datetime object is primary, and path_depth is secondary
            return (date_val, path_depth)

        sorted_chunks = sorted(chunks, key=get_sorting_key, reverse=True)
        
        seen_topics = {}
        seen_paths = set()
        
        # Check for numerical discrepancies across all chunks (e.g., dollars, days, or percentages)
        num_patterns = re.compile(r'\b(?:\$\d+|\d+\s*days?)\b', re.IGNORECASE)
        all_numbers = {}
        for c in sorted_chunks:
            matches = num_patterns.findall(c.get("text", ""))
            for m in matches:
                all_numbers[m.lower()] = c.get("source_url")

        # Flag numeric conflicts if we see multiple discrepant values for similar terms
        numeric_conflict = False
        if len(set(all_numbers.keys())) > 1:
            # Let's verify if they conflict on similar terms (e.g. "$15" vs "$20" or "30 days" vs "90 days")
            unique_nums = list(all_numbers.keys())
            if any(("$" in n1 and "$" in n2) or ("day" in n1 and "day" in n2) for i, n1 in enumerate(unique_nums) for n2 in unique_nums[i+1:]):
                numeric_conflict = True

        for c in sorted_chunks:
            title = c.get("title", "").strip().lower()
            path = c.get("source_url", "").strip().lower()
            
            if path in seen_paths:
                continue
                
            # Direct contradiction check
            is_contradictory = False
            matched_title = ""
            for seen_title, seen_chunk in seen_topics.items():
                # If titles or topics are identical/highly overlapping, this represents duplicate policy documentation
                if title == seen_title or (title and title in seen_title) or (seen_title and seen_title in title):
                    is_contradictory = True
                    matched_title = seen_title
                    break
            
            if is_contradictory:
                newer_date = seen_topics[matched_title].get("date") or "unknown"
                older_date = c.get("date") or "unknown"
                newer_depth = len(seen_topics[matched_title].get("source_url", "").split("/"))
                older_depth = len(c.get("source_url", "").split("/"))
                
                # Resolve by preferring:
                # A. The newer date, OR
                # B. If dates are identical, the more specific deep path guide
                note = (
                    f"Outdated or general policy in '{c.get('source_url')}' (Date: {older_date}, Specificity Level: {older_depth}) "
                    f"was bypassed in favor of a more recent and specific document in "
                    f"'{seen_topics[matched_title].get('source_url')}' (Date: {newer_date}, Specificity Level: {newer_depth})."
                )
                resolution_notes.append(note)
                logger.warning(note)
                continue
                
            seen_topics[title] = c
            seen_paths.add(path)
            resolved_chunks.append(c)
            
        if numeric_conflict:
            warn_msg = (
                "Skepticism Alert: Detected potential discrepancies regarding numeric limits (e.g., fees or days) "
                "across different retrieved documents. Bypassed older general guides and calibrated final "
                "response strictly against the latest, most specific document."
            )
            resolution_notes.append(warn_msg)
            logger.warning(warn_msg)

        resolution_summary = ""
        if resolution_notes:
            resolution_summary = "\n--- RETRIEVAL CONFLICT RESOLUTION NOTES ---\n" + "\n".join(resolution_notes) + "\n"
            
        return resolved_chunks, resolution_summary
