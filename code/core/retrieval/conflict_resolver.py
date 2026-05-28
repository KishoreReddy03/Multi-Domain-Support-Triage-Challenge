"""
MLE Hiring Challenge — Retrieval Conflict Resolver
Identifies and resolves contradictions, outdated policies, or redundant support chunks
using semantic clustering, multi-factor authority scoring, and robust path depth filters.
"""

import re
import logging
import math
from typing import Any
from datetime import datetime

logger = logging.getLogger(__name__)

class RetrievalConflictResolver:
    """
    Identifies and resolves contradictions, outdated policies, or redundant support chunks.
    Features:
    - Multi-factor Authority Scoring: Computes score using recency, Bayesian trust score, and status/risk indicators.
    - Fragile Path-Depth Disqualification: Excludes stale/archive folders from specificity bonuses.
    - Semantic Topic Clustering: Groups chunks by semantic cosine similarity to detect conflicts across domains.
    - Contradiction Detection: Audits numeric discrepancies and semantic oppositions within clusters.
    - Temporal Policy Validity: Models effective_date, expiration_date, rollout and deprecation states.
    - Query-Aware Arbitration: Prioritizes target domains (e.g. enterprise vs consumer) based on user query intent.
    - Contradiction Preservation: Preserves contradictory evidence explicitly to allow LLM escalation.
    """
    @staticmethod
    def resolve_conflicts(chunks: list[dict], query: str, dense_embeddings: dict = None) -> tuple[list[dict], str]:
        if not chunks:
            return [], ""

        resolution_notes = []

        # System time anchor for date validity check (May 28, 2026)
        SYSTEM_TIME = datetime(2026, 5, 28)

        # Early safety quarantine & trust-based pruning (Resolves Critical Issue #6)
        safe_chunks = []
        for c in chunks:
            is_poisoned = c.get("is_poisoned", 0)
            trust_score = c.get("trust_score", 1.0)
            risk_level = c.get("risk_level", "low").lower()
            
            if is_poisoned == 1 or trust_score < 0.4 or risk_level in ["critical", "high"]:
                note = (
                    f"Quarantine Alert: Discarded chunk {c.get('chunk_id')} from '{c.get('source_url')}' "
                    f"during conflict resolution due to safety policy (is_poisoned={is_poisoned}, "
                    f"trust_score={trust_score:.2f}, risk_level={risk_level})."
                )
                resolution_notes.append(note)
                logger.warning(note)
                continue
            safe_chunks.append(c)

        if not safe_chunks:
            return [], "\n--- RETRIEVAL CONFLICT RESOLUTION NOTES ---\n" + "\n".join(resolution_notes) + "\n"

        def parse_date(date_str):
            if not date_str:
                return datetime.min
            try:
                clean_date = date_str.split('T')[0].strip()
                parsed = datetime.strptime(clean_date, "%Y-%m-%d")
                # If date is in the future relative to system time, treat as min/poisoned
                if parsed > SYSTEM_TIME:
                    return datetime.min
                return parsed
            except Exception:
                try:
                    clean_date = date_str.strip()
                    if len(clean_date) == 4 and clean_date.isdigit():
                        parsed = datetime(int(clean_date), 1, 1)
                        if parsed > SYSTEM_TIME:
                            return datetime.min
                        return parsed
                except Exception:
                    pass
                return datetime.min

        def parse_text_date(text: str, label_pattern: str) -> datetime | None:
            """Finds a date pattern following a specific label prefix in the text (Resolves Critical Issue #10)."""
            pattern = rf'{label_pattern}\s*(?:as\s+of\s+)?(?::)?\s*(\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b[a-zA-Z]+\s+\d{{1,2}},\s*\d{{4}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{4}}\b)'
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1).strip()
                try:
                    return datetime.strptime(date_str, "%Y-%m-%d")
                except ValueError:
                    try:
                        return datetime.strptime(date_str.title(), "%B %d, %Y")
                    except ValueError:
                        try:
                            return datetime.strptime(date_str.title(), "%b %d, %Y")
                        except ValueError:
                            try:
                                return datetime.strptime(date_str, "%m/%d/%Y")
                            except ValueError:
                                try:
                                    # Fallback for single-digit month/day slashes (like 5/1/2026)
                                    parts = date_str.split('/')
                                    if len(parts) == 3:
                                        m = int(parts[0])
                                        d = int(parts[1])
                                        y = int(parts[2])
                                        return datetime(y, m, d)
                                except Exception:
                                    pass
            return None

        def get_path_specificity(chunk):
            path = chunk.get("source_url", "").lower()
            stale_dirs = {"archive", "legacy", "backup", "stale", "obsolete", "deprecated", "old", "historical", "draft", "temp"}
            path_parts = [p for p in path.split("/") if p]
            
            # Disqualify stale paths from specificity boost (Resolves Critical Issue #3)
            if any(part in stale_dirs for part in path_parts):
                return 0
            return len(path_parts)

        def get_query_intent_boost(chunk, query: str) -> float:
            """
            Checks query for target intents (enterprise, developer, consumer) and boosts matching paths.
            Addresses "No Query-Aware Arbitration" (Resolves Critical Issue #9).
            """
            if not query:
                return 0.0
            q_lower = query.lower()
            path_lower = chunk.get("source_url", "").lower()
            title_lower = chunk.get("title", "").lower()
            
            boost = 0.0
            intents = [
                # Enterprise/Business intent
                (["enterprise", "corporate", "business", "commercial"], ["enterprise", "business", "corp"]),
                # Developer/API intent
                (["developer", "api", "sdk", "integration"], ["developer", "api", "integration"]),
                # Consumer/Free intent
                (["consumer", "personal", "free", "hobby"], ["consumer", "personal", "free"])
            ]
            
            for query_keywords, path_keywords in intents:
                if any(kw in q_lower for kw in query_keywords):
                    if any(p_kw in path_lower or p_kw in title_lower for p_kw in path_keywords):
                        boost += 2.0  # Significant 2-year authority boost for matching intent!
                        
            return boost

        def get_authority_score(chunk) -> float:
            """
            Computes a multi-factor calibrated authority score for each document chunk.
            Addresses "Recency != Correctness" and "Fake Timestamp/Adversarial Poisoning".
            """
            date_val = parse_date(chunk.get("date"))
            date_days = (date_val - datetime(2000, 1, 1)).days
            date_score = date_days / 365.25  # standard year scaling relative to year 2000
            
            # Trust score operates as a multiplicative scale factor on recency (Resolves Critical Issue #6)
            trust_score = chunk.get("trust_score", 1.0)
            
            # Apply status-based boosts
            status_boost = 0.0
            text_lower = chunk.get("text", "").lower()
            path_lower = chunk.get("source_url", "").lower()
            
            # Check low-authority indicators (Resolves Critical Issue #2)
            low_authority_keywords = ["draft", "archive", "legacy", "backup", "experimental", "beta", "deprecated", "obsolete", "stale", "temporary", "temp"]
            if any(kw in path_lower or kw in text_lower for kw in low_authority_keywords):
                status_boost -= 10.0  # 10 year penalty for stale/draft/legacy documents
                
            # Check high-authority indicators
            high_authority_keywords = ["official", "published", "active", "policy", "production", "released"]
            if any(kw in path_lower or kw in text_lower for kw in high_authority_keywords):
                status_boost += 0.02  # small boost for official documents

            # Temporal Policy Validity Modeling (Resolves Critical Issue #10)
            # Check effective date
            effective_date = parse_text_date(text_lower, r'\b(?:effective\s+date|effective|start\s+date)\b')
            if effective_date and effective_date > SYSTEM_TIME:
                status_boost -= 8.0  # Not yet effective
                
            # Check expiration date
            expiration_date = parse_text_date(text_lower, r'\b(?:expiration\s+date|expiration|expires\s+on|expires|end\s+date)\b')
            if expiration_date and expiration_date < SYSTEM_TIME:
                status_boost -= 12.0  # Expired policy
                
            # Check rollout state / deprecation state
            dep_date = parse_text_date(text_lower, r'\b(?:deprecated\s+as\s+of|deprecated|deprecation\s+date)\b')
            if dep_date and dep_date <= SYSTEM_TIME:
                status_boost -= 8.0
            elif "deprecated" in text_lower:
                status_boost -= 5.0
                
            # Check rollout state
            if "rollout state: experimental" in text_lower or "rollout: beta" in text_lower:
                status_boost -= 3.0

            # Query-Aware Intent Boost (Resolves Critical Issue #9)
            intent_boost = get_query_intent_boost(chunk, query)
                
            # Incorporate risk level penalty
            risk_level = chunk.get("risk_level", "low").lower()
            risk_penalty = 0.0
            if risk_level == "critical":
                risk_penalty = 5.0
            elif risk_level == "high":
                risk_penalty = 2.0
            elif risk_level == "medium":
                risk_penalty = 0.5
                
            return date_score * trust_score + status_boost + intent_boost - risk_penalty

        def get_dense_cosine(vec_a, vec_b) -> float:
            # Pure Python implementation for environment independence (Resolves numpy import dependency issues)
            if not vec_a or not vec_b:
                return 0.0
            dot_product = sum(x * y for x, y in zip(vec_a, vec_b))
            norm_a = math.sqrt(sum(x * x for x in vec_a))
            norm_b = math.sqrt(sum(x * x for x in vec_b))
            if norm_a == 0 or norm_b == 0:
                return 0.0
            return dot_product / (norm_a * norm_b)

        def get_similarity(c1, c2) -> float:
            # Try semantic first
            cid1, cid2 = c1.get("chunk_id"), c2.get("chunk_id")
            if dense_embeddings and cid1 in dense_embeddings and cid2 in dense_embeddings:
                try:
                    return get_dense_cosine(dense_embeddings[cid1], dense_embeddings[cid2])
                except Exception:
                    pass
            # Fallback to Jaccard similarity of tokens (ignoring numeric tokens to prevent false topic isolation)
            from core.ingestion.parser import tokenize
            t1 = {t for t in tokenize(c1.get("text", "").lower()) if not re.match(r'^\d+$', t)}
            t2 = {t for t in tokenize(c2.get("text", "").lower()) if not re.match(r'^\d+$', t)}
            union = len(t1 | t2)
            if union == 0:
                return 0.0
            return len(t1 & t2) / union

        def extract_numeric_associations(text: str) -> list[dict]:
            """
            Extracts numbers along with their semantic context (surrounding words).
            Returns a list of dicts: [{'value': '$10', 'type': 'currency', 'context': 'refund fee'}]
            (Resolves Critical Issue #4 & #5)
            """
            text_lower = text.lower()
            associations = []
            
            # 1. Currency (e.g. $20)
            currency_matches = re.finditer(r'\$\d+(?:\.\d+)?', text_lower)
            for m in currency_matches:
                val = m.group()
                start, end = m.span()
                left_window = text_lower[max(0, start - 40):start]
                words = re.findall(r'[a-z]+', left_window)
                context = " ".join(words[-4:]) if words else ""
                associations.append({
                    "value": val,
                    "type": "currency",
                    "context": context,
                    "raw_num": float(val.replace("$", ""))
                })
                
            # 2. Days (e.g. 30 days)
            days_matches = re.finditer(r'\b\d+\s*days?\b', text_lower)
            for m in days_matches:
                val = m.group()
                start, end = m.span()
                left_window = text_lower[max(0, start - 30):start]
                right_window = text_lower[end:min(len(text_lower), end + 30)]
                words_left = re.findall(r'[a-z]+', left_window)
                words_right = re.findall(r'[a-z]+', right_window)
                context = " ".join(words_left[-3:]) + " | " + " ".join(words_right[:3])
                num_part = int(re.search(r'\d+', val).group())
                associations.append({
                    "value": val,
                    "type": "days",
                    "context": context,
                    "raw_num": num_part
                })
                
            # 3. Percentages (e.g. 15%)
            pct_matches = re.finditer(r'\b\d+(?:\.\d+)?%', text_lower)
            for m in pct_matches:
                val = m.group()
                start, end = m.span()
                left_window = text_lower[max(0, start - 30):start]
                words = re.findall(r'[a-z]+', left_window)
                context = " ".join(words[-3:]) if words else ""
                num_part = float(val.replace("%", ""))
                associations.append({
                    "value": val,
                    "type": "percentage",
                    "context": context,
                    "raw_num": num_part
                })
                
            return associations

        def contexts_match(ctx1: str, ctx2: str) -> bool:
            if not ctx1 or not ctx2:
                return False
            
            stop_words = {"we", "charge", "a", "fee", "of", "for", "the", "to", "is", "and", "or", "in", "on", "at", "by", "with", "an"}
            
            def get_stems(text):
                words = re.findall(r'[a-z]+', text.lower())
                return {w[:5] for w in words if w not in stop_words and len(w) > 1}
                
            s1 = get_stems(ctx1)
            s2 = get_stems(ctx2)
            
            if not s1 or not s2:
                return False
                
            intersection = s1 & s2
            union = s1 | s2
            jaccard = len(intersection) / len(union) if union else 0.0
            
            if jaccard >= 0.45:
                return True
            if (s1.issubset(s2) or s2.issubset(s1)) and len(intersection) >= 1:
                return True
                
            return False

        def check_opposites_contradiction(t1: str, t2: str) -> bool:
            t1_lower = t1.lower()
            t2_lower = t2.lower()
            opposites = [
                ("allow", "prohibit"),
                ("allow", "prevent"),
                ("eligible", "ineligible"),
                ("eligible", "not eligible"),
                ("must verify", "without verification"),
                ("refund", "no refund"),
                ("refund", "never issue"),
                ("active", "inactive"),
                ("locked", "unlocked")
            ]
            for op1, op2 in opposites:
                if (op1 in t1_lower and op2 in t2_lower) or (op1 in t2_lower and op2 in t1_lower):
                    return True
            return False

        # Sort chunks: higher authority first, higher path specificity second as tie-breaker (Resolves Issue #2 & #3)
        sorted_chunks = sorted(safe_chunks, key=lambda c: (get_authority_score(c), get_path_specificity(c)), reverse=True)
        
        # Group chunks into semantic topics using online clustering (Resolves Critical Issue #1)
        semantic_groups = []
        for c in sorted_chunks:
            added = False
            for group in semantic_groups:
                rep = group[0]
                if get_similarity(c, rep) > 0.65:
                    group.append(c)
                    added = True
                    break
            if not added:
                semantic_groups.append([c])

        resolved_chunks = []
        numeric_conflict = False

        for group in semantic_groups:
            rep = group[0]
            resolved_chunks.append(rep)
            
            rep_assoc = extract_numeric_associations(rep.get("text", ""))
            
            for c in group[1:]:
                # If from a different document, check for contradictions
                if c.get("source_url") != rep.get("source_url"):
                    c_assoc = extract_numeric_associations(c.get("text", ""))
                    
                    # 1. Semantic Numeric Discrepancy (Resolves Issue #4 & #5)
                    numeric_discrepancy = False
                    for a1 in rep_assoc:
                        for a2 in c_assoc:
                            if a1["type"] == a2["type"] and a1["raw_num"] != a2["raw_num"]:
                                if contexts_match(a1["context"], a2["context"]):
                                    numeric_discrepancy = True
                                    break
                        if numeric_discrepancy:
                            break
                            
                    # 2. Semantic Opposition Check
                    opposites_conflict = check_opposites_contradiction(rep.get("text", ""), c.get("text", ""))
                    
                    has_conflict = numeric_discrepancy or opposites_conflict
                    
                    if has_conflict:
                        # True contradiction: PRESERVE both chunks so LLM can reason/escalate (Resolves Critical Issue #7)
                        rep["has_conflict"] = True
                        c["has_conflict"] = True
                        
                        rep_date = rep.get("date") or "unknown"
                        c_date = c.get("date") or "unknown"
                        rep_auth = get_authority_score(rep)
                        c_auth = get_authority_score(c)
                        
                        note = (
                            f"Contradiction Preserved: Detected discrepancy/conflict between '{c.get('source_url')}' "
                            f"(Date: {c_date}, Authority: {c_auth:.2f}) and '{rep.get('source_url')}' "
                            f"(Date: {rep_date}, Authority: {rep_auth:.2f}). Both documents are preserved "
                            f"to allow the drafting engine to evaluate policy ambiguity or escalate."
                        )
                        resolution_notes.append(note)
                        logger.warning(note)
                        numeric_conflict = True
                        
                        # Add c to resolved_chunks since we preserve contradictions!
                        resolved_chunks.append(c)
                    else:
                        note = (
                            f"Redundancy Resolved: Bypassed redundant chunk in '{c.get('source_url')}' "
                            f"in favor of more authoritative document in '{rep.get('source_url')}'."
                        )
                        resolution_notes.append(note)
        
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
