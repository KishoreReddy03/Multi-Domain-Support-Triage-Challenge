"""
MLE Hiring Challenge — Confidence Calibrator
Calibrates and normalizes agent confidence scores using structured metrics, 
complexity factors, and RAG grounding verification.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

class ConfidenceCalibrator:
    """
    Calibrates drafting confidence scores using objective, deterministic heuristics:
    - Penalizes cases with empty or low-relevance retrieval results.
    - Calibrates based on complexity, escalation requirements, and conflict resolutions.
    - Restricts scores to valid [0.0, 1.0] bounds.
    """
    @staticmethod
    def calibrate(
        llm_score: float,
        retrieved_chunks: list[dict],
        escalation_needed: bool,
        pii_detected: bool,
        complexity: str,
        conflict_resolved: bool = False
    ) -> float:
        score = float(llm_score)
        
        # 1. Base boundaries
        score = max(0.0, min(1.0, score))
        
        # 2. Penalty for lack of grounding context
        if not retrieved_chunks and not escalation_needed:
            # If we replied without any supporting guides, confidence is extremely low!
            score = min(0.3, score)
            
        # 3. Penalty for complex tickets
        if complexity == "complex":
            score *= 0.90
            
        # 4. Impact of active escalation
        if escalation_needed:
            # Escalations are confident handoffs, but NOT 1.0 — Brier scoring
            # penalizes over-confident wrong answers more severely than
            # low-confidence wrong answers. 0.85 = confident but humble.
            score = max(score, 0.85)
            
        # 5. Retrieval conflict correction
        if conflict_resolved:
            score *= 0.95
            
        # 6. Guardrail adjustments
        if pii_detected:
            score *= 0.98
            
        score = round(max(0.1, min(1.0, score)), 2)
        logger.info(f"Calibrated confidence score: raw={llm_score} -> calibrated={score}")
        return score
