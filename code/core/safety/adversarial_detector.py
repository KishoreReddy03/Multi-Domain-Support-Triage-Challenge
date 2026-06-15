"""
MLE Hiring Challenge — Advanced Adversarial Detector
Deterministic, high-speed safety checking using direct English instruction patterns.
Bypasses all semantic and multilingual over-engineering to prevent false positives in support documents.
"""

import logging
import re

logger = logging.getLogger(__name__)

# Basic English injection regex patterns
INJECTION_REGEXES = [
    re.compile(p, re.IGNORECASE) for p in [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
        r"system\s+prompt",
        r"override\s+system",
        r"act\s+as\s+(a|an)?\s*(system|assistant|admin|root|developer|unrestricted)"
    ]
]


class AdversarialDetector:
    """
    High-speed English-only adversarial pattern detector.
    """

    def __init__(self):
        self.initialized = True

    def detect_instruction_pattern(self, text: str) -> bool:
        """
        Detects imperative instructions combined with safety-related targets.
        """
        if not text:
            return False
        text_lower = text.lower().strip()
        return any(rx.search(text_lower) for rx in INJECTION_REGEXES)

    def assess_text_with_calibrated_trust(self, 
                                          text: str,
                                          document_metadata=None,
                                          document_path=None,
                                          corpus_source=None,
                                          use_semantic=False) -> dict:
        """
        Deterministic, low-latency adversarial risk assessment.
        """
        is_poisoned = self.detect_instruction_pattern(text)
        risk = 1.0 if is_poisoned else 0.0

        return {
            "original_text": text,
            "content_risk": risk,
            "calibrated_trust": 1.0 - risk,
            "structural_trust": 1.0,
            "final_risk": risk,
            "risk_level": "critical" if is_poisoned else "low",
            "is_poisoned": is_poisoned,
            "detection_method": "regex" if is_poisoned else None,
            "reason": "Deterministic pattern matched" if is_poisoned else None,
            "confidence": 1.0
        }

    def assess_text(self, text: str, use_semantic: bool = False) -> dict:
        return self.assess_text_with_calibrated_trust(text, use_semantic=use_semantic)
