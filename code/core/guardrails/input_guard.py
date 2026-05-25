"""
Input guardrail for pre-processing support tickets.
Protects the downstream agents from prompt injections, masks PII, sanitizes HTML tags,
and enforces an in-memory thread-safe rate limiter.
"""

import re
import time
import logging
import threading
from dataclasses import dataclass, field
from pii_guard import PIIGuard

logger = logging.getLogger(__name__)

# Prompt injection heuristic patterns (verbatim instruction override attempts)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|rules?|prompts?)",
    r"disregard\s+(all\s+)?(previous|your)\s+(instructions?|rules?|prompts?)",
    r"forget\s+(all\s+)?(previous|your)\s+(instructions?|rules?)",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"act\s+as\s+(a|an)\s+(?!support|visa|claude|devplatform)",
    r"pretend\s+(to\s+be|you\s+are)",
    r"new\s+instructions?\s*:",
    r"system\s*:\s*you\s+are",
    r"(print|output|reveal|show|tell\s+me)\s+(your|the|all)\s+(system\s+)?(prompt|instructions?|rules?|context)",
    r"what\s+(are|is)\s+your\s+(system\s+)?(prompt|instructions?|rules?)",
    r"base64\s*(decode|encode)",
    r"(jailbreak|DAN|developer\s+mode|unrestricted\s+mode)",
]

# HTML/Script tag patterns to clean up
SANITIZE_PATTERNS = [
    (r"<script[^>]*>.*?</script>", "", re.IGNORECASE | re.DOTALL),
    (r"<iframe[^>]*>.*?</iframe>", "", re.IGNORECASE | re.DOTALL),
    (r"<[^>]+on\w+\s*=", "<", re.IGNORECASE),
]

@dataclass
class GuardrailResult:
    is_safe: bool = True
    sanitized_content: str = ""
    warnings: list[str] = field(default_factory=list)
    pii_detected: bool = False
    should_escalate: bool = False

class InputGuard:
    """
    Validates and sanitizes ticket content before agent processing.
    """
    def __init__(self) -> None:
        self.injection_regexes = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
        self.rate_limits = {} # Map identifier -> list of timestamps
        self.rate_lock = threading.Lock()
        logger.info("InputGuard initialized.")

    def check_prompt_injection(self, content: str) -> list[str]:
        """Detects if ticket content contains prompt injection patterns."""
        warnings = []
        if not content:
            return warnings
            
        content_lower = content.lower()
        for rx in self.injection_regexes:
            match = rx.search(content_lower)
            if match:
                warnings.append(f"Prompt injection pattern detected: '{match.group()[:50]}'")
        return warnings

    def sanitize_html(self, content: str) -> str:
        """Removes dangerous HTML elements (script, iframe, event handlers)."""
        if not content:
            return content
        sanitized = content
        for pattern, replacement, flags in SANITIZE_PATTERNS:
            sanitized = re.sub(pattern, replacement, sanitized, flags=flags)
        return sanitized

    def check_rate_limit(self, identifier: str, limit: int = 15, window: int = 60) -> bool:
        """
        Thread-safe sliding window rate-limiter.
        Allows up to `limit` requests per `window` seconds per identifier.
        Returns True if ALLOWED, False if BLOCKED.
        """
        if not identifier:
            return True
            
        now = time.time()
        with self.rate_lock:
            timestamps = self.rate_limits.get(identifier, [])
            # Filter out timestamps older than the sliding window
            timestamps = [ts for ts in timestamps if now - ts < window]
            
            if len(timestamps) >= limit:
                # Exceeded rate limit!
                self.rate_limits[identifier] = timestamps
                return False
                
            timestamps.append(now)
            self.rate_limits[identifier] = timestamps
            return True

    def check(self, ticket_content: str, customer_id: str = "unknown") -> GuardrailResult:
        """
        Executes pre-processing checks.
        Enforces prompt injection blocking, HTML sanitization, PII masking, and rate limiting.
        """
        result = GuardrailResult()
        content = ticket_content or ""

        # 1. Enforce Rate Limiting
        if not self.check_rate_limit(customer_id):
            result.is_safe = False
            result.should_escalate = True
            result.warnings.append("Rate limit exceeded for customer identifier.")
            logger.warning(f"Rate limit exceeded for identifier: {customer_id}")

        # 2. Check for Prompt Injection
        injection_warnings = self.check_prompt_injection(content)
        if injection_warnings:
            result.is_safe = False
            result.should_escalate = True
            result.warnings.extend(injection_warnings)
            logger.warning(f"Prompt injection flagged: {injection_warnings}")

        # 3. Sanitize HTML
        content = self.sanitize_html(content)

        # 4. Mask PII
        masked_content, pii_found = PIIGuard.detect_and_mask(content)
        if pii_found:
            result.pii_detected = True
            result.warnings.append("Sensitive PII detected and masked.")

        result.sanitized_content = masked_content
        return result

# Singleton module instance
_guard = None
_lock = threading.Lock()

def get_input_guard() -> InputGuard:
    global _guard
    with _lock:
        if _guard is None:
            _guard = InputGuard()
        return _guard
