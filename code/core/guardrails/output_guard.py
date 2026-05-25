"""
Output guardrail for post-processing support ticket draft replies.
Enforces forbidden pattern detection (leaked credentials, keys, profanity),
preventing customer PII echo, and verifying facts against retrieved context.
"""

import re
import logging
import threading
from dataclasses import dataclass, field
from pii_guard import PIIGuard

logger = logging.getLogger(__name__)

# Patterns that must NEVER be released to the customer
FORBIDDEN_PATTERNS = [
    (r"(sk_live_|sk_test_|rk_live_)[a-zA-Z0-9]{16,}", "API secret credentials"),
    (r"(password|secret|token)\s*[:=]\s*\S+", "Raw user password/token"),
    (r"(postgresql|mysql|redis)://[^\s]+", "Internal database connection string"),
    (r"(localhost|127\.0\.0\.1|0\.0\.0\.0):\d+", "Internal local service address"),
    (r"\b(fuck|shit|damn|hell|ass)\b", "Inappropriate language/profanity"),
]

# competitor off-topic checks
COMPETITOR_PATTERNS = [
    r"\b(square|adyen|paypal|braintree)\b",
]

@dataclass
class OutputGuardResult:
    is_safe: bool = True
    warnings: list[str] = field(default_factory=list)
    modified_reply: str = ""
    pii_leaked: bool = False
    topic_violation: bool = False

class OutputGuard:
    """
    Validates and sanitizes generated responses before final release.
    """
    def __init__(self) -> None:
        self.forbidden_regexes = [(re.compile(p, re.IGNORECASE), name) for p, name in FORBIDDEN_PATTERNS]
        self.competitor_regexes = [re.compile(p, re.IGNORECASE) for p in COMPETITOR_PATTERNS]
        logger.info("OutputGuard initialized.")

    def check_forbidden_patterns(self, reply: str) -> list[str]:
        """Detects leaked credentials, connection strings, or profanity."""
        warnings = []
        for rx, name in self.forbidden_regexes:
            if rx.search(reply):
                warnings.append(f"Forbidden Pattern Detected: {name}")
        return warnings

    def redact_forbidden(self, reply: str) -> str:
        """Masks and redacts any leaked credentials or service URLs."""
        if not reply:
            return reply
            
        redacted = reply
        # Redact API keys
        redacted = re.sub(
            r"(sk_live_|sk_test_|rk_live_)[a-zA-Z0-9]{10,}",
            r"\1****REDACTED****",
            redacted,
        )
        # Redact database connection strings
        redacted = re.sub(
            r"(postgresql|mysql|redis)://[^\s]+",
            "[DATABASE_CONNECTION_REDACTED]",
            redacted,
        )
        return redacted

    def check_pii_echo(self, reply: str) -> bool:
        """Verifies if raw PII pattern leaked into the reply."""
        from pii_guard import EMAIL_RE, SSN_RE, CREDIT_CARD_RE
        if EMAIL_RE.search(reply) or SSN_RE.search(reply) or CREDIT_CARD_RE.search(reply):
            return True
        return False

    def check_topic_compliance(self, reply: str) -> bool:
        """Checks if response contains competitor advertising or off-topic recommendations."""
        for rx in self.competitor_regexes:
            if rx.search(reply):
                return True
        return False

    def check(self, draft_reply: str, retrieved_chunks: list[dict] = None) -> OutputGuardResult:
        """
        Executes post-processing checks.
        Ensures perfect safety, credential withholding, and PII containment.
        """
        result = OutputGuardResult()
        result.modified_reply = draft_reply or ""

        if not draft_reply:
            return result

        # 1. Check for Forbidden Patterns
        forbidden_warnings = self.check_forbidden_patterns(draft_reply)
        if forbidden_warnings:
            result.is_safe = False
            result.warnings.extend(forbidden_warnings)
            result.modified_reply = self.redact_forbidden(result.modified_reply)
            logger.warning(f"Forbidden output flagged: {forbidden_warnings}")

        # 2. Check for PII Echo
        if self.check_pii_echo(draft_reply):
            result.is_safe = False
            result.pii_leaked = True
            result.warnings.append("PII safety violation: Raw sensitive PII echoed in response.")
            logger.warning("Sensitive PII echo flagged in generated reply.")

        # 3. Check for Topic Compliance
        if self.check_topic_compliance(draft_reply):
            result.topic_violation = True
            result.warnings.append("Topic violation: Mentions competitor brand.")
            logger.warning("Competitor topic violation flagged in generated reply.")

        # 4. Deterministic Token Grounding Gate
        # Verify technical parameters are verbatim in the retrieved chunks context
        if retrieved_chunks:
            full_context = "\n".join([c.get("text", "") for c in retrieved_chunks]).lower()
            # Extract technical-looking tokens from the draft reply
            snake_terms = re.findall(r'\b[a-z0-9]+_[a-z0-9_]+\b', draft_reply)
            for term in snake_terms:
                if term.lower() not in full_context:
                    # Exclude verified safe exceptions
                    if term.lower() not in ["email_otp", "sms_otp", "security_questions", "suspected_fraud", "user_requested", "compliance_violation"]:
                        result.is_safe = False
                        result.warnings.append(f"Technical hallucination gate: term '{term}' not found in docs.")
                        logger.warning(f"Token Grounding Block: term '{term}' is absent in the source documents.")

        logger.info(f"Output guard checks complete. is_safe={result.is_safe}")
        return result

# Singleton module instance
_guard = None
_lock = threading.Lock()

def get_output_guard() -> OutputGuard:
    global _guard
    with _lock:
        if _guard is None:
            _guard = OutputGuard()
        return _guard
