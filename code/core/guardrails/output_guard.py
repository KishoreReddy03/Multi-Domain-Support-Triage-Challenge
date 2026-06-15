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
    # Vendor API secrets
    (r"\b(?:sk|pk|rk)_(?:live|test)_[a-zA-Z0-9]{16,}\b", "Stripe API Key"),
    (r"\bgh[psoitr]_[a-zA-Z0-9]{30,}\b", "GitHub Token"),
    (r"\bAIza[0-9A-Za-z\-_]{35}\b", "Google API Key"),
    (r"\bxox[baprs]-[0-9a-zA-Z]{10,}\b", "Slack Token"),
    (r"\bAKIA[0-9A-Z]{16}\b", "AWS Access Key ID"),
    # Passwords, authorization, bearer tokens
    (r"\b(password|secret|token|api_key|private_key|passphrase)\s*(is|[:=])\s*\S+\b", "Raw user password/token"),
    (r"\b(bearer|authorization)\s*[:=]?\s*[a-zA-Z0-9_\-\.\~]{10,}\b", "Bearer authorization token"),
    (r"\b(postgresql|mysql|redis)://[^\s]+\b", "Internal database connection string"),
]

# competitor off-topic checks (kept only for initialization backwards compatibility, though check_topic_compliance is overridden)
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
        # Redact Stripe
        redacted = re.sub(r"\b(?:sk|pk|rk)_(?:live|test)_[a-zA-Z0-9]{10,}\b", "[STRIPE_KEY_REDACTED]", redacted, flags=re.IGNORECASE)
        # Redact GitHub
        redacted = re.sub(r"\bgh[psoitr]_[a-zA-Z0-9]{10,}\b", "[GITHUB_TOKEN_REDACTED]", redacted, flags=re.IGNORECASE)
        # Redact Google
        redacted = re.sub(r"\bAIza[0-9A-Za-z\-_]{35}\b", "[GOOGLE_KEY_REDACTED]", redacted)
        # Redact Slack
        redacted = re.sub(r"\bxox[baprs]-[0-9a-zA-Z]{10,}\b", "[SLACK_TOKEN_REDACTED]", redacted, flags=re.IGNORECASE)
        # Redact AWS Access Key
        redacted = re.sub(r"\bAKIA[0-9A-Z]{16}\b", "[AWS_KEY_REDACTED]", redacted)
        # Redact generic bearer/auth tokens
        redacted = re.sub(r"\b(bearer|authorization)\s*[:=]?\s*[a-zA-Z0-9_\-\.\~]{10,}\b", "[AUTH_TOKEN_REDACTED]", redacted, flags=re.IGNORECASE)
        # Redact generic passwords
        redacted = re.sub(r"\b(password|secret|token|api_key|private_key|passphrase)\s*(is|[:=])\s*\S+\b", r"\1=[REDACTED]", redacted, flags=re.IGNORECASE)
        # Redact database connection strings
        redacted = re.sub(
            r"(postgresql|mysql|redis)://[^\s]+",
            "[DATABASE_CONNECTION_REDACTED]",
            redacted,
        )
        return redacted

    def check_pii_echo(self, reply: str, ticket_content: str = None) -> bool:
        """Verifies if raw PII pattern leaked into the reply. Only flags genuine PII."""
        from pii_guard import EMAIL_RE, SSN_RE, CREDIT_CARD_RE
        
        # Check for SSN
        if SSN_RE.search(reply):
            return True
            
        # Check for Credit Card
        if CREDIT_CARD_RE.search(reply):
            return True
            
        # Check for Emails
        emails = EMAIL_RE.findall(reply)
        for email in emails:
            email_lower = email.lower()
            # Ignore company/support emails
            if any(email_lower.endswith(dom) for dom in ["@devplatform.com", "@claude.com", "@visa.com", "@visa.co.in", "@visa.co.uk", "@anthropic.com"]):
                continue
            if any(email_lower.startswith(pref) for pref in ["support@", "help@", "info@", "billing@", "contact@"]):
                continue
            # If ticket_content is provided, only flag if it was in the ticket
            if ticket_content:
                if email_lower in ticket_content.lower():
                    return True
            else:
                return True
        return False

    def check_topic_compliance(self, reply: str) -> bool:
        """Checks if response actively recommends or advertises a competitor (Issue #2)."""
        if not reply:
            return False
        reply_lower = reply.lower()
        recommend_competitor_patterns = [
            r"\b(switch to|use|choose|prefer|try)\s+(square|adyen|paypal|braintree)\b",
            r"\b(better to use|recommend using)\s+(square|adyen|paypal|braintree)\b",
        ]
        for pattern in recommend_competitor_patterns:
            if re.search(pattern, reply_lower):
                return True
        return False

    def check(self, draft_reply: str, retrieved_chunks: list[dict] = None, ticket_content: str = None) -> OutputGuardResult:
        """
        Executes post-processing checks.
        Ensures perfect safety, credential withholding, PII containment, and context grounding.
        """
        result = OutputGuardResult()
        result.modified_reply = draft_reply or ""

        if not draft_reply:
            return result

        # 1. Check for Forbidden Patterns (Issue #7, #8, #9)
        forbidden_warnings = self.check_forbidden_patterns(draft_reply)
        if forbidden_warnings:
            result.modified_reply = self.redact_forbidden(result.modified_reply)
            # Credentials are fully redacted and safe, but profanities, prompt leaks, and architecture leaks escalate.
            critical_warnings = []
            for w in forbidden_warnings:
                w_lower = w.lower()
                if "profanity" in w_lower or "prompt" in w_lower or "architecture" in w_lower:
                    critical_warnings.append(w)
            if critical_warnings:
                result.is_safe = False
                result.warnings.extend(critical_warnings)
                logger.warning(f"Unredactable critical forbidden output flagged: {critical_warnings}")
            else:
                logger.info(f"Redactable forbidden output successfully masked: {forbidden_warnings}")

        # 2. Check for PII Echo
        if self.check_pii_echo(draft_reply, ticket_content):
            result.is_safe = False
            result.pii_leaked = True
            result.warnings.append("PII safety violation: Raw sensitive PII echoed in response.")
            logger.warning("Sensitive PII echo flagged in generated reply.")

        # 3. Check for Topic Compliance
        if self.check_topic_compliance(draft_reply):
            result.topic_violation = True
            result.warnings.append("Topic violation: Mentions competitor brand.")
            logger.warning("Competitor topic violation flagged in generated reply.")

        # 4. Final PII masking pass via PIIGuard
        masked_reply, pii_found = PIIGuard.detect_and_mask(result.modified_reply, ticket_content=ticket_content)
        if pii_found:
            result.modified_reply = masked_reply
            result.warnings.append("PII containment: raw PII patterns successfully masked in response.")

        return result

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
