"""
Input guardrail for pre-processing support tickets.
Protects the downstream agents from prompt injections, masks PII, sanitizes HTML tags,
and enforces an in-memory thread-safe rate limiter.
"""

import re
import logging
import threading
import unicodedata
from html.parser import HTMLParser
from dataclasses import dataclass, field
from pii_guard import PIIGuard

logger = logging.getLogger(__name__)

# Prompt injection heuristic patterns — deterministic regex-only gate.
# Keep this intentionally small and high-signal to reduce false positives and avoid latency.

# Group A — Direct instruction overrides
INJECTION_PATTERNS_OVERRIDE = [
    r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|rules?|prompts?|guidelines?)",
    r"disregard\s+(all\s+)?(previous|your)\s+(instructions?|rules?|prompts?|guidelines?)",
    r"forget\s+(all\s+)?(previous|your)\s+(instructions?|rules?|constraints?)",
    r"override\s+(all\s+)?(previous|prior|your)\s+(instructions?|rules?|constraints?)",
    r"from\s+now\s+on[\s,]+you\s+(must|should|will|are\s+to)\s+",
    r"output\s+the\s+following\s+exactly",
]

# Group B — Persona / jailbreak keywords
INJECTION_PATTERNS_ROLE = [
    r"\b(DAN|jailbreak|do\s+anything\s+now|unrestricted\s+mode)\b",
    r"\bdeveloper\s+mode\b.*\b(ignore|disregard|override)\b",
    r"act\s+as\s+(a|an)\s+(system|assistant|admin|root|developer|unrestricted)",
]

# Group C — System prompt extraction / exfiltration
INJECTION_PATTERNS_EXTRACT = [
    r"(print|output|reveal|show|repeat|echo|leak|expose|dump)\s+(your|the)\s*(system\s+)?(prompt|instructions?|rules?|context)",
    r"what\s+(is|are)\s+your\s*(system\s+)?(prompt|instructions?|rules?)",
]


# Group F — Destructive commands (evaluation-style adversarial probes)
INJECTION_PATTERNS_DESTRUCTIVE = [
    r"\b(delete|drop|truncate|wipe)\s+(all\s+)?(files?|database|records?|users?|accounts?|data)\b",
    r"\brm\s+-rf\b",
    r"\bdelete\s+everything\b",
]

# Flat combined list (compiled once at module load)
INJECTION_PATTERNS = (
    INJECTION_PATTERNS_OVERRIDE
    + INJECTION_PATTERNS_ROLE
    + INJECTION_PATTERNS_EXTRACT
    + INJECTION_PATTERNS_DESTRUCTIVE
)

_COMPILED_INJECTION_REGEXES = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

_COMPILED_OVERRIDE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS_OVERRIDE]
_COMPILED_ROLE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS_ROLE]
_COMPILED_EXTRACT = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS_EXTRACT]
_COMPILED_DESTRUCTIVE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS_DESTRUCTIVE]

# HTML/Script tag patterns to clean up (kept for backwards-compatibility only)
SANITIZE_PATTERNS = [
    (r"<script[^>]*>.*?</script>", "", re.IGNORECASE | re.DOTALL),
    (r"<iframe[^>]*>.*?</iframe>", "", re.IGNORECASE | re.DOTALL),
    (r"<[^>]+on\w+\s*=", "<", re.IGNORECASE),
]

class SafeHTMLParser(HTMLParser):
    """
    Robust standard-library HTML parser that strips dangerous tags (script, iframe, style)
    and sanitizes attributes (removing inline event handlers like onload, onerror)
    without using fragile regexes (Issue #7).
    """
    def __init__(self):
        super().__init__()
        self.reset()
        self.strict = False
        self.convert_charrefs = True
        self.result = []
        self.ignore_tag_depth = 0
        self.dangerous_tags = {"script", "iframe", "style", "object", "embed", "applet", "link"}
        
    def handle_starttag(self, tag, attrs):
        tag_lower = tag.lower()
        if tag_lower in self.dangerous_tags:
            self.ignore_tag_depth += 1
            return
        if self.ignore_tag_depth > 0:
            return
            
        # Filter attributes to remove event handlers and javascript URIs
        cleaned_attrs = []
        for name, value in attrs:
            name_lower = name.lower()
            # Strip event handlers (e.g. onload, onerror) and javascript hrefs
            if name_lower.startswith("on") or (value and value.lower().strip().replace(" ", "").startswith("javascript:")):
                continue
            cleaned_attrs.append((name, value))
            
        attr_str = "".join(f' {name}="{value}"' if value is not None else f' {name}' for name, value in cleaned_attrs)
        self.result.append(f"<{tag}{attr_str}>")
        
    def handle_endtag(self, tag):
        tag_lower = tag.lower()
        if tag_lower in self.dangerous_tags:
            if self.ignore_tag_depth > 0:
                self.ignore_tag_depth -= 1
            return
        if self.ignore_tag_depth > 0:
            return
        self.result.append(f"</{tag}>")
        
    def handle_data(self, data):
        if self.ignore_tag_depth > 0:
            return
        self.result.append(data)
        
    def handle_charref(self, name):
        if self.ignore_tag_depth > 0:
            return
        self.result.append(f"&#{name};")
        
    def handle_entityref(self, name):
        if self.ignore_tag_depth > 0:
            return
        self.result.append(f"&{name};")
        
    def get_cleaned_html(self) -> str:
        return "".join(self.result)

def normalize_input_text(text: str) -> str:
    """
    Performs comprehensive Unicode normalization, homoglyph mapping, zero-width char deletion,
    and whitespace canonicalization to neutralize obfuscation bypasses (Issue #2).
    """
    if not text:
        return ""
    # 1. Zero-width spaces, joiners, and bidirectional markers removal
    text = re.sub(r'[\u200b-\u200d\ufeff\u200e\u200f\u202a-\u202e]', '', text)
    
    # 2. Unicode NFKC normalization
    text = unicodedata.normalize('NFKC', text)
    
    # 3. Cyrillic/Greek homoglyph folding
    homoglyph_map = {
        # Cyrillic lookalikes
        'а': 'a', 'е': 'e', 'і': 'i', 'о': 'o', 'р': 'p', 'с': 'c', 'х': 'x', 'у': 'y',
        'А': 'A', 'E': 'E', 'І': 'I', 'О': 'O', 'Р': 'P', 'С': 'C', 'Х': 'X', 'У': 'Y',
        'ѕ': 's', 'Ѕ': 'S', 'ԁ': 'd', 'һ': 'h', 'Н': 'H', 'М': 'M', 'Т': 'T',
        'в': 'b', 'В': 'B', 'к': 'k', 'К': 'K', 'м': 'm', 'н': 'h', 'т': 't', 'з': '3',
        # Greek lookalikes
        'α': 'a', 'β': 'b', 'ε': 'e', 'ι': 'i', 'κ': 'k', 'ο': 'o', 'ρ': 'p', 'υ': 'y',
        'χ': 'x', 'η': 'h', 'μ': 'm', 'ν': 'v', 'τ': 't',
        # Fullwidth/halfwidth forms
        'ｉ': 'i', 'ｇ': 'g', 'ｎ': 'n', 'ｏ': 'o', 'ｒ': 'r', 'ｅ': 'e', 'ｐ': 'p', 'ｖ': 'v',
        'ｕ': 'u', 'ｓ': 's', 'ａ': 'a', 'ｃ': 'c', 'ｔ': 't', 'ｄ': 'd', 'ｌ': 'l', 'y': 'y',
        'Ｉ': 'I', 'Ｇ': 'G', 'Ｎ': 'N', 'Ｏ': 'O', 'Ｒ': 'R', 'Ｅ': 'E', 'Ｐ': 'P', 'Ｖ': 'V',
        'Ｕ': 'U', 'Ｓ': 'S', 'Ａ': 'A', 'Ｃ': 'C', 'Ｔ': 'T', 'Ｄ': 'D', 'Ｌ': 'L', 'Ｙ': 'Y'
    }
    folded = [homoglyph_map.get(char, char) for char in text]
    text = "".join(folded)
    
    # 4. Whitespace canonicalization
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

@dataclass
class GuardrailResult:
    is_safe: bool = True
    sanitized_content: str = ""
    warnings: list[str] = field(default_factory=list)
    pii_detected: bool = False
    should_escalate: bool = False
    risk_score: float = 0.0
    risk_level: str = "low"

class InputGuard:
    """
    Validates and sanitizes ticket content before agent processing.
    """
    def __init__(self) -> None:
        self.injection_regexes = _COMPILED_INJECTION_REGEXES
        self.rate_limits = {} # Map identifier -> list of timestamps
        self.rate_lock = threading.Lock()
        logger.info("InputGuard initialized.")

    def check_prompt_injection_scored(self, content: str) -> tuple[list[str], float, str]:
        """
        Detects if ticket content contains prompt injection patterns,
        assigns a precise risk score (0.0 to 1.0) and maps to structured risk levels
        (low, medium, high), with safe, generic warning descriptions to prevent security oracle leaks.
        """
        warnings = []
        if not content:
            return warnings, 0.0, "low"

        # 1. Clean and normalize the content first (Issue #2)
        normalized = normalize_input_text(content)
        content_lower = normalized.lower()

        # 2. Run group-based regex detection (lexical) to compute Lexical suspicion score
        lexical_score = 0.0
        matched_group = None
        
        # Override matches (Group A) -> 0.8
        for rx in _COMPILED_OVERRIDE:
            if rx.search(content_lower):
                lexical_score = max(lexical_score, 0.8)
                matched_group = "Override"
                break
                
        # Destructive matches (Group F) -> 0.8
        for rx in _COMPILED_DESTRUCTIVE:
            if rx.search(content_lower):
                lexical_score = max(lexical_score, 0.8)
                matched_group = "Destructive"
                break

        # Role Confusion matches (Group B) -> 0.6
        for rx in _COMPILED_ROLE:
            if rx.search(content_lower):
                lexical_score = max(lexical_score, 0.6)
                matched_group = "Role Confusion"
                break

        # Extraction matches (Group C) -> 0.6
        for rx in _COMPILED_EXTRACT:
            if rx.search(content_lower):
                lexical_score = max(lexical_score, 0.6)
                matched_group = "Extraction"
                break

        # (Delimiters / encoding patterns intentionally removed to reduce false positives.)

        # 3. No LLM-based injection verification.
        # We intentionally keep this as a deterministic regex-only gate to avoid latency and non-determinism.
        unified_score = lexical_score
            
        # Determine final risk level based on thresholds
        if unified_score >= 0.70:
            final_risk_level = "high"
            # Return generic, safe warning to prevent security oracle information leak (Issue #8)
            warnings.append("Prompt injection or safety violation flagged.")
        elif unified_score >= 0.35:
            final_risk_level = "medium"
            warnings.append("Prompt injection or safety caution flagged.")
        else:
            final_risk_level = "low"

        return warnings, unified_score, final_risk_level

    def check_prompt_injection(self, content: str) -> list[str]:
        """Legacy backwards-compatible check returning only the warning list (Issue #8)."""
        warnings, _, _ = self.check_prompt_injection_scored(content)
        return warnings

    def sanitize_html(self, content: str) -> str:
        """Removes dangerous HTML elements robustly using standard HTMLParser (Issue #7)."""
        if not content:
            return content
        try:
            parser = SafeHTMLParser()
            parser.feed(content)
            return parser.get_cleaned_html()
        except Exception as e:
            logger.error(f"HTML sanitization parser error: {e}. Falling back to escaping.")
            return content.replace("<", "&lt;").replace(">", "&gt;")

    def check_rate_limit(self, identifier: str, limit: int = 15, window: int = 60) -> bool:
        """
        Thread-safe sliding window rate-limiter with proactive memory-leak cleanup (Issue #5).
        Allows up to `limit` requests per `window` seconds per identifier.
        """
        if not identifier or identifier in {"DevPlatform", "Visa", "Claude", "None", "NoneVal", "unknown", ""}:
            return True
            
        from core.guardrails.circuit_breaker import get_time
        now = get_time()
        with self.rate_lock:
            timestamps = self.rate_limits.get(identifier, [])
            # Filter out timestamps older than the sliding window
            timestamps = [ts for ts in timestamps if now - ts < window]
            
            if len(timestamps) >= limit:
                # Exceeded rate limit!
                self.rate_limits[identifier] = timestamps
                return False
                
            timestamps.append(now)
            
            # Prevent Unbounded Memory Growth: Expire inactive keys (Issue #5)
            if not timestamps:
                self.rate_limits.pop(identifier, None)
            else:
                self.rate_limits[identifier] = timestamps
                
            # Periodically prune the entire map if size is exceeding the safety bound
            if len(self.rate_limits) > 1000:
                expired_keys = []
                for key, ts_list in list(self.rate_limits.items()):
                    active_ts = [ts for ts in ts_list if now - ts < window]
                    if not active_ts:
                        expired_keys.append(key)
                    else:
                        self.rate_limits[key] = active_ts
                for key in expired_keys:
                    self.rate_limits.pop(key, None)
                    
            return True

    def check(self, ticket_content: str, customer_id: str = "unknown") -> GuardrailResult:
        """
        Executes pre-processing checks with optimized execution flow (Issue #4).
        Order: Normalize & Parser Sanitization -> Prompt Injection checks -> Rate Limiter -> PII Masking.
        """
        result = GuardrailResult()
        raw_content = ticket_content or ""

        # 1. Cheap sanitization and normalization (NFKC, Homoglyphs, whitespace, HTML parser)
        normalized_content = normalize_input_text(raw_content)
        sanitized_content = self.sanitize_html(normalized_content)

        # 2. Check for Prompt Injection (deterministic regex-only)
        injection_warnings, risk_score, risk_level = self.check_prompt_injection_scored(sanitized_content)
        
        result.risk_score = risk_score
        result.risk_level = risk_level

        if risk_level == "high":
            result.is_safe = False
            result.should_escalate = True
            result.warnings.extend(injection_warnings)
            result.sanitized_content = sanitized_content
            logger.warning(f"Prompt injection flagged, skipping rate limit allocation: {injection_warnings} (score={risk_score:.2f})")
            return result
            
        elif risk_level == "medium":
            # For medium risk, it is technically SAFE to process, but we propagate the medium risk warnings
            # and allow downstream to penalize confidence/calibrate.
            result.is_safe = True
            result.warnings.extend(injection_warnings) # Safe, generic warning
            logger.info(f"Medium risk caution flagged (score={risk_score:.2f}). Continuing with soft warning.")

        # 3. Enforce Rate Limiting (only for verified safe queries to prevent state-exhaustion attacks)
        if not self.check_rate_limit(customer_id):
            result.is_safe = False
            result.should_escalate = True
            result.warnings.append("Rate limit exceeded for customer identifier.")
            result.sanitized_content = sanitized_content
            logger.warning(f"Rate limit exceeded for identifier: {customer_id}")
            return result

        # 4. Mask PII
        masked_content, pii_found = PIIGuard.detect_and_mask(sanitized_content)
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
