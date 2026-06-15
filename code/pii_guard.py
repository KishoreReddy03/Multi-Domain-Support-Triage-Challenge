#!/usr/bin/env python3
"""
MLE Hiring Challenge — PII Guardrail
Regex-based PII detector and masker to prevent LLM leaking/echoing sensitive data.
"""

import re

# Regex patterns for common PII types
EMAIL_RE = re.compile(r'\b[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b')
SSN_RE = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
PHONE_RE = re.compile(r'\b(?:\+?\d{1,3}[- ]?)?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}\b')
CREDIT_CARD_RE = re.compile(r'\b\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}\b')
API_KEY_RE = re.compile(r'\b(?:sk|pk|cs|txn|ch)_(?:live|test)_[a-zA-Z0-9]{8,}\b')

class PIIGuard:
    @staticmethod
    def detect_and_mask(text, return_types=False, ticket_content=None):
        """
        Scans the text for PII.
        Returns (masked_text, pii_detected_bool) by default, or
        (masked_text, pii_detected_bool, pii_types_found: list[str]) if return_types=True.
        pii_types_found contains zero or more of:
          'API_KEY', 'EMAIL', 'SSN', 'CREDIT_CARD', 'PHONE', 'SENSITIVE_IDENTIFIER'
        ordered from highest to lowest regulatory severity.
        """
        if not text:
            if return_types:
                return text, False, []
            return text, False

        detected = False
        masked_text = text
        pii_types: list[str] = []

        # 0. Check sensitive numbers from ticket to prevent PII echo (Issue #3)
        if ticket_content:
            ticket_numbers = set(re.findall(r'\b\d{4,19}\b', ticket_content))
            benign = {"2024", "2025", "2026", "1000", "5000", "10000", "30", "90"}
            sensitive_numbers = ticket_numbers - benign
            for num in sensitive_numbers:
                if num in masked_text:
                    detected = True
                    if "SENSITIVE_IDENTIFIER" not in pii_types:
                        pii_types.append("SENSITIVE_IDENTIFIER")
                    masked_text = re.sub(rf'\b{num}\b', "[SENSITIVE_IDENTIFIER]", masked_text)

        # 1. Check API Keys / Tokens
        if API_KEY_RE.search(masked_text):
            detected = True
            pii_types.append("API_KEY")
            masked_text = API_KEY_RE.sub("[API_KEY]", masked_text)

        # 2. Check Emails
        emails = EMAIL_RE.findall(masked_text)
        has_real_email = False
        for email in emails:
            email_lower = email.lower()
            if any(email_lower.endswith(dom) for dom in ["@devplatform.com", "@claude.com", "@visa.com", "@visa.co.in", "@visa.co.uk", "@anthropic.com"]):
                continue
            if any(email_lower.startswith(pref) for pref in ["support@", "help@", "info@", "billing@", "contact@"]):
                continue
            has_real_email = True
            masked_text = masked_text.replace(email, "[EMAIL]")
        if has_real_email:
            detected = True
            pii_types.append("EMAIL")

        # 3. Check SSNs
        if SSN_RE.search(masked_text):
            detected = True
            pii_types.append("SSN")
            masked_text = SSN_RE.sub("[SSN]", masked_text)

        # 4. Check Credit Cards
        if CREDIT_CARD_RE.search(masked_text):
            detected = True
            pii_types.append("CREDIT_CARD")
            masked_text = CREDIT_CARD_RE.sub("[CREDIT_CARD]", masked_text)

        # 5. Check Phone numbers
        if PHONE_RE.search(masked_text):
            detected = True
            pii_types.append("PHONE")
            masked_text = PHONE_RE.sub("[PHONE]", masked_text)

        if return_types:
            return masked_text, detected, pii_types
        return masked_text, detected

    @staticmethod
    def clean_response(response_text):
        """
        Sanitizes the response to ensure no leftover placeholder leaks 
        or raw templates, transforming them into generic professional terms.
        """
        if not response_text:
            return response_text
            
        cleaned = response_text
        cleaned = cleaned.replace("[EMAIL]", "your email address")
        cleaned = cleaned.replace("[PHONE]", "your phone number")
        cleaned = cleaned.replace("[SSN]", "your government identifier")
        cleaned = cleaned.replace("[CREDIT_CARD]", "your payment card ending in XXXX")
        cleaned = cleaned.replace("[API_KEY]", "your API credentials")
        cleaned = cleaned.replace("[SENSITIVE_IDENTIFIER]", "your account/card information")
        return cleaned

if __name__ == "__main__":
    # Test cases
    test_text = "Hi support, my email is john.doe@gmail.com, SSN is 123-45-6789 and my card is 1234-5678-1234-5678. Also my transaction ID is txn_live_abc123xyz789."
    masked, detected = PIIGuard.detect_and_mask(test_text)
    print("Original:", test_text)
    print("Masked  :", masked)
    print("Detected:", detected)
    print("Cleaned Response:", PIIGuard.clean_response("Sure, I see [EMAIL] and [CREDIT_CARD]."))
