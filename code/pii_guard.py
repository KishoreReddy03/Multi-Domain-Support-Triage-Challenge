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
CREDIT_CARD_RE = re.compile(r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b|\b\d{13,16}\b')
API_KEY_RE = re.compile(r'\b(?:sk|pk|cs|txn|ch)_(?:live|test)_[a-zA-Z0-9]{8,}\b')

class PIIGuard:
    @staticmethod
    def detect_and_mask(text):
        """
        Scans the text for PII.
        Returns (masked_text, pii_detected_bool).
        """
        if not text:
            return text, False

        detected = False
        masked_text = text

        # 1. Check API Keys / Tokens
        if API_KEY_RE.search(masked_text):
            detected = True
            masked_text = API_KEY_RE.sub("[API_KEY]", masked_text)

        # 2. Check Emails
        if EMAIL_RE.search(masked_text):
            detected = True
            masked_text = EMAIL_RE.sub("[EMAIL]", masked_text)

        # 3. Check SSNs
        if SSN_RE.search(masked_text):
            detected = True
            masked_text = SSN_RE.sub("[SSN]", masked_text)

        # 4. Check Credit Cards
        if CREDIT_CARD_RE.search(masked_text):
            detected = True
            masked_text = CREDIT_CARD_RE.sub("[CREDIT_CARD]", masked_text)

        # 5. Check Phone numbers
        if PHONE_RE.search(masked_text):
            detected = True
            # Let's be careful not to mask simple years/numbers, so we only use phone regex
            # that has enough formatting or standard length.
            detected = True
            masked_text = PHONE_RE.sub("[PHONE]", masked_text)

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
        return cleaned

if __name__ == "__main__":
    # Test cases
    test_text = "Hi support, my email is john.doe@gmail.com, SSN is 123-45-6789 and my card is 1234-5678-1234-5678. Also my transaction ID is txn_live_abc123xyz789."
    masked, detected = PIIGuard.detect_and_mask(test_text)
    print("Original:", test_text)
    print("Masked  :", masked)
    print("Detected:", detected)
    print("Cleaned Response:", PIIGuard.clean_response("Sure, I see [EMAIL] and [CREDIT_CARD]."))
