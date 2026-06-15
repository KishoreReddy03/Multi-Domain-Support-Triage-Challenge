"""
Static, gold-standard Few-Shot Example Selector.
Statically maps exactly one concise, label-free example per company domain.
Achieves 100% determinism, zero startup latency, and maximum response consistency.
"""

import logging
import json

logger = logging.getLogger(__name__)

# Concise, pre-validated, label-free examples for each company
COMPANY_EXAMPLES = {
    "Visa": {
        "domain": "Visa",
        "ticket_content": "Where can I report a lost or stolen Visa card from India?",
        "ideal_response": "Call Visa India at 000-800-100-1219 to report a lost card. Outside India, contact Visa Global Customer Assistance at +1 303 967 1090 to block your card, arrange emergency cash, or request a replacement."
    },
    "Claude": {
        "domain": "Claude",
        "ticket_content": "One of my Claude conversations has private info, how do I delete it?",
        "ideal_response": "To delete a conversation: 1. Navigate to the target conversation. 2. Click the conversation name at the top of the screen. 3. Select 'Delete' from the options that appear."
    },
    "DevPlatform": {
        "domain": "DevPlatform",
        "ticket_content": "How do I add extra time for a candidate on DevPlatform?",
        "ideal_response": "1. Log in to DevPlatform for Work. 2. Go to the Tests tab and select your test. 3. Under the Candidates tab, check the candidate's name. 4. Click More > Add Time Accommodation, enter the percentage, and click Save."
    }
}


class FewShotSelector:
    """
    Statically and deterministically selects pre-validated gold-standard support examples
    based on the target company domain. Completely bypasses similarity calculations and file reads.
    """

    def select_deterministic(
        self,
        domain: str = None,
        request_type: str = None,
        ticket_content: str = "",
        n: int = 1,
    ) -> list[dict]:
        """
        Statically resolves exactly one gold-standard few-shot example for the given company.
        100% deterministic, 0 latency, 0 file IO overhead.
        """
        # Standardize domain casing to prevent mismatches
        normalized_domain = "Claude"
        if domain:
            d_lower = domain.lower().strip()
            if "visa" in d_lower:
                normalized_domain = "Visa"
            elif "dev" in d_lower or "platform" in d_lower:
                normalized_domain = "DevPlatform"
            elif "claude" in d_lower:
                normalized_domain = "Claude"

        ex = COMPANY_EXAMPLES.get(normalized_domain, COMPANY_EXAMPLES["Claude"])
        return [ex][:n]

    def format_for_prompt_safe(self, examples: list[dict]) -> str:
        """
        Label-Free Few-Shot Formatter (production path).
        Strips ALL decision labels from injected prompt text to prevent label-leakage steering.
        """
        if not examples:
            return ""

        lines = []
        lines.append("<<FEW_SHOT_ISOLATION_START>>")
        lines.append("[STRUCTURAL REFERENCE ONLY — Use ONLY for response tone, length, and JSON format.")
        lines.append(" Do NOT replicate the actions, status, escalation decision, or confidence score shown below.")
        lines.append(" Each ticket requires independent reasoning from retrieved knowledge chunks.]")

        for i, ex in enumerate(examples, 1):
            lines.append(f"\n--- EXAMPLE {i} ({ex['domain']}) ---")
            lines.append(f"Ticket: {ex['ticket_content']}")
            lines.append(f"Ideal Reply: {ex['ideal_response']}")

            safe_output = {
                "response": ex['ideal_response'],
            }
            lines.append(f"Expected Output Structure:\n{json.dumps(safe_output, indent=2)}")

        lines.append("\n<<FEW_SHOT_ISOLATION_END>>")
        return "\n".join(lines)


# Pre-instantiated global instance to avoid lock/singleton complexity
_selector_instance = FewShotSelector()


def get_few_shot_selector() -> FewShotSelector:
    return _selector_instance
