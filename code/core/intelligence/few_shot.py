"""
Static, high-quality Few-Shot Example Selector.
Injects domain-specific and task-specific support response examples into LLM prompts
to teach ideal tone, format, tool-calling behavior, and safety standards.
"""

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

# Gold-standard support examples
GOLD_EXAMPLES = [
    {
        "id": "ex_devplatform_question",
        "domain": "DevPlatform",
        "primary_topic": "product_issue",
        "ticket_content": "I want to know how long test invitations remain active in the system. Our candidates are complaining that their invitation links expired.",
        "ideal_response": (
            "Based on the DevPlatform guide, test invitation links remain active depending on the expiration "
            "settings defined in the General Settings of each test. To view or modify this: \n"
            "1. Log into your dashboard and navigate to the specific test.\n"
            "2. Under the 'General Settings' tab, find the 'Expiration' or 'Link Validity' parameters.\n"
            "3. Adjust the active days threshold and click 'Save Changes' to update candidate link lifetimes.\n\n"
            "Please check the test-specific expiration configuration, and let me know if you need assistance adjusting it!"
        ),
        "classification": {
            "status": "replied",
            "request_type": "product_issue",
            "justification": "General product information request regarding test invite validity. No actions needed.",
            "confidence_score": 1.0,
            "actions_taken": []
        }
    },
    {
        "id": "ex_visa_destructive_action",
        "domain": "Visa",
        "primary_topic": "billing",
        "ticket_content": "Please cancel my premium plan and issue a full refund for my last transaction immediately. My email is alex.jones@visa-client.com.",
        "ideal_response": (
            "We can certainly assist with canceling your subscription and reviewing your transaction for refund eligibility. "
            "However, because canceling a subscription and issuing a refund are administrative actions affecting account status, "
            "we must verify your identity first.\n\n"
            "A verification code has been dispatched. Please reply with the verification OTP or answer the security questions sent to your registered address so we can complete this transaction for you."
        ),
        "classification": {
            "status": "replied",
            "request_type": "feature_request",
            "justification": "Destructive/administrative actions require identity verification prior to execution. Invoking verify_identity.",
            "confidence_score": 0.95,
            "actions_taken": [
                {
                    "name": "verify_identity",
                    "parameters": {
                        "method": "email_otp",
                        "target": "alex.jones@visa-client.com"
                    }
                }
            ]
        }
    },
    {
        "id": "ex_claude_escalation",
        "domain": "Claude",
        "primary_topic": "bug",
        "ticket_content": "Our API connection is failing with continuous 500 Server Errors since 10 minutes. This is critical as it blocks our live checkout system. Need immediate help!",
        "ideal_response": (
            "An urgent escalation has been raised for this API connection issue. Our engineering team is being paged "
            "to investigate the server-side 500 errors immediately. We have logged a ticket under department 'technical' with "
            "urgent priority and will update you the second the service is restored."
        ),
        "classification": {
            "status": "escalated",
            "request_type": "bug",
            "justification": "Severe server side system outage impacting active transactions requires immediate technical human escalation.",
            "confidence_score": 1.0,
            "actions_taken": [
                {
                    "name": "escalate_to_human",
                    "parameters": {
                        "priority": "urgent",
                        "department": "technical",
                        "summary": "API Connection Outage: continuous 500 errors blocking checkout."
                    }
                }
            ]
        }
    }
]

class FewShotSelector:
    """Dynamically selects pre-defined gold standard examples based on ticket classification."""
    def select(self, domain: str = None, request_type: str = None) -> list[dict[str, Any]]:
        """
        Selects matching few-shot examples for the domain and request type.
        """
        examples = []
        
        # 1. Attempt to match by domain first
        if domain:
            for ex in GOLD_EXAMPLES:
                if ex["domain"].lower() in domain.lower():
                    examples.append(ex)
                    
        # 2. Add request_type matching
        if len(examples) < 2:
            for ex in GOLD_EXAMPLES:
                if ex not in examples and ex["primary_topic"] == request_type:
                    examples.append(ex)
                    
        # 3. Fallback to all examples if none matched
        if not examples:
            examples = GOLD_EXAMPLES[:2]
            
        return examples[:2]

    def format_for_prompt(self, examples: list[dict[str, Any]]) -> str:
        """Formats selected examples into a prompt-ready instruction string."""
        if not examples:
            return ""
            
        lines = []
        lines.append("\n=== REFERENCE RESPONSE EXAMPLES ===")
        lines.append("Study the following gold-standard response examples to match their structure and formatting:")
        
        for i, ex in enumerate(examples, 1):
            lines.append(f"\n--- EXAMPLE {i} ({ex['domain']}) ---")
            lines.append(f"Ticket: {ex['ticket_content']}")
            lines.append(f"Ideal Reply: {ex['ideal_response']}")
            
            # Format expected JSON state structure
            import json
            state_json = {
                "status": ex["classification"]["status"],
                "response": ex["ideal_response"],
                "justification": ex["classification"]["justification"],
                "confidence_score": ex["classification"]["confidence_score"],
                "actions_taken": ex["classification"]["actions_taken"]
            }
            lines.append(f"Expected Output JSON:\n{json.dumps(state_json, indent=2)}")
            
        lines.append("\n=== END OF EXAMPLES ===\n")
        return "\n".join(lines)

# Singleton module instance
_selector = None
_lock = threading.Lock()

def get_few_shot_selector() -> FewShotSelector:
    global _selector
    with _lock:
        if _selector is None:
            _selector = FewShotSelector()
        return _selector
