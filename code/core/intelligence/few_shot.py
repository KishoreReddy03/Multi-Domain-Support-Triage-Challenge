"""
Static, high-quality Few-Shot Example Selector.
Injects domain-specific and task-specific support response examples into LLM prompts
to teach ideal tone, format, tool-calling behavior, and safety standards.
"""

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

import os
import csv
import json
import random

def load_sample_examples() -> list[dict[str, Any]]:
    examples = []
    sample_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "support_tickets", "sample_support_tickets.csv")
    if not os.path.exists(sample_path):
        return []
    
    with open(sample_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            # Parse actions_taken if possible
            actions_taken = []
            if row.get("Actions Taken"):
                try:
                    actions_taken = json.loads(row.get("Actions Taken", "[]"))
                except:
                    pass
            
            ex = {
                "id": f"sample_{i}",
                "domain": row.get("Company", ""),
                "primary_topic": row.get("Request Type", ""),
                "ticket_content": row.get("Issue", ""),
                "ideal_response": row.get("Response", ""),
                "classification": {
                    "status": row.get("Status", "replied"),
                    "request_type": row.get("Request Type", "product_issue"),
                    "justification": row.get("Justification", ""),
                    "confidence_score": float(row.get("Confidence Score") or 0.9),
                    "actions_taken": actions_taken
                }
            }
            examples.append(ex)
    return examples

class FewShotSelector:
    """Dynamically selects pre-defined gold standard examples based on ticket classification."""
    def __init__(self):
        self.all_examples = load_sample_examples()
        
    def select(self, domain: str = None, request_type: str = None) -> list[dict[str, Any]]:
        """
        Selects matching few-shot examples for the domain and request type.
        """
        if not self.all_examples:
            return []
            
        examples = []
        
        # 1. Attempt to match by domain first
        domain_matches = [ex for ex in self.all_examples if domain and ex["domain"].lower() == domain.lower()]
        
        # Add random from domain matches
        if domain_matches:
            examples.extend(random.sample(domain_matches, min(1, len(domain_matches))))
            
        # 2. Add request_type matching
        type_matches = [ex for ex in self.all_examples if request_type and ex["primary_topic"] == request_type and ex not in examples]
        if type_matches:
            examples.extend(random.sample(type_matches, min(1, len(type_matches))))
            
        # 3. Fallback to all examples if none matched
        if len(examples) < 2:
            remaining = [ex for ex in self.all_examples if ex not in examples]
            if remaining:
                examples.extend(random.sample(remaining, min(2 - len(examples), len(remaining))))
            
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
            
            ticket_snippet = ex['ticket_content']
            if isinstance(ticket_snippet, str) and len(ticket_snippet) > 400:
                ticket_snippet = ticket_snippet[:400] + "... (truncated)"
            lines.append(f"Ticket: {ticket_snippet}")
            
            ideal_snippet = ex['ideal_response']
            if isinstance(ideal_snippet, str) and len(ideal_snippet) > 400:
                ideal_snippet = ideal_snippet[:400] + "... (truncated)"
            lines.append(f"Ideal Reply: {ideal_snippet}")
            
            # Format expected JSON state structure
            import json
            justification_snippet = ex["classification"]["justification"]
            if isinstance(justification_snippet, str) and len(justification_snippet) > 150:
                justification_snippet = justification_snippet[:150] + "..."
            state_json = {
                "status": ex["classification"]["status"],
                "response": ideal_snippet,
                "justification": justification_snippet,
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
