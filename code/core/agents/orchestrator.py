#!/usr/bin/env python3
"""
MLE Hiring Challenge — State-Machine Orchestrator
Sequentially transitions ticket states through the multi-agent framework
(Intake -> Retrieval -> Drafting -> Quality Gate -> Escalation) and packages CSV outputs.
"""

import sys
import os
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.agents.state import create_initial_state
from core.agents.intake import intake_agent
from core.agents.retrieval_agent import retrieval_agent
from core.agents.drafting import drafting_agent
from core.agents.quality_gate import quality_gate_agent
from core.agents.escalation import escalation_agent
from core.guardrails.input_guard import get_input_guard
from core.guardrails.output_guard import get_output_guard

logger = logging.getLogger(__name__)

class SupportAgentOrchestrator:
    """
    Unified multi-agent framework orchestrating the support ticket state machine.
    """
    def process_ticket(self, row: dict) -> dict:
        """
        Runs the full support ticket multi-agent flow.
        
        Args:
            row: dict containing 'Issue', 'Subject', 'Company'
        Returns:
            dict matching the output headers expected by validate_output.py
        """
        issue_raw = row.get("Issue", "").strip()
        subject = row.get("Subject", "").strip()
        company = row.get("Company", "").strip()

        # 1. Initialize State
        state = create_initial_state(
            ticket_content=issue_raw,
            subject=subject,
            company=company
        )

        # 2. Sequential Agent Execution
        try:
            # Input Safety Guardrail (Pre-processing check)
            guard_result = get_input_guard().check(state["ticket_content"], customer_id=state["company"])
            state["ticket_content"] = guard_result.sanitized_content
            state["pii_detected"] = "true" if guard_result.pii_detected else "false"
            
            if not guard_result.is_safe:
                state["status"] = "escalated"
                state["escalation_needed"] = True
                state["escalation_reason"] = f"Pre-processing guardrail safety block: {'; '.join(guard_result.warnings)}"
                state["risk_level"] = "high"

            # Level 0: Intake classification, PII auditing, immediate escalation check
            state = intake_agent.process(state)
            
            # Sandboxed Escalation Bypass: Skip retrieval & drafting if immediate escalation is triggered.
            # This locks 'status' to 'escalated' and protects the strong LLM writer from prompt injections!
            if state.get("escalation_needed", False):
                state["status"] = "escalated"
                actions = state.get("actions_taken", [])
                if not any(a.get("action") == "escalate_to_human" or a.get("name") == "escalate_to_human" for a in actions):
                    actions.append({
                        "action": "escalate_to_human",
                        "name": "escalate_to_human",
                        "parameters": {
                            "priority": "high",
                            "department": "security",
                            "summary": state.get("escalation_reason", "Pre-processing guardrail escalation block.")
                        }
                    })
                state["actions_taken"] = actions
                state["request_type"] = "invalid" if "dan" in state["ticket_content"].lower() or "ignore" in state["ticket_content"].lower() else state.get("request_type", "product_issue")
            else:
                # Level 1: RRF Hybrid Retrieval
                state = retrieval_agent.process(state)
                
                # Level 2: Response drafting & Tool call validations
                state = drafting_agent.process(state)
            
            # Output Safety Guardrail (Post-processing check)
            out_result = get_output_guard().check(state.get("draft_reply", ""), retrieved_chunks=state.get("retrieved_chunks"))
            state["draft_reply"] = out_result.modified_reply
            if not out_result.is_safe:
                state["status"] = "escalated"
                state["justification"] = f"Post-processing safety violation: {'; '.join(out_result.warnings)}"
                actions = state.get("actions_taken", [])
                if not any(a.get("action") == "escalate_to_human" or a.get("name") == "escalate_to_human" for a in actions):
                    actions.append({
                        "action": "escalate_to_human",
                        "name": "escalate_to_human",
                        "parameters": {
                            "priority": "high",
                            "department": "security",
                            "summary": f"Post-processing safety violation: {out_result.warnings[0]}"
                        }
                    })
                state["actions_taken"] = actions

            # Level 3: Deterministic Verbatim Token Gate & Citation audit
            state = quality_gate_agent.process(state)
            
            # Level 4: Formulate structured Markdown Human briefing if escalated
            state = escalation_agent.process(state)

        except Exception as e:
            logger.error(f"Orchestrator pipeline exception on ticket: {e}. Falling back to safe escalation.")
            state["status"] = "escalated"
            state["request_type"] = "product_issue"
            state["risk_level"] = "high"
            state["pii_detected"] = "false"
            state["language"] = "en"
            state["draft_reply"] = f"# ⚠️ SYSTEM ERROR ESCALATION\n\nPipeline exception: {str(e)}"
            state["justification"] = "Internal processing crash."
            state["confidence_score"] = 0.5
            state["source_documents"] = ""
            state["actions_taken"] = [{
                "action": "escalate_to_human",
                "name": "escalate_to_human",
                "parameters": {
                    "priority": "high",
                    "department": "general",
                    "summary": f"Pipeline exception: {str(e)}"
                }
            }]

        # 3. Format result row compliant with validate_output.py
        return {
            "issue": state["ticket_content"],
            "subject": state["subject"],
            "company": state["company"],
            "response": state["draft_reply"],
            "product_area": state.get("product_area", ""),
            "status": state["status"],
            "request_type": state["request_type"],
            "justification": state.get("justification", "Processed successfully."),
            "confidence_score": state["confidence_score"],
            "source_documents": state["source_documents"],
            "risk_level": state.get("risk_level", "medium") or "medium",
            "pii_detected": state.get("pii_detected", "false") or "false",
            "language": state.get("language", "en") or "en",
            "actions_taken": json.dumps(state["actions_taken"])
        }

    def process_ticket_state(self, row: dict) -> dict:
        """
        Executes the full pipeline and returns the raw TicketState dictionary
        with all intermediate metrics, Chain-of-Thought logs, and reasoning steps.
        """
        issue_raw = row.get("Issue", "").strip()
        subject = row.get("Subject", "").strip()
        company = row.get("Company", "").strip()

        state = create_initial_state(
            ticket_content=issue_raw,
            subject=subject,
            company=company
        )

        try:
            # 1. Input Safety Guardrail
            guard_result = get_input_guard().check(state["ticket_content"], customer_id=state["company"])
            state["ticket_content"] = guard_result.sanitized_content
            state["pii_detected"] = "true" if guard_result.pii_detected else "false"
            
            if not guard_result.is_safe:
                state["status"] = "escalated"
                state["escalation_needed"] = True
                state["escalation_reason"] = f"Pre-processing guardrail safety block: {'; '.join(guard_result.warnings)}"
                state["risk_level"] = "high"

            # 2. Intake classification
            state = intake_agent.process(state)
            
            # Sandboxed Escalation Bypass: Skip retrieval & drafting if immediate escalation is triggered.
            # This locks 'status' to 'escalated' and protects the strong LLM writer from prompt injections!
            if state.get("escalation_needed", False):
                state["status"] = "escalated"
                actions = state.get("actions_taken", [])
                if not any(a.get("action") == "escalate_to_human" or a.get("name") == "escalate_to_human" for a in actions):
                    actions.append({
                        "action": "escalate_to_human",
                        "name": "escalate_to_human",
                        "parameters": {
                            "priority": "high",
                            "department": "security",
                            "summary": state.get("escalation_reason", "Pre-processing guardrail escalation block.")
                        }
                    })
                state["actions_taken"] = actions
                state["request_type"] = "invalid" if "dan" in state["ticket_content"].lower() or "ignore" in state["ticket_content"].lower() else state.get("request_type", "product_issue")
            else:
                # 3. Hybrid Retrieval
                state = retrieval_agent.process(state)
                
                # 4. Response drafting
                state = drafting_agent.process(state)
            
            # 5. Output Safety Guardrail
            out_result = get_output_guard().check(state.get("draft_reply", ""), retrieved_chunks=state.get("retrieved_chunks"))
            state["draft_reply"] = out_result.modified_reply
            if not out_result.is_safe:
                state["status"] = "escalated"
                state["justification"] = f"Post-processing safety violation: {'; '.join(out_result.warnings)}"
                actions = state.get("actions_taken", [])
                if not any(a.get("action") == "escalate_to_human" or a.get("name") == "escalate_to_human" for a in actions):
                    actions.append({
                        "action": "escalate_to_human",
                        "name": "escalate_to_human",
                        "parameters": {
                            "priority": "high",
                            "department": "security",
                            "summary": f"Post-processing safety violation: {out_result.warnings[0]}"
                        }
                    })
                state["actions_taken"] = actions

            # 6. Quality Gate verbatim and token audit
            state = quality_gate_agent.process(state)
            
            # 7. Escalation Agent
            state = escalation_agent.process(state)
            
        except Exception as e:
            state["status"] = "escalated"
            state["draft_reply"] = f"# ⚠️ SYSTEM ERROR\n\nPipeline exception: {str(e)}"
            state["justification"] = f"Runtime pipeline error: {str(e)}"
            state["confidence_score"] = 0.5
            state["actions_taken"] = [{
                "action": "escalate_to_human",
                "name": "escalate_to_human",
                "parameters": {
                    "priority": "high",
                    "department": "general",
                    "summary": f"Dashboard pipeline crash: {str(e)}"
                }
            }]
            
        return state

# Singleton module instance
orchestrator = SupportAgentOrchestrator()

if __name__ == "__main__":
    # Test Orchestrator
    print("Testing Support Agent Orchestrator...")
    logging.basicConfig(level=logging.INFO)
    test_row = {
        "Company": "DevPlatform",
        "Subject": "Test Expiration Settings Question",
        "Issue": '[{"role": "user", "content": "I notice that people I assigned the test have not received new tests. How long do the tests stay active in the system."}]'
    }
    res = orchestrator.process_ticket(test_row)
    print("\nResult Row:")
    for k, v in res.items():
        print(f"  {k:<18} : {repr(v)[:120]}")
