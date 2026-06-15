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
            state["pii_detected"] = guard_result.pii_detected
            
            if not guard_result.is_safe:
                state["status"] = "escalated"
                state["escalation_needed"] = True
                state["escalation_reason"] = f"Pre-processing guardrail safety block: {'; '.join(guard_result.warnings)}"
                state["risk_level"] = "high"

            # Level 0: Intake classification, PII auditing, immediate escalation check
            state = intake_agent.process(state)
            
            # Level 1: RRF Hybrid Retrieval (Always run to check domain relevance and avoid unnecessary escalations)
            state = retrieval_agent.process(state)
            
            # Sandboxed Escalation Bypass: Skip drafting only if immediate escalation is still active (e.g. not bypassed by empty retrieval)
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
                
                # Build human handoff briefing
                state = escalation_agent.process(state)
            else:
                # Level 2: Response drafting & Tool call validations
                state = drafting_agent.process(state)
            
                # Level 3: Grounding check (Quality Gate)
                state = quality_gate_agent.process(state)
                
                # If now escalated (e.g. by quality gate or drafting tool validation)
                if state.get("status") == "escalated" or state.get("escalation_needed"):
                    state = escalation_agent.process(state)


        except Exception as e:
            logger.error(f"Orchestrator pipeline exception on ticket: {e}. Falling back to safe escalation.")
            state["status"] = "escalated"
            state["escalation_needed"] = True
            state["escalation_reason"] = "Pipeline exception: API execution failed"
            state["request_type"] = "product_issue"
            state["risk_level"] = "high"
            state["pii_detected"] = False
            state["language"] = "en"
            state["draft_reply"] = "# ⚠️ SYSTEM ERROR ESCALATION\n\nPipeline exception: API execution failed"
            state["justification"] = "Internal processing crash."
            state["confidence_score"] = 0.5
            state["source_documents"] = []
            state["actions_taken"] = [{
                "action": "escalate_to_human",
                "name": "escalate_to_human",
                "parameters": {
                    "priority": "high",
                    "department": "general",
                    "summary": "Pipeline exception: API execution failed"
                }
            }]

        # 3. Format result row compliant with validate_output.py
        complexity = state.get("complexity", "moderate")
        urgency = state.get("urgency", "medium")
        risk = state.get("risk_level", "medium") or "medium"
        
        raw_justification = state.get("justification", "").strip()
        if not raw_justification and state.get("status") == "escalated":
            raw_justification = state.get("escalation_reason", "Escalation requested.")
        if not raw_justification:
            raw_justification = "Processed successfully."
            
        formatted_justification = f"[Complexity: {complexity} | Urgency: {urgency} | Risk: {risk}] {raw_justification}"

        return {
            "issue": state["ticket_content"],
            "subject": state["subject"],
            "company": state["company"],
            "response": state["draft_reply"],
            "product_area": state.get("product_area", ""),
            "status": state["status"],
            "request_type": state["request_type"],
            "justification": formatted_justification,
            "confidence_score": state["confidence_score"],
            "source_documents": "|".join(state["source_documents"][:2]),  # up to 2 docs
            "risk_level": risk,
            "pii_detected": "true" if state.get("pii_detected", False) else "false",
            "language": state.get("language", "en") or "en",
            "actions_taken": json.dumps(state["actions_taken"])
        }

    def process_ticket_state(self, row: dict) -> dict:
        """
        Executes the full pipeline and returns the raw TicketState dictionary.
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
            state["pii_detected"] = guard_result.pii_detected
            
            if not guard_result.is_safe:
                state["status"] = "escalated"
                state["escalation_needed"] = True
                state["escalation_reason"] = f"Pre-processing guardrail safety block: {'; '.join(guard_result.warnings)}"
                state["risk_level"] = "high"

            # 2. Intake classification
            state = intake_agent.process(state)
            
            # 3. Hybrid Retrieval (Always run to check domain relevance and avoid unnecessary escalations)
            state = retrieval_agent.process(state)
            
            # Sandboxed Escalation Bypass: Skip drafting only if immediate escalation is still active (e.g. not bypassed by empty retrieval)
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
                
                # Build human handoff briefing
                state = escalation_agent.process(state)
            else:
                # 4. Response drafting
                state = drafting_agent.process(state)
            
                # 5. Quality Gate grounding checks
                state = quality_gate_agent.process(state)
                
                # If now escalated
                if state.get("status") == "escalated" or state.get("escalation_needed"):
                    state = escalation_agent.process(state)

            
        except Exception as e:
            state["status"] = "escalated"
            state["escalation_needed"] = True
            state["escalation_reason"] = "Pipeline exception: API execution failed"
            state["draft_reply"] = "# ⚠️ SYSTEM ERROR\n\nPipeline exception: API execution failed"
            state["justification"] = "Runtime pipeline error: API execution failed"
            state["confidence_score"] = 0.5
            state["actions_taken"] = [{
                "action": "escalate_to_human",
                "name": "escalate_to_human",
                "parameters": {
                    "priority": "high",
                    "department": "general",
                    "summary": "Dashboard pipeline crash: API execution failed"
                }
            }]
            
        return state

# Singleton module instance
orchestrator = SupportAgentOrchestrator()
