#!/usr/bin/env python3
"""
MLE Hiring Challenge — Escalation Agent
Formats high-touch technical Markdown handoff briefs for human support engineers.
"""

import sys
import os
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.agents.state import TicketState

logger = logging.getLogger(__name__)

class EscalationAgent:
    """
    Structured handoff brief constructor for human reps taking over escalated tickets.
    """
    def process(self, state: TicketState) -> TicketState:
        """Formulates the structured Markdown handoff briefing."""
        state["agent_path"].append("escalation_agent")
        
        # Only formulate briefing if ticket is actually escalated
        if state.get("status", "replied") != "escalated":
            return state

        logger.info(f"Escalation Agent constructing handoff brief for ticket {state['ticket_id']}")

        subject = state.get("subject", "No Subject Provided")
        company = state.get("company", "None Specified")
        urgency = state.get("urgency", "medium")
        risk_level = state.get("risk_level", "medium")
        req_type = state.get("request_type", "product_issue")
        prod_area = state.get("product_area", "General")
        justification = state.get("justification", "Escalation requested.")
        reason = state.get("escalation_reason", "Standard automated escalation.")

        # Gather actions taken
        actions = state.get("actions_taken", [])
        actions_list_str = ""
        if actions:
            actions_list_str = "\n".join([f"- **Tool Call**: `{a.get('name')}` with params `{json.dumps(a.get('parameters', {}))}`" for a in actions])
        else:
            actions_list_str = "- No technical actions executed."

        # Formulate structured Markdown Handoff Brief
        brief = (
            f"# ⚠️ HUMAN ESCALATION BRIEFING\n\n"
            f"**Ticket ID**: {state.get('ticket_id', 'N/A')}\n"
            f"**Domain**: {company}\n"
            f"**Subject**: {subject}\n"
            f"**Urgency / Risk**: {urgency.upper()} / {risk_level.upper()}\n"
            f"**Product Area / Type**: {prod_area} ({req_type})\n\n"
            f"## ℹ️ Escalation Context:\n"
            f"{justification}\n\n"
            f"## ⚙️ Actions Executed in Pipeline:\n"
            f"{actions_list_str}\n\n"
            f"--- \n"
            f"**Handoff Directive**: Please review the customer's query immediately under urgent priority."
        )

        state["draft_reply"] = brief
        state["escalation_brief"] = brief
        state["escalation_needed"] = True

        logger.info("Escalation briefing completed successfully.")
        return state

# Singleton module instance
escalation_agent = EscalationAgent()
