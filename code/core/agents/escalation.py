#!/usr/bin/env python3
"""
MLE Hiring Challenge — Escalation Agent
Formats a concise escalation handoff brief for human support engineers.
"""

import json
import logging
from core.agents.state import TicketState

logger = logging.getLogger(__name__)

class EscalationAgent:
    """
    Structured handoff brief constructor for human reps taking over escalated tickets.
    """
    def process(self, state: TicketState) -> TicketState:
        state["agent_path"].append("escalation_agent")
        
        if state.get("status", "replied") != "escalated":
            return state

        logger.info(f"Escalation Agent constructing handoff brief for ticket {state['ticket_id']}")

        subject = state.get("subject", "No Subject Provided")
        company = state.get("company", "None Specified")
        reason = state.get("escalation_reason", "Standard automated escalation.")
        justification = state.get("justification", "Escalation requested.")

        # 1. Parse Conversational Turns
        issue_raw = state.get("ticket_content", "")
        turns = []
        try:
            turns = json.loads(issue_raw)
        except Exception:
            turns = [{"role": "user", "content": issue_raw}]

        # 2. Ticket Summary
        first_msg = ""
        for t in turns:
            if t.get("role") == "user":
                first_msg = t.get("content", "")
                break
        if not first_msg:
            first_msg = subject
        summary = first_msg[:250] + "..." if len(first_msg) > 250 else first_msg

        # 3. Retrieve Evidence
        evidence_lines = []
        chunks = state.get("retrieved_chunks", [])
        for idx, c in enumerate(chunks[:3]):
            title = c.get("title", "Untitled Reference")
            text = c.get("text", "").strip()
            evidence_lines.append(f"[{idx+1}] {title}: {text[:200]}...")
        evidence = "\n".join(evidence_lines) if evidence_lines else "No document evidence retrieved."

        # 4. Formulate Simple Handoff Brief
        brief = (
            f"Escalation Reason: {reason}\n"
            f"Context Justification: {justification}\n"
            f"Ticket Subject: {subject}\n"
            f"Company: {company}\n"
            f"Ticket Summary: {summary}\n"
            f"Retrieved Evidence:\n{evidence}"
        )

        polite_reply = (
            "Thank you for contacting support. To ensure the highest quality of service, "
            "your request has been escalated to a senior support specialist for further review. "
            "We are actively investigating the details and will provide a comprehensive update shortly. "
            "We appreciate your patience in the meantime."
        )
        state["draft_reply"] = polite_reply
        state["escalation_brief"] = brief
        state["escalation_needed"] = True

        logger.info("Escalation briefing completed successfully.")
        return state

# Singleton module instance
escalation_agent = EscalationAgent()
