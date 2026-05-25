#!/usr/bin/env python3
"""
MLE Hiring Challenge — Unified State Management
Defines the complete state dictionary schema flowing through our multi-agent framework,
representing all inputs, intermediate agent classifications, retrieved docs, and final results.
"""

from typing import TypedDict, Literal, Optional, Any
import uuid
from datetime import datetime

ComplexityRoute = Literal["simple", "moderate", "complex"]
UrgencyLevel = Literal["low", "medium", "high", "critical"]
PrimaryTopic = Literal["billing", "api", "account", "security", "other"]

class SourceResult(TypedDict, total=False):
    chunk_id: str
    text: str
    score: float
    source_url: str
    source_type: str
    title: str
    date: Optional[str]

class TicketState(TypedDict, total=False):
    # --- INPUT ---
    ticket_id: str
    ticket_content: str
    subject: str
    company: str

    # --- INTAKE AGENT OUTPUT ---
    complexity: ComplexityRoute
    urgency: UrgencyLevel
    primary_topic: PrimaryTopic
    request_type: str  # product_issue | feature_request | bug | invalid
    product_area: str
    pii_detected: str  # "true" | "false"
    intake_confidence: float
    language: str

    # --- RETRIEVAL AGENT OUTPUT ---
    retrieved_chunks: list[SourceResult]
    source_documents: str  # Comma-separated paths of actual files used

    # --- DRAFTING AGENT OUTPUT ---
    draft_reply: str
    confidence_score: float
    justification: str
    actions_taken: list[dict]  # list of tool calls

    # --- QUALITY GATE OUTPUT ---
    quality_score: float
    quality_issues: list[str]
    revision_count: int

    # --- ESCALATION OUTPUT ---
    escalation_needed: bool
    escalation_reason: str
    escalation_brief: str

    # --- METADATA ---
    session_id: str
    started_at: str
    agent_path: list[str]
    error_log: list[str]

def create_initial_state(
    ticket_content: str,
    subject: str,
    company: str,
    ticket_id: Optional[str] = None
) -> TicketState:
    """Create a new TicketState with initial inputs and default values."""
    return TicketState(
        ticket_id=ticket_id or str(uuid.uuid4()),
        ticket_content=ticket_content,
        subject=subject,
        company=company,
        
        # Intake defaults
        complexity="moderate",
        urgency="medium",
        primary_topic="other",
        request_type="product_issue",
        product_area="",
        pii_detected="false",
        intake_confidence=0.5,
        language="en",
        
        # Retrieval defaults
        retrieved_chunks=[],
        source_documents="",
        
        # Drafting defaults
        draft_reply="",
        confidence_score=0.9,
        justification="",
        actions_taken=[],
        
        # Quality defaults
        quality_score=1.0,
        quality_issues=[],
        revision_count=0,
        
        # Escalation defaults
        escalation_needed=False,
        escalation_reason="",
        escalation_brief="",
        
        # Metadata
        session_id=str(uuid.uuid4()),
        started_at=datetime.utcnow().isoformat(),
        agent_path=[],
        error_log=[]
    )
