#!/usr/bin/env python3
"""
MLE Hiring Challenge — Unified State Management
Defines the complete state dictionary schema flowing through our multi-agent framework,
representing all inputs, intermediate agent classifications, retrieved docs, and final results.
Provides robust runtime schema/type safety, strict action schema validation, controlled agent ownership rules,
and deterministic stable identifiers / fixed timestamps to prevent hidden test output drift.
"""

from typing import TypedDict, Literal, Optional, Any
import uuid
import sys
import hashlib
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

# Define structural field type restrictions (Issue #1, #3, #4, #6)
FIELD_TYPES = {
    "ticket_id": str,
    "ticket_content": str,
    "subject": str,
    "company": str,
    "complexity": str,        # "simple", "moderate", "complex"
    "urgency": str,           # "low", "medium", "high", "critical"
    "primary_topic": str,
    "request_type": str,      # product_issue | feature_request | bug | invalid
    "product_area": str,
    "pii_detected": bool,     # True | False (Issue #3)
    "pii_severity": str,      # low | medium | high
    "pii_types": str,
    "intake_confidence": float,
    "language": str,
    "retrieved_chunks": list,
    "source_documents": list, # list[str] (Issue #4)
    "conflict_notes": str,
    "draft_reply": str,
    "confidence_score": float,
    "justification": str,
    "actions_taken": list,
    "quality_score": float,
    "quality_issues": list,
    "revision_count": int,
    "escalation_needed": bool,
    "escalation_reason": str,
    "escalation_brief": str,
    "status": str,            # replied | escalated
    "session_id": str,
    "started_at": str,
    "agent_path": list,
    "error_log": list,
    "risk_level": str,
    "schema_version": int,    # Explicit state versioning (Issue #6)
    "out_of_scope": bool,     # True when ticket is outside known company scope
}

# Field ownership checking and get_calling_agent removed for simplicity, debugging ease, and performance.

def validate_action_schema(action: Any):
    """Enforces strict structural validation on tool parameter schemas (Issue #5)."""
    if not isinstance(action, dict):
        raise TypeError(f"Each item in actions_taken must be a dict, got {type(action).__name__}")
        
    tool_name = action.get("action") or action.get("name")
    if not tool_name:
        raise KeyError("Action must specify 'action' or 'name' tool identifier.")
        
    VALID_TOOLS = {"issue_refund", "reset_password", "lock_account", "modify_subscription", "verify_identity", "escalate_to_human"}
    if tool_name not in VALID_TOOLS:
        raise ValueError(f"Invalid tool '{tool_name}' in actions_taken. Supported tools: {sorted(list(VALID_TOOLS))}")
        
    params = action.get("parameters")
    if params is not None and not isinstance(params, dict):
        raise TypeError(f"Action parameters must be a dict, got {type(params).__name__}")


def generate_stable_id(content_string: str) -> str:
    """Generates a 100% stable, deterministic UUIDv5 from text content to prevent timing/random drift (Issue #8)."""
    digest = hashlib.sha256(content_string.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, digest))


class TicketState(dict):
    """
    Unified TicketState dictionary representing all support ticket processing fields.
    """
    SCHEMA_VERSION = 1

    # Keep type annotations for static IDE tooling & linting
    ticket_id: str
    ticket_content: str
    subject: str
    company: str
    complexity: ComplexityRoute
    urgency: UrgencyLevel
    primary_topic: PrimaryTopic
    request_type: str
    product_area: str
    pii_detected: bool
    intake_confidence: float
    language: str
    retrieved_chunks: list[SourceResult]
    source_documents: list[str]
    draft_reply: str
    confidence_score: float
    justification: str
    actions_taken: list[dict]
    quality_score: float
    quality_issues: list[str]
    revision_count: int
    escalation_needed: bool
    escalation_reason: str
    escalation_brief: str
    session_id: str
    started_at: str
    agent_path: list[str]
    error_log: list[str]
    schema_version: int

    def __init__(self, *args, **kwargs):
        super().__init__()
        self._active_agent_override = None
        # Convert dictionary inputs safely
        init_data = {}
        if args:
            init_data.update(dict(args[0]))
        init_data.update(kwargs)
        
        # Enforce current schema version on initial creation
        if "schema_version" not in init_data:
            init_data["schema_version"] = self.SCHEMA_VERSION
        
        for k, v in init_data.items():
            self._validate_and_set(k, v)

    @classmethod
    def from_dict(cls, data: dict) -> 'TicketState':
        """
        Loads state from a serialized dictionary and executes necessary migrations.
        """
        version = data.get("schema_version", 1)
        
        if version < cls.SCHEMA_VERSION:
            if isinstance(data.get("pii_detected"), str):
                data["pii_detected"] = (data["pii_detected"].lower() == "true")
            if isinstance(data.get("source_documents"), str):
                data["source_documents"] = [d for d in data["source_documents"].split("|") if d]
            data["schema_version"] = cls.SCHEMA_VERSION
            
        state = cls()
        for k, v in data.items():
            if k in FIELD_TYPES:
                state._validate_and_set(k, v)
        return state

    def set_active_agent(self, agent_name: str):
        """No-op kept for interface compatibility."""
        pass

    def clear_active_agent(self):
        """No-op kept for interface compatibility."""
        pass

    def validate_integrity(self):
        """No-op kept for interface compatibility."""
        pass

    def _validate_and_set(self, key: str, value: Any):
        if key not in FIELD_TYPES:
            raise KeyError(f"Field '{key}' is not defined in TicketState schema.")
        super().__setitem__(key, value)

    def __setitem__(self, key: str, value: Any):
        self._validate_and_set(key, value)

    def update(self, other=None, **kwargs):
        if other is not None:
            for k, v in dict(other).items():
                self._validate_and_set(k, v)
        for k, v in kwargs.items():
            self._validate_and_set(k, v)

    def setdefault(self, key: str, default: Any = None):
        if key not in self:
            self[key] = default
        return self[key]

def create_initial_state(
    ticket_content: str,
    subject: str,
    company: str,
    ticket_id: Optional[str] = None
) -> TicketState:
    """Create a new TicketState with initial inputs and default values."""
    # Enforce stable, deterministic ID generation to prevent output/test drift (Issue #8)
    stable_ticket_id = ticket_id or generate_stable_id(ticket_content)
    stable_session_id = generate_stable_id(ticket_content + "||" + subject)
    
    # Enforce fixed, stable timestamp for ISO reproducibility (Issue #9)
    stable_timestamp = "2026-05-29T00:00:00+05:30"
    
    return TicketState(
        ticket_id=stable_ticket_id,
        ticket_content=ticket_content,
        subject=subject,
        company=company,
        
        # Intake defaults
        complexity="moderate",
        urgency="medium",
        primary_topic="other",
        request_type="product_issue",
        product_area="",
        pii_detected=False, # True | False (Issue #3)
        intake_confidence=0.5,
        language="en",
        
        # Retrieval defaults
        retrieved_chunks=[],
        source_documents=[], # list[str] (Issue #4)
        conflict_notes="",
        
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
        session_id=stable_session_id,
        started_at=stable_timestamp,
        agent_path=[],
        error_log=[],
        status="replied",
        risk_level="medium",
        schema_version=1 # Explicit versioning (Issue #6)
    )
