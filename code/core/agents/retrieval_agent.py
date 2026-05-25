#!/usr/bin/env python3
"""
MLE Hiring Challenge — Retrieval Agent
Orchestrates hybrid RRF query construction and resolves domain-filtered support guide chunks.
"""

import sys
import os
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.agents.state import TicketState, SourceResult
from retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)

class RetrievalAgent:
    def __init__(self, db_name="support_corpus.db"):
        self.retriever = HybridRetriever(db_name)

    def process(self, state: TicketState) -> TicketState:
        """Fetch matching support chunks and populate retrieved_chunks state."""
        state["agent_path"].append("retrieval_agent")
        
        # If the ticket was flagged for immediate escalation, skip retrieval to save latency/tokens
        if state.get("escalation_needed", False):
            logger.info("Ticket flagged for escalation, skipping corpus retrieval.")
            state["retrieved_chunks"] = []
            state["source_documents"] = ""
            return state

        subject = state.get("subject", "").strip()
        company = state.get("company", "").strip()
        issue_raw = state.get("ticket_content", "").strip()

        # Parse turns to extract user inputs
        turns = []
        try:
            turns = json.loads(issue_raw)
        except Exception:
            turns = [{"role": "user", "content": issue_raw}]

        user_messages = [t.get("content", "") for t in turns if t.get("role") == "user"]
        latest_user_message = user_messages[-1] if user_messages else ""

        # Construct highly representative query from Subject and User message
        query = f"{subject} {latest_user_message}".strip()
        
        logger.info(f"Retrieval Agent searching hybrid index for query: '{query[:60]}' ({company})...")

        # Execute hybrid search, retrieving top 2 matching chunks
        try:
            results = self.retriever.retrieve(query, company=company, top_k=2)
        except Exception as e:
            logger.error(f"Hybrid retrieval failed: {e}")
            results = []

        # Convert to SourceResult dicts and save to state
        retrieved_chunks = []
        doc_paths = []
        for r in results:
            retrieved_chunks.append(SourceResult(
                chunk_id=r.chunk_id,
                text=r.text,
                score=r.score,
                source_url=r.source_url,
                source_type=r.source_type,
                title=r.title,
                date=r.date
            ))
            if r.source_url not in doc_paths:
                doc_paths.append(r.source_url)

        state["retrieved_chunks"] = retrieved_chunks
        state["source_documents"] = ",".join(doc_paths)
        
        logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks from {len(doc_paths)} source documents.")
        return state

# Singleton module instance
retrieval_agent = RetrievalAgent()
