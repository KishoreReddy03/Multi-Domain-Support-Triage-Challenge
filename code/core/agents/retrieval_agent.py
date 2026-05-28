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
from retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

class RetrievalAgent:
    def __init__(self, db_name="support_corpus.db"):
        self.retriever = HybridRetriever(db_name)
        self.reranker = CrossEncoderReranker()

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

        # Execute hybrid search, retrieving top 4 candidate chunks
        try:
            results = self.retriever.retrieve(query, company=company, top_k=4)
            # Rerank top chunks: dynamically scale chunk context to fit inside free-tier 6k TPM
            disable_limiter = os.environ.get("DISABLE_RATE_LIMITER", "false").lower() == "true"
            top_k_rerank = 2 if disable_limiter else 1
            results = self.reranker.rerank(query, results, top_k=top_k_rerank)
        except Exception as e:
            logger.error(f"Hybrid retrieval and rerank failed: {e}")
            results = []

        # Convert to SourceResult dicts and save to state
        retrieved_chunks = []
        doc_paths = []
        for r in results:
            retrieved_chunks.append({
                "chunk_id": r.chunk_id,
                "text": r.text,
                "score": r.score,
                "source_url": r.source_url,
                "source_type": r.source_type,
                "title": r.title,
                "date": r.date
            })
            if r.source_url not in doc_paths:
                doc_paths.append(r.source_url)

        # Run Advanced Retrieval Conflict Resolution
        from retrieval.conflict_resolver import RetrievalConflictResolver
        resolved_chunks, conflict_summary = RetrievalConflictResolver.resolve_conflicts(retrieved_chunks, query)
        
        # Keep source_documents matched to resolved chunks & confirmed company
        filtered_chunks = []
        resolved_doc_paths = []
        for rc in resolved_chunks:
            source_url = rc["source_url"]
            # Enforce that the document path strictly matches the confirmed company!
            if company == "Claude" and "data/claude/" not in source_url:
                continue
            if company == "DevPlatform" and "data/devplatform/" not in source_url:
                continue
            if company == "Visa" and "data/visa/" not in source_url:
                continue
            if company not in ["Claude", "DevPlatform", "Visa"]:
                # If company is not one of our confirmed product companies, do not cite any source documents!
                continue
                
            filtered_chunks.append(rc)
            if source_url not in resolved_doc_paths:
                resolved_doc_paths.append(source_url)
                
        state["retrieved_chunks"] = filtered_chunks
        state["conflict_notes"] = conflict_summary
        state["source_documents"] = "|".join(resolved_doc_paths)
        
        logger.info(f"Retrieved {len(filtered_chunks)} relevant chunks from {len(resolved_doc_paths)} source documents.")
        if conflict_summary:
            logger.info("Retrieval Conflict Resolver resolved discrepancies between sources.")
        return state

# Singleton module instance
retrieval_agent = RetrievalAgent()
