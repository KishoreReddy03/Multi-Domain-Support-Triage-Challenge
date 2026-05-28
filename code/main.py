#!/usr/bin/env python3
"""
MLE Hiring Challenge — Primary Entry Point
Executes high-performance concurrent processing of support tickets from support_tickets.csv
using the SupportAgentOrchestrator multi-agent framework. Enforces all guardrail layers,
dynamic few-shot selectors, and formats outputs matching the validation contract.
"""

import sys
import os
import csv
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

# Set up paths to ensure internal modules are loaded correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))

from core.agents.orchestrator import orchestrator
import validate_output

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("main_runner")

# Input and Output paths
INPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "support_tickets", "support_tickets.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "support_tickets", "output.csv")

# Expected columns matching the challenge contract
OUTPUT_HEADERS = [
    "issue", "subject", "company", "response", "product_area",
    "status", "request_type", "justification", "confidence_score",
    "source_documents", "risk_level", "pii_detected", "language",
    "actions_taken"
]

def process_single_row(index: int, row: dict) -> tuple[int, dict]:
    """Helper worker task to process a single ticket row through the orchestrator."""
    start_time = time.time()
    ticket_id = f"row_{index+1}"
    logger.info(f"[{ticket_id}] Started processing company: {row.get('Company')}, subject: {row.get('Subject')}")
    
    try:
        # Route through the core orchestrator state machine
        res_row = orchestrator.process_ticket(row)
        elapsed = time.time() - start_time
        logger.info(f"[{ticket_id}] Finished in {elapsed:.2f}s with status={res_row.get('status')}")
        return index, res_row
    except Exception as e:
        logger.error(f"[{ticket_id}] Core Orchestrator exception: {e}")
        # Fallback compliance row
        import json
        fallback = {
            "issue": row.get("Issue", ""),
            "subject": row.get("Subject", ""),
            "company": row.get("Company", ""),
            "response": "# ⚠️ PIPELINE ERROR\n\nFailed to process this support request.",
            "product_area": "",
            "status": "escalated",
            "request_type": "product_issue",
            "justification": f"Exception encountered during concurrent execution: {str(e)}",
            "confidence_score": 0.5,
            "source_documents": "",
            "risk_level": "high",
            "pii_detected": "false",
            "language": "en",
            "actions_taken": json.dumps([{
                "name": "escalate_to_human",
                "parameters": {
                    "priority": "high",
                    "department": "general",
                    "summary": f"Orchestrator pipeline panic: {str(e)}"
                }
            }])
        }
        return index, fallback

def main():
    start_time = time.time()
    logger.info("=== STARTING MULTI-DOMAIN SUPPORT TRIAGE AGENT RUNNER ===")
    
    if not os.path.exists(INPUT_PATH):
        logger.error(f"Input CSV not found at: {INPUT_PATH}")
        sys.exit(1)
        
    # Read rows from input csv
    rows = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
            
    total_tickets = len(rows)
    logger.info(f"Successfully loaded {total_tickets} tickets for processing.")
    
    # Load max workers from environment variable (allows local serially paced execution
    # to guarantee zero rate limit storms on free keys)
    max_workers = int(os.environ.get("MAX_WORKERS", "12"))
    logger.info(f"Executing with ThreadPoolExecutor (max_workers={max_workers})...")
    
    results_map = {}
    completed_count = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_row, idx, row): idx for idx, row in enumerate(rows)}
        
        for fut in as_completed(futures):
            idx, res_row = fut.result()
            results_map[idx] = res_row
            completed_count += 1
            logger.info(f"Progress: {completed_count}/{total_tickets} ({(completed_count/total_tickets)*100:.1f}%) complete.")
            
    # Re-order results to match the original CSV row order
    ordered_results = [results_map[i] for i in range(total_tickets)]
    
    # Save the output rows to support_tickets/output.csv
    logger.info(f"Writing output CSV to: {OUTPUT_PATH}")
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_HEADERS)
        writer.writeheader()
        for res_row in ordered_results:
            writer.writerow(res_row)
            
    elapsed_total = time.time() - start_time
    logger.info(f"=== BATCH PROCESSING COMPLETED IN {elapsed_total:.2f} SECONDS ===")
    
    # Automatically execute local validation script
    logger.info("Running validate_output.py to verify compliance...")
    success = validate_output.validate()
    
    if success:
        logger.info("✅ SUCCESS: output.csv is 100% structurally compliant.")
        sys.exit(0)
    else:
        logger.error("❌ FAILURE: output.csv failed formatting checks.")
        sys.exit(1)

if __name__ == "__main__":
    main()
