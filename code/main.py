#!/usr/bin/env python3
"""
MLE Hiring Challenge — Primary Entry Point
Executes high-performance concurrent processing of support tickets from support_tickets.csv
using the SupportAgentOrchestrator multi-agent framework. Enforces all guardrail layers,
dynamic few-shot selectors, and formats outputs matching the validation contract.

Checkpointing / Resume:
  Progress is saved to support_tickets/checkpoint.json after every completed ticket.
  If the pipeline is interrupted (e.g. API daily limit hit), re-running main.py will
  automatically skip already-processed tickets and continue from where it stopped.
  Delete checkpoint.json to force a full re-run.
"""

import sys
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import csv
import json
import time
import logging
import threading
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
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "support_tickets", "checkpoint.json")

# Checkpoint state — thread-safe persistence of per-ticket results
_checkpoint_lock = threading.Lock()

def load_checkpoint() -> dict:
    """Load previously saved results from checkpoint file. Returns {row_index: result_dict}."""
    if not os.path.exists(CHECKPOINT_PATH):
        return {}
    try:
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # JSON keys are strings; convert to int
        return {int(k): v for k, v in raw.items()}
    except Exception as e:
        logger.warning(f"Could not load checkpoint (will start fresh): {e}")
        return {}

def save_checkpoint(results_map: dict):
    """Atomically save the current results_map to the checkpoint file."""
    with _checkpoint_lock:
        try:
            tmp_path = CHECKPOINT_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({str(k): v for k, v in results_map.items()}, f, ensure_ascii=False)
            os.replace(tmp_path, CHECKPOINT_PATH)  # atomic rename
        except Exception as e:
            logger.warning(f"Checkpoint save failed: {e}")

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
    clean_subject = str(row.get('Subject')).encode('ascii', errors='replace').decode('ascii')
    logger.info(f"[{ticket_id}] Started processing company: {row.get('Company')}, subject: {clean_subject}")
    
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
            "justification": "Exception encountered during concurrent execution: API execution failed",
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
                    "summary": "Orchestrator pipeline panic: API execution failed"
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
    
    # --- Checkpoint / Resume logic ---
    # Load previously completed tickets so we can skip them on resume
    results_map = load_checkpoint()
    skipped = len(results_map)
    if skipped > 0:
        logger.info(f"[RESUME MODE] {skipped}/{total_tickets} tickets already done (loaded from checkpoint). "
                    f"Processing remaining {total_tickets - skipped} tickets.")
    else:
        logger.info("[FRESH RUN] no checkpoint found, processing all tickets.")

    # Only submit rows that haven't been processed yet
    pending_rows = [(idx, row) for idx, row in enumerate(rows) if idx not in results_map]
    
    # Load max workers from environment variable (allows local serially paced execution
    # to guarantee zero rate limit storms on free keys)
    _mw_raw = os.environ.get("MAX_WORKERS", "5")
    # Defensive parse: strip inline comments and quotes that may come from .env files
    _mw_clean = _mw_raw.split("#")[0].strip().strip('"').strip("'").strip()
    try:
        max_workers = int(_mw_clean)
    except ValueError:
        logger.warning(f"Invalid MAX_WORKERS value {_mw_raw!r}, defaulting to 5")
        max_workers = 5
        
    # Dynamically align max_workers with available Groq key rotation pool size (only for free keys pacing)
    from config import GROQ_API_KEYS
    if GROQ_API_KEYS and os.environ.get("DISABLE_RATE_LIMITER", "false").lower() != "true":
        opt_workers = len(GROQ_API_KEYS)
        if max_workers > opt_workers:
            logger.info(f"Dynamically optimizing MAX_WORKERS from {max_workers} to {opt_workers} to match active Groq key count and guarantee 0 pacing sleeps.")
            max_workers = opt_workers
            
    logger.info(f"Executing with ThreadPoolExecutor (max_workers={max_workers})...")
    
    completed_count = skipped  # count already-done tickets towards progress
    
    if pending_rows:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_single_row, idx, row): idx for idx, row in pending_rows}
            
            for fut in as_completed(futures):
                idx, res_row = fut.result()
                results_map[idx] = res_row
                completed_count += 1
                # Save checkpoint after every completed ticket (the "memory")
                save_checkpoint(results_map)
                logger.info(f"Progress: {completed_count}/{total_tickets} "
                            f"({(completed_count/total_tickets)*100:.1f}%) complete. "
                            f"[checkpoint saved]")
    else:
        logger.info("All tickets already processed — nothing to do. Writing output CSV...")
            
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
    logger.info(f"Checkpoint file retained at: {CHECKPOINT_PATH} (delete to force full re-run)")
    
    # Automatically execute local validation script
    logger.info("Running validate_output.py to verify compliance...")
    success = validate_output.validate()
    
    if success:
        logger.info("[SUCCESS] output.csv is 100% structurally compliant.")
        sys.exit(0)
    else:
        logger.error("[FAILURE] output.csv failed formatting checks.")
        sys.exit(1)

if __name__ == "__main__":
    main()
