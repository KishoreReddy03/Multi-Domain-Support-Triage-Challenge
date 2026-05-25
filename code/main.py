#!/usr/bin/env python3
"""
MLE Hiring Challenge — Main Entry Point
Reads support_tickets.csv, processes tickets concurrently using SupportAgent,
and writes results compliant with validate_output.py to output.csv.
"""

import sys
import os
import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import SupportAgent

EXPECTED_HEADERS = [
    "issue", "subject", "company", "response", "product_area",
    "status", "request_type", "justification", "confidence_score",
    "source_documents", "risk_level", "pii_detected", "language",
    "actions_taken"
]

def process_single_ticket(agent, row, index, total):
    """Worker function to process a single ticket with logging."""
    start_time = time.time()
    subject = row.get("Subject", "")
    company = row.get("Company", "")
    
    print(f"[{index + 1}/{total}] Starting ticket: '{subject[:40]}' ({company})...")
    
    try:
        result = agent.process_ticket(row)
        elapsed = time.time() - start_time
        print(f"[{index + 1}/{total}] Completed in {elapsed:.2f}s | Status: {result['status']} | Risk: {result['risk_level']}")
        return index, result
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ [{index + 1}/{total}] Failed after {elapsed:.2f}s: {e}")
        # Return fallback record to avoid execution crash
        fallback = {
            "issue": row.get("Issue", ""),
            "subject": subject,
            "company": company,
            "response": "Internal triage system error. Escalating to human agent.",
            "product_area": "",
            "status": "escalated",
            "request_type": "product_issue",
            "justification": f"Exception encountered during processing: {str(e)}",
            "confidence_score": 0.5,
            "source_documents": "",
            "risk_level": "high",
            "pii_detected": "false",
            "language": "en",
            "actions_taken": '[{"name": "escalate_to_human", "parameters": {"priority": "high", "department": "general", "summary": "Processing exception occurred"}}]'
        }
        return index, fallback

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, "support_tickets", "support_tickets.csv")
    output_path = os.path.join(base_dir, "support_tickets", "output.csv")

    print("=" * 60)
    print("MLE Hiring Challenge Support Triage Agent Runner")
    print("=" * 60)
    print(f"Input file : {input_path}")
    print(f"Output file: {output_path}")
    
    if not os.path.exists(input_path):
        print(f"❌ Error: Input file not found at {input_path}")
        sys.exit(1)

    # Initialize the Support Agent
    print("\nIndexing support corpus and preparing BM25 retriever...")
    init_start = time.time()
    agent = SupportAgent()
    print(f"Retriever initialized in {time.time() - init_start:.2f}s.")

    # Read all input tickets
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    total_tickets = len(rows)
    print(f"Loaded {total_tickets} tickets to process.\n")

    # Process tickets concurrently using thread pool
    max_workers = 8  # Process 8 tickets in parallel to complete in ~20-30s
    results = [None] * total_tickets

    print(f"Processing tickets concurrently using {max_workers} worker threads...")
    run_start = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_ticket, agent, row, i, total_tickets): i
            for i, row in enumerate(rows)
        }
        
        for future in as_completed(futures):
            idx, res = future.result()
            results[idx] = res

    elapsed_total = time.time() - run_start
    print(f"\nProcessing complete in {elapsed_total:.2f}s ({elapsed_total / total_tickets:.2f}s per ticket average).")

    # Write output to CSV
    print(f"\nWriting compliant results to {output_path}...")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED_HEADERS)
        writer.writeheader()
        for res in results:
            writer.writerow(res)

    print("✅ Completed writing output.csv successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
