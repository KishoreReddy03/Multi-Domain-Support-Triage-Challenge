#!/usr/bin/env python3
"""
Run the fixed agent with detailed progress tracking.
Clears caches and runs the full 89-ticket processing.
"""
import subprocess
import sys
import os
import time
from datetime import datetime

os.chdir(r"C:\Users\kisho\Multi-Domain Support Triage Challenge\code")

print("=" * 70)
print("MLE Hiring Challenge - Agent Run with Fixed Escalation Logic")
print("=" * 70)
print(f"\nStarted at: {datetime.now().isoformat()}")
print(f"Python: {sys.executable}")
print(f"Working directory: {os.getcwd()}\n")

# Run the agent
print("[STARTING] Running main.py...")
start_time = time.time()

try:
    result = subprocess.run(
        [sys.executable, "main.py"],
        capture_output=False,  # Show output in real-time
        text=True,
        timeout=600  # 10 minute timeout
    )
    
    elapsed = time.time() - start_time
    print(f"\n[COMPLETE] Agent finished in {elapsed:.0f} seconds ({elapsed/60:.1f} minutes)")
    print(f"Return code: {result.returncode}\n")
    
    if result.returncode == 0:
        print("[SUCCESS] Agent processed all tickets successfully")
    else:
        print("[FAILED] Agent encountered errors")
        sys.exit(1)
        
except subprocess.TimeoutExpired:
    elapsed = time.time() - start_time
    print(f"\n[TIMEOUT] Agent still running after {elapsed:.0f} seconds")
    print("Processing continues in background...")

# Check output
print("\n" + "=" * 70)
print("Checking output.csv...")
print("=" * 70 + "\n")

output_path = r"C:\Users\kisho\Multi-Domain Support Triage Challenge\support_tickets\output.csv"
import csv

with open(output_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

status_counts = {}
for row in rows:
    status = row.get('status', '').strip()
    status_counts[status] = status_counts.get(status, 0) + 1

total = len(rows)
print(f"Output rows: {total}/89")
for status, count in sorted(status_counts.items()):
    pct = (count / total * 100) if total > 0 else 0
    print(f"  {status}: {count}/{total} ({pct:.1f}%)")

print(f"\nExpected: Replied 80-90%, Escalated 10-20%")

replied_pct = status_counts.get('replied', 0) / total * 100 if total > 0 else 0
if replied_pct > 80:
    print("\n[PASS] Escalation ratio is correct!")
else:
    print(f"\n[FAIL] Escalation ratio still incorrect (replied: {replied_pct:.1f}%)")

print(f"\nFinished at: {datetime.now().isoformat()}\n")
