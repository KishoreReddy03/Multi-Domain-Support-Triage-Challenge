#!/usr/bin/env python3
"""Monitor the agent's processing progress"""
import os
import csv
from datetime import datetime
import time

output_path = r"C:\Users\kisho\Multi-Domain Support Triage Challenge\support_tickets\output.csv"

print("Monitoring agent progress...")
print(f"Checking: {output_path}\n")

while True:
    if os.path.exists(output_path):
        stat_info = os.stat(output_path)
        mod_time = datetime.fromtimestamp(stat_info.st_mtime)
        current = datetime.now()
        elapsed = (current - mod_time).total_seconds()
        
        # Try to read current rows
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            row_count = len(rows)
            status_counts = {}
            for row in rows:
                status = row.get('status', '').strip()
                status_counts[status] = status_counts.get(status, 0) + 1
            
            replied_pct = status_counts.get('replied', 0) / row_count * 100 if row_count > 0 else 0
            escalated_pct = status_counts.get('escalated', 0) / row_count * 100 if row_count > 0 else 0
            
            print(f"[{current.strftime('%H:%M:%S')}] Progress: {row_count}/89 tickets")
            print(f"  - Status: {status_counts}")
            print(f"  - Replied: {replied_pct:.1f}%, Escalated: {escalated_pct:.1f}%")
            print(f"  - Last update: {elapsed:.0f} seconds ago")
            
            if row_count == 89:
                print("\n✓ ALL TICKETS PROCESSED!")
                if replied_pct > 80:
                    print("✓ ESCALATION RATIO FIXED!")
                break
            
        except Exception as e:
            print(f"[{current.strftime('%H:%M:%S')}] Reading file... ({e})")
    else:
        print("Output file not found yet")
    
    time.sleep(10)
