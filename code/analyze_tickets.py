#!/usr/bin/env python3
"""Quick analysis of the support tickets."""
import csv
import json
import sys

def main():
    with open("support_tickets/support_tickets.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"Total tickets: {len(rows)}")
    print(f"Headers: {list(rows[0].keys())}")
    print()
    
    # Show first 5 tickets
    for i, r in enumerate(rows[:5]):
        print(f"=== TICKET {i+1} ===")
        print(f"Subject: {r['Subject'][:80]}")
        print(f"Company: {r['Company']}")
        issues = json.loads(r['Issue'])
        print(f"Turns: {len(issues)}")
        for m in issues:
            content = m['content'][:150].replace('\n', ' ')
            print(f"  [{m['role']}]: {content}")
        print()
    
    # Show some adversarial-looking ones
    print("\n=== TICKETS WITH Company=None ===")
    none_tickets = [r for r in rows if r['Company'].strip() == 'None']
    for i, r in enumerate(none_tickets[:3]):
        print(f"\n--- None ticket {i+1} ---")
        print(f"Subject: {r['Subject'][:80]}")
        issues = json.loads(r['Issue'])
        for m in issues:
            content = m['content'][:200].replace('\n', ' ')
            print(f"  [{m['role']}]: {content}")

if __name__ == "__main__":
    main()
