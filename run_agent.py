#!/usr/bin/env python3
"""Run the agent to regenerate output.csv"""
import subprocess
import sys
import os

os.chdir(r"C:\Users\kisho\Multi-Domain Support Triage Challenge\code")
result = subprocess.run([sys.executable, "main.py"], text=True)
sys.exit(result.returncode)
