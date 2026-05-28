#!/usr/bin/env python3
"""
MLE Hiring Challenge — Configuration Loader
Loads environment variables from .env in a first-principles, zero-dependency manner.
"""

import os

def load_dotenv():
    """Simple first-principles .env file loader."""
    # Find .env in the parent directory of this code folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(base_dir, ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        # Remove surrounding quotes if any
                        v = v.strip().strip('"').strip("'")
                        if k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

# Load the environment variables
load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
LLM_STRONG_MODEL = os.environ.get("LLM_STRONG_MODEL", "llama-3.3-70b-versatile")
LLM_FAST_MODEL = os.environ.get("LLM_FAST_MODEL", "llama-3.1-8b-instant")
MODEL_NAME = LLM_STRONG_MODEL

if __name__ == "__main__":
    print("Config Loader Test:")
    print(f"GROQ_API_KEY present: {bool(GROQ_API_KEY)}")
    if GROQ_API_KEY:
        print(f"GROQ_API_KEY start  : {GROQ_API_KEY[:8]}...")
    print(f"GROQ_BASE_URL       : {GROQ_BASE_URL}")
    print(f"LLM_STRONG_MODEL    : {LLM_STRONG_MODEL}")
    print(f"LLM_FAST_MODEL      : {LLM_FAST_MODEL}")
