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
                        v = v.strip()
                        # Strip inline comments (e.g. "5" # comment -> "5")
                        # Only strip if comment is outside any surrounding quotes
                        if v.startswith('"') or v.startswith("'"):
                            quote_char = v[0]
                            end_quote = v.rfind(quote_char, 1)
                            if end_quote > 0:
                                v = v[1:end_quote]  # extract content between quotes
                            else:
                                v = v.strip(quote_char)
                        elif " #" in v:
                            v = v.split(" #")[0].strip()
                        if k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

# Load the environment variables
load_dotenv()

# Groq key rotation support
GROQ_API_KEYS = []
groq_keys_str = os.environ.get("GROQ_API_KEYS", "")
if groq_keys_str:
    GROQ_API_KEYS = [k.strip() for k in groq_keys_str.split(",") if k.strip()]

if not GROQ_API_KEYS:
    g_key = os.environ.get("GROQ_API_KEY", "")
    if g_key:
        GROQ_API_KEYS.append(g_key)

# Remove duplicates while preserving order
seen_groq = set()
GROQ_API_KEYS = [x for x in GROQ_API_KEYS if not (x in seen_groq or seen_groq.add(x))]

# Gemini key rotation support (Resilience & Rate Limit protection)
GEMINI_API_KEYS = []
keys_str = os.environ.get("GEMINI_API_KEYS", "")
if keys_str:
    GEMINI_API_KEYS = [k.strip() for k in keys_str.split(",") if k.strip()]

if not GEMINI_API_KEYS:
    g_key = os.environ.get("GEMINI_API_KEY", "")
    if g_key:
        GEMINI_API_KEYS.append(g_key)
    for i in range(1, 20):
        k = os.environ.get(f"GEMINI_API_KEY_{i}", "")
        if k:
            GEMINI_API_KEYS.append(k)

# Remove duplicates while preserving order
seen = set()
GEMINI_API_KEYS = [x for x in GEMINI_API_KEYS if not (x in seen or seen.add(x))]

# For backwards compatibility with standard Groq imports
if GROQ_API_KEYS:
    GROQ_API_KEY = GROQ_API_KEYS[0]
    GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
elif GEMINI_API_KEYS:
    GROQ_API_KEY = GEMINI_API_KEYS[0]
    GROQ_BASE_URL = os.environ.get("GEMINI_BASE_URL", os.environ.get("GROQ_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")).rstrip("/")
else:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
    GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")

LLM_STRONG_MODEL = "llama-3.1-8b-instant" if GROQ_API_KEYS else os.environ.get("LLM_STRONG_MODEL", "gemini-2.5-flash")
LLM_FAST_MODEL = os.environ.get("LLM_FAST_MODEL", "llama-3.1-8b-instant" if GROQ_API_KEYS else "gemini-1.5-flash")
MODEL_NAME = LLM_STRONG_MODEL

if __name__ == "__main__":
    print("Config Loader Test:")
    print(f"GROQ_API_KEY present: {bool(GROQ_API_KEY)}")
    if GROQ_API_KEY:
        print(f"GROQ_API_KEY start  : {GROQ_API_KEY[:8]}...")
    print(f"GROQ_BASE_URL       : {GROQ_BASE_URL}")
    print(f"LLM_STRONG_MODEL    : {LLM_STRONG_MODEL}")
    print(f"LLM_FAST_MODEL      : {LLM_FAST_MODEL}")
