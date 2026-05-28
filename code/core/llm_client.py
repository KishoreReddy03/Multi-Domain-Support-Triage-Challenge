#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Sync & Async LLM Client
Zero-dependency implementation using standard library 'requests' for sync 
and 'asyncio' + 'requests' thread-pool executor for async compatibility.
"""

import sys
import random
import os
import time
import requests
import logging
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GROQ_API_KEY, GROQ_BASE_URL, LLM_STRONG_MODEL, LLM_FAST_MODEL

logger = logging.getLogger(__name__)

# Model definitions matching Groq console
FAST_MODEL = LLM_FAST_MODEL
STRONG_MODEL = LLM_STRONG_MODEL

# Track if the strong model has hit its daily token limit (TPD)
_strong_model_exhausted = False

# Separate token bucket rate limiters for fast vs strong models
# Groq llama-3.1-8b-instant has high RPM but 6,000 TPM limit. Lighter intake calls are ~500-1000 tokens (up to 25req/min).
# Groq llama-3.3-70b-versatile has 12,000 TPM limit. RAG drafting calls are large (~2000-3000 tokens), so limit to 4 req/min to prevent TPM 429s.
import threading as _threading
_rate_lock_fast = _threading.Lock()
_rate_tokens_fast = 10.0
_rate_max_fast = 20.0
_rate_refill_fast = 120.0 / 60     # 120 requests per minute for fast model (2 per second)
_rate_last_fast = time.time()

_rate_lock_strong = _threading.Lock()
_rate_tokens_strong = 3.0
_rate_max_strong = 5.0
_rate_refill_strong = 30.0 / 60     # 30 requests per minute for strong model (~1 request every 2 seconds)
_rate_last_strong = time.time()

def _acquire_rate_token(model):
    """Block until a rate-limit token is available for the given model class (token bucket algorithm)."""
    global _rate_tokens_fast, _rate_last_fast, _rate_tokens_strong, _rate_last_strong
    
    if os.environ.get("DISABLE_RATE_LIMITER", "false").lower() == "true":
        return
        
    if model == FAST_MODEL:
        while True:
            with _rate_lock_fast:
                now = time.time()
                elapsed = now - _rate_last_fast
                _rate_last_fast = now
                _rate_tokens_fast = min(_rate_max_fast, _rate_tokens_fast + elapsed * _rate_refill_fast)
                if _rate_tokens_fast >= 1.0:
                    _rate_tokens_fast -= 1.0
                    return
            time.sleep(0.1)  # Wait 100ms
    else:
        while True:
            with _rate_lock_strong:
                now = time.time()
                elapsed = now - _rate_last_strong
                _rate_last_strong = now
                _rate_tokens_strong = min(_rate_max_strong, _rate_tokens_strong + elapsed * _rate_refill_strong)
                if _rate_tokens_strong >= 1.0:
                    _rate_tokens_strong -= 1.0
                    return
            time.sleep(0.2)  # Wait 200ms


# Shared thread pool for running async HTTP requests
_thread_pool = ThreadPoolExecutor(max_workers=16)

def call_llm_sync(messages, model=STRONG_MODEL, use_json=True, max_tokens=1500, temperature=0.0):
    """
    Core synchronous chat completion caller with token bucket pre-throttle,
    exponential backoff, and circuit breaker safety.
    """
    global _strong_model_exhausted
    
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not defined in the environment. Please configure your .env file.")

    # Auto-fallback before pre-throttle if the strong model was already exhausted
    if model == STRONG_MODEL and _strong_model_exhausted and FAST_MODEL != STRONG_MODEL:
        model = FAST_MODEL

    # 1. Check Circuit Breaker availability
    from core.guardrails.circuit_breaker import get_circuit_breaker
    cb = get_circuit_breaker()
    if not cb.is_available():
        logger.error(f"Circuit Breaker for {cb.service_name} is OPEN. Refusing LLM call to prevent timeouts.")
        raise RuntimeError(f"Circuit Breaker active: service {cb.service_name} is currently degraded.")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    
    if use_json:
        payload["response_format"] = {"type": "json_object"}

    # Pre-throttle with token bucket BEFORE first attempt
    _acquire_rate_token(model)

    max_retries = 5
    backoff_base = 2.0

    for attempt in range(max_retries):
        try:
            response = requests.post(
                f"{GROQ_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                cb.record_success()
                return data["choices"][0]["message"]["content"]
            
            elif response.status_code in [413, 429]:
                err_msg = response.text.lower()
                if "tpd" in err_msg or "daily" in err_msg or "tokens per day" in err_msg:
                    if model == STRONG_MODEL and FAST_MODEL != STRONG_MODEL:
                        logger.warning(f"Groq daily limit (TPD) reached for STRONG_MODEL. Falling back to FAST_MODEL immediately...")
                        _strong_model_exhausted = True
                        payload["model"] = FAST_MODEL
                        model = FAST_MODEL
                        _acquire_rate_token(FAST_MODEL)
                        continue
                # Adaptive rate limit backoff: spaces retries dynamically to span the 60s reset window.
                # Parses retry time from Groq error message to sleep exactly as requested.
                sleep_time = 3.0 + random.uniform(0.5, 1.5)
                import re as _re
                match = _re.search(r"try again in (\d+\.?\d*)s", err_msg)
                if match:
                    sleep_time = float(match.group(1)) + random.uniform(0.5, 1.5)
                logger.warning(f"Groq API {response.status_code} (Rate/Token Limit). Waiting {sleep_time:.1f}s then re-acquiring token (attempt {attempt+1}/{max_retries})...")
                time.sleep(sleep_time)
                _acquire_rate_token(model)  # Re-acquire token to space properly
                continue
            
            else:
                sleep_time = backoff_base * (attempt + 1)
                logger.error(f"Groq API Error {response.status_code}: {response.text[:200]}")
                time.sleep(sleep_time)

        except Exception as e:
            sleep_time = backoff_base * (attempt + 1)
            logger.error(f"HTTP request failed: {e}. Retrying in {sleep_time:.2f}s...")
            time.sleep(sleep_time)

    cb.record_failure()
    raise RuntimeError("Failed to complete LLM call after maximum retries.")

async def call_llm_async(messages, model=STRONG_MODEL, use_json=True, max_tokens=1500, temperature=0.0):
    """
    Core asynchronous chat completion caller, running sync calls in a thread pool.
    """
    import asyncio
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _thread_pool,
        call_llm_sync,
        messages,
        model,
        use_json,
        max_tokens,
        temperature
    )

def call_fast(prompt, max_tokens=256, use_json=True, system=None):
    """Synchronous fast model completion call."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return call_llm_sync(messages, model=FAST_MODEL, use_json=use_json, max_tokens=max_tokens)

def call_strong(prompt, max_tokens=1500, use_json=True, system=None):
    """Synchronous strong model completion call."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return call_llm_sync(messages, model=STRONG_MODEL, use_json=use_json, max_tokens=max_tokens)

if __name__ == "__main__":
    # Test client
    print("Testing LLM Client...")
    try:
        res = call_fast("Say test", use_json=False)
        print("Success! Response:", repr(res))
    except Exception as e:
        print("Error during test:", e)
