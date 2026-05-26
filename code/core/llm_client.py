#!/usr/bin/env python3
"""
MLE Hiring Challenge — First-principles Sync & Async LLM Client
Zero-dependency implementation using standard library 'requests' for sync 
and 'asyncio' + 'requests' thread-pool executor for async compatibility.
"""

import sys
import os
import time
import requests
import logging
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GROQ_API_KEY, GROQ_BASE_URL, MODEL_NAME

logger = logging.getLogger(__name__)

# Model definitions matching Groq console
FAST_MODEL = "llama-3.1-8b-instant"
STRONG_MODEL = MODEL_NAME  # llama-3.3-70b-versatile

# Shared thread pool for running async HTTP requests
_thread_pool = ThreadPoolExecutor(max_workers=16)

def call_llm_sync(messages, model=STRONG_MODEL, use_json=True, max_tokens=1500, temperature=0.0):
    """
    Core synchronous chat completion caller with exponential backoff and circuit breaker safety.
    """
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not defined in the environment. Please configure your .env file.")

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

    max_retries = 5
    backoff_factor = 1.0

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
            
            elif response.status_code == 429:
                # Rate limit hit - apply exponential backoff
                sleep_time = backoff_factor * (2 ** attempt)
                logger.warning(f"Groq API 429 Rate Limit. Retrying in {sleep_time:.2f}s...")
                time.sleep(sleep_time)
            
            else:
                # Generic API error
                sleep_time = backoff_factor * (attempt + 1)
                logger.error(f"Groq API Error {response.status_code}: {response.text[:200]}")
                time.sleep(sleep_time)

        except Exception as e:
            sleep_time = backoff_factor * (2 ** attempt)
            logger.error(f"HTTP request failed: {e}. Retrying in {sleep_time:.2f}s...")
            time.sleep(sleep_time)

    # 2. Record failure to trip circuit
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
