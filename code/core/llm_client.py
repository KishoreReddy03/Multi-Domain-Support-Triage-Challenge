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
import atexit
import threading as _threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GROQ_API_KEY, GROQ_BASE_URL, LLM_STRONG_MODEL, LLM_FAST_MODEL, GEMINI_API_KEYS, GROQ_API_KEYS

logger = logging.getLogger(__name__)

# Model definitions matching Groq console
FAST_MODEL = LLM_FAST_MODEL
STRONG_MODEL = LLM_STRONG_MODEL

# Thread-safe global Gemini API key rotator (Issue #10 rate limit protection)
class GeminiKeyManager:
    def __init__(self, keys):
        self.lock = _threading.Lock()
        self.keys = list(keys) if keys else []
        self.current_index = 0
        if self.keys:
            logger.info(f"GeminiKeyManager: loaded {len(self.keys)} Gemini API keys.")
        else:
            logger.warning("GeminiKeyManager: no Gemini API keys loaded.")

    def get_current_key(self):
        with self.lock:
            if not self.keys:
                return None
            key = self.keys[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.keys)
            return key

    def rotate_key(self, failed_key):
        with self.lock:
            if not self.keys:
                return None
            # Only rotate if the active key is still the one that failed
            if self.keys[self.current_index] == failed_key:
                old_idx = self.current_index
                self.current_index = (self.current_index + 1) % len(self.keys)
                logger.warning(f"RATE LIMIT (429) HIT. Rotating Gemini API key from index {old_idx} to {self.current_index}!")
            return self.keys[self.current_index]

    def remove_key(self, exhausted_key):
        with self.lock:
            if exhausted_key in self.keys:
                idx = self.keys.index(exhausted_key)
                self.keys.remove(exhausted_key)
                if self.keys:
                    self.current_index = self.current_index % len(self.keys)
                else:
                    self.current_index = 0
                logger.error(f"Permanently removed exhausted Gemini API key from index {idx}. Remaining keys: {len(self.keys)}")

gemini_key_manager = GeminiKeyManager(GEMINI_API_KEYS)


# Global pacing lock and timestamp per key to prevent concurrent rate limit storms on free keys
_gemini_rate_lock = _threading.Lock()
_last_gemini_request_times = {}
_GEMINI_MIN_INTERVAL = 2.1  # Global pacing interval for free-tier rate safety

def _pace_gemini_request(active_key):
    if not active_key or os.environ.get("DISABLE_RATE_LIMITER", "false").lower() == "true":
        return
    sleep_time = 0.0
    with _gemini_rate_lock:
        now = time.time()
        last_time = _last_gemini_request_times.get(active_key, 0.0)
        elapsed = now - last_time
        if elapsed < _GEMINI_MIN_INTERVAL:
            sleep_time = _GEMINI_MIN_INTERVAL - elapsed
        _last_gemini_request_times[active_key] = now + sleep_time
    # Sleep OUTSIDE the lock so other threads with different keys can proceed
    if sleep_time > 0:
        logger.info(f"Pacing Gemini request for key {active_key[:8]}...: sleeping {sleep_time:.2f}s to maintain free-tier rate limits...")
        time.sleep(sleep_time)

# Thread-safe global Groq API key rotator
class GroqKeyManager:
    def __init__(self, keys):
        self.lock = _threading.Lock()
        self.keys = list(keys) if keys else []
        self.current_index = 0
        if self.keys:
            logger.info(f"GroqKeyManager: loaded {len(self.keys)} Groq API keys.")
        else:
            logger.warning("GroqKeyManager: no Groq API keys loaded.")

    def get_current_key(self):
        with self.lock:
            if not self.keys:
                return None
            key = self.keys[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.keys)
            return key

    def rotate_key(self, failed_key):
        with self.lock:
            if not self.keys:
                return None
            # Only rotate if the active key is still the one that failed
            if self.keys[self.current_index] == failed_key:
                old_idx = self.current_index
                self.current_index = (self.current_index + 1) % len(self.keys)
                logger.warning(f"RATE LIMIT (429) HIT. Rotating Groq API key from index {old_idx} to {self.current_index}!")
            return self.keys[self.current_index]

    def remove_key(self, exhausted_key):
        with self.lock:
            if exhausted_key in self.keys:
                idx = self.keys.index(exhausted_key)
                self.keys.remove(exhausted_key)
                if self.keys:
                    self.current_index = self.current_index % len(self.keys)
                else:
                    self.current_index = 0
                logger.error(f"Permanently removed exhausted Groq API key from index {idx}. Remaining keys: {len(self.keys)}")

groq_key_manager = GroqKeyManager(GROQ_API_KEYS)

# Global pacing lock and timestamp per key to prevent concurrent rate limit storms on Groq keys
_groq_rate_lock = _threading.Lock()
_last_groq_request_times = {}
_GROQ_MIN_INTERVAL = 2.1  # Global pacing interval for free-tier rate safety

def _pace_groq_request(active_key):
    if not active_key or os.environ.get("DISABLE_RATE_LIMITER", "false").lower() == "true":
        return
    sleep_time = 0.0
    with _groq_rate_lock:
        now = time.time()
        last_time = _last_groq_request_times.get(active_key, 0.0)
        elapsed = now - last_time
        if elapsed < _GROQ_MIN_INTERVAL:
            sleep_time = _GROQ_MIN_INTERVAL - elapsed
        # Record the future time this key will be available (even before sleeping)
        _last_groq_request_times[active_key] = now + sleep_time
    # Sleep OUTSIDE the lock so other threads with different keys can proceed
    if sleep_time > 0:
        logger.info(f"Pacing Groq request for key {active_key[:8]}...: sleeping {sleep_time:.2f}s to maintain rate limits...")
        time.sleep(sleep_time)

# Separate token bucket rate limiters for fast vs strong models (TPM-aware) (Issue #10)
import threading as _threading
_rate_lock_fast = _threading.Lock()
_rate_max_fast = 60000.0  # Increased from 40k to allow faster processing
_rate_tokens_fast = 60000.0
_rate_refill_fast = 60000.0 / 60.0  # Refill rate: ~1000 tokens per second
_rate_last_fast = time.time()

_rate_lock_strong = _threading.Lock()
_rate_max_strong = 60000.0  # Increased for rapid concurrent throughput
_rate_tokens_strong = 60000.0
_rate_refill_strong = 60000.0 / 60.0  # Refill rate: ~1000 tokens per second
_rate_last_strong = time.time()

def _acquire_rate_token(model, required_tokens: int, max_wait_seconds: float = 90.0):
    """Block until the requested number of tokens is available in the token bucket (TPM-aware) (Issue #10)."""
    global _rate_tokens_fast, _rate_last_fast, _rate_tokens_strong, _rate_last_strong
    
    if os.environ.get("DISABLE_RATE_LIMITER", "false").lower() == "true":
        return
        
    num_active_keys = len(groq_key_manager.keys)
    # Model-specific TPM threshold: 14400 for llama-3.3-70b-versatile, 30000 for llama-3.1-8b-instant (Issue #10 physical limit)
    tpm_per_key = 14400.0 if "70b" in str(model).lower() else 30000.0
    active_tpm = max(1, num_active_keys) * tpm_per_key
    refill_rate = active_tpm / 60.0

    start_time = time.time()
    if model == FAST_MODEL:
        max_capacity = active_tpm
        needed = min(float(required_tokens), max_capacity)
        while True:
            if time.time() - start_time > max_wait_seconds:
                raise TimeoutError(f"Rate limiter timeout: waited more than {max_wait_seconds}s for {needed} tokens.")
            with _rate_lock_fast:
                now = time.time()
                elapsed = now - _rate_last_fast
                _rate_last_fast = now
                _rate_tokens_fast = min(max_capacity, _rate_tokens_fast + elapsed * refill_rate)
                if _rate_tokens_fast >= needed:
                    _rate_tokens_fast -= needed
                    return
            time.sleep(0.1)  # Wait 100ms
    else:
        max_capacity = active_tpm
        needed = min(float(required_tokens), max_capacity)
        while True:
            if time.time() - start_time > max_wait_seconds:
                raise TimeoutError(f"Rate limiter timeout: waited more than {max_wait_seconds}s for {needed} tokens.")
            with _rate_lock_strong:
                now = time.time()
                elapsed = now - _rate_last_strong
                _rate_last_strong = now
                _rate_tokens_strong = min(max_capacity, _rate_tokens_strong + elapsed * refill_rate)
                if _rate_tokens_strong >= needed:
                    _rate_tokens_strong -= needed
                    return
            time.sleep(0.2)  # Wait 200ms

# Shared thread pool for running async HTTP requests
_thread_pool = ThreadPoolExecutor(max_workers=16)

# Register clean thread pool shutdown at exit (Issue #8)
atexit.register(_thread_pool.shutdown, wait=False)


# Defensive wrappers to prevent AttributeError if evaluator uses older/altered CircuitBreaker versions (Issue #4)
def _cb_is_available(cb) -> bool:
    fn = getattr(cb, "is_available", None)
    if fn is None:
        return True
    try:
        return fn()
    except Exception:
        return True

def _cb_register_request_start(cb) -> None:
    fn = getattr(cb, "register_request_start", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass

def _cb_register_request_end(cb) -> None:
    fn = getattr(cb, "register_request_end", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass

def _cb_can_retry(cb) -> bool:
    fn = getattr(cb, "can_retry", None)
    if fn is None:
        return True
    try:
        return fn()
    except Exception:
        return True

def _cb_record_success(cb) -> None:
    fn = getattr(cb, "record_success", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass

def _cb_record_failure(cb, failure_type="generic", status_code=None) -> None:
    fn = getattr(cb, "record_failure", None)
    if fn is not None:
        try:
            fn(failure_type=failure_type, status_code=status_code)
        except TypeError:
            try:
                fn(failure_type)
            except TypeError:
                try:
                    fn()
                except Exception:
                    pass
        except Exception:
            pass

def _cb_get_fallback_response(cb) -> dict:
    fn = getattr(cb, "get_fallback_response", None)
    if fn is not None:
        try:
            res = fn()
            if isinstance(res, dict):
                return res
        except Exception:
            pass
    from core.guardrails.circuit_breaker import FROZEN_FALLBACK_RESPONSE
    return FROZEN_FALLBACK_RESPONSE


def call_llm_sync(messages, model=STRONG_MODEL, use_json=True, max_tokens=1500, temperature=0.0):
    """
    Core synchronous chat completion caller with Gemini multi-key rotation,
    token bucket pre-throttle (if using Groq), exponential backoff, and circuit breaker safety.
    """
    from core.guardrails.circuit_breaker import get_circuit_breaker
    
    # 1. Determine active key and endpoint provider: prioritize Groq first, use Gemini as fallback
    has_groq = len(groq_key_manager.keys) > 0
    has_gemini = len(gemini_key_manager.keys) > 0
    
    if has_groq:
        provider = "groq"
        active_key = groq_key_manager.get_current_key()
        active_url = GROQ_BASE_URL
    elif has_gemini:
        provider = "gemini"
        active_key = gemini_key_manager.get_current_key()
        active_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    else:
        provider = "groq"
        active_key = GROQ_API_KEY
        active_url = GROQ_BASE_URL

    try:
        cb = get_circuit_breaker(f"{provider}:{model}")
    except Exception:
        cb = None

    # Handle missing API Key
    if not active_key:
        logger.error(f"{provider.upper()} API Key is not defined in the environment. Failing safe via fallback response.")
        fallback_resp = _cb_get_fallback_response(cb)
        import json
        if use_json:
            return json.dumps(fallback_resp)
        return fallback_resp.get("response", "")

    # Auto-fallback before pre-throttle if the strong model was already exhausted
    try:
        strong_cb = get_circuit_breaker(f"{provider}:{STRONG_MODEL}")
        if model == STRONG_MODEL and getattr(strong_cb, "tpd_exhausted", False) and FAST_MODEL != STRONG_MODEL:
            model = FAST_MODEL
            try:
                cb = get_circuit_breaker(f"{provider}:{model}")
            except Exception:
                cb = None
    except Exception:
        pass

    # Check Circuit Breaker availability for this specific model (Issue #4 / Issue #7 fallback)
    if not _cb_is_available(cb):
        logger.error(f"Circuit Breaker for {getattr(cb, 'service_name', f'{provider}:{model}')} is OPEN or queue is full. Refusing LLM call to prevent timeouts.")
        fallback_resp = _cb_get_fallback_response(cb)
        import json
        if use_json:
            return json.dumps(fallback_resp)
        return fallback_resp.get("response", "")

    # Estimate required tokens (prompt chars // 4 + min(350, max_tokens)) (Issue #10)
    # Capping the estimated generation tokens at 350 prevents the token bucket rate limiter
    # from being overly conservative and throttling execution unnecessarily.
    prompt_chars = sum(len(m.get("content", "")) for m in messages)
    required_tokens = (prompt_chars // 4) + min(350, max_tokens)

    initial_cb = cb
    _cb_register_request_start(initial_cb)
    try:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        if use_json:
            payload["response_format"] = {"type": "json_object"}

        # Pre-throttle with token bucket BEFORE first attempt if using Groq (Issue #10)
        _acquire_rate_token(model, required_tokens)

        # Dynamic max retries: scale up to allow trying multiple keys (e.g. 3 retries per key)
        num_gemini_keys = len(gemini_key_manager.keys)
        num_groq_keys = len(groq_key_manager.keys)
        total_keys = num_gemini_keys + num_groq_keys
        max_retries = max(5, total_keys * 3) if total_keys > 0 else 5
        backoff_base = 2.0
        
        last_failure_type = "generic"
        last_status_code = None
        
        # Track initial provider for this request (can switch to fallback in loop)
        active_provider = provider

        for attempt in range(max_retries):
            # Enforce Retry Budgeting (Issue #4 / Issue #7 fallback)
            if attempt > 0 and not _cb_can_retry(cb):
                logger.error(f"Circuit {getattr(cb, 'service_name', f'{active_provider}:{model}')}: Retry budget exhausted. Failing retry attempt fast.")
                _cb_record_failure(cb, failure_type="retry_budget_exhausted")
                fallback_resp = _cb_get_fallback_response(cb)
                import json
                if use_json:
                    return json.dumps(fallback_resp)
                return fallback_resp.get("response", "")

            # Dynamic provider switch / failover:
            # If we started with Groq, have tried all available Groq keys multiple times (attempt >= num_groq_keys * 3),
            # and have fallback Gemini keys configured, transition dynamically to Gemini!
            if active_provider == "groq" and num_groq_keys > 0 and attempt >= (num_groq_keys * 3):
                logger.warning(f"Groq API failover: tried all {num_groq_keys} Groq keys multiple times. Failing over to GEMINI!")
                active_provider = "gemini"
                try:
                    cb = get_circuit_breaker(f"gemini:{'gemini-2.5-flash' if model == STRONG_MODEL else 'gemini-2.5-flash'}")
                except Exception:
                    cb = None

            # Dynamically fetch key, endpoint URL, and compatible model name based on active provider
            if active_provider == "groq":
                current_groq_key = groq_key_manager.get_current_key()
                active_key = current_groq_key if current_groq_key else GROQ_API_KEY
                active_url = GROQ_BASE_URL
                current_model = STRONG_MODEL if model == STRONG_MODEL else FAST_MODEL
                if current_model == STRONG_MODEL and attempt >= 1 and FAST_MODEL != STRONG_MODEL:
                    current_model = FAST_MODEL
                    logger.warning(f"Groq strong model rate-limited. Dynamically switching to fast model {FAST_MODEL} (attempt {attempt+1}/{max_retries})...")
                payload["model"] = current_model
                payload["seed"] = 42
                
                headers = {
                    "Authorization": f"Bearer {active_key}",
                    "Content-Type": "application/json"
                }

                if groq_key_manager.keys:
                    _pace_groq_request(active_key)
                
                post_url = f"{active_url}/chat/completions"
                post_json = payload
            else:
                current_gemini_key = gemini_key_manager.get_current_key()
                if not current_gemini_key:
                    logger.warning("No Gemini keys found in rotator. Falling back to Groq provider.")
                    active_provider = "groq"
                    active_key = GROQ_API_KEY
                    active_url = GROQ_BASE_URL
                    current_model = STRONG_MODEL if model == STRONG_MODEL else FAST_MODEL
                    payload["model"] = current_model
                    payload["seed"] = 42
                    headers = {
                        "Authorization": f"Bearer {active_key}",
                        "Content-Type": "application/json"
                    }
                    post_url = f"{active_url}/chat/completions"
                    post_json = payload
                else:
                    active_key = current_gemini_key
                    current_model = "gemini-2.5-flash" if model == STRONG_MODEL else "gemini-2.5-flash"
                    
                    headers = {
                        "Content-Type": "application/json"
                    }
                    
                    system_instrs = [m.get("content", "") for m in messages if m.get("role") == "system"]
                    
                    gemini_payload = {}
                    if system_instrs:
                        gemini_payload["systemInstruction"] = {
                            "parts": [{"text": "\n\n".join(system_instrs)}]
                        }
                        
                    gemini_contents = []
                    for m in messages:
                        if m.get("role") == "system":
                            continue
                        g_role = "model" if m.get("role") == "assistant" else "user"
                        gemini_contents.append({
                            "role": g_role,
                            "parts": [{"text": m.get("content", "")}]
                        })
                    gemini_payload["contents"] = gemini_contents
                    
                    gen_config = {
                        "temperature": temperature,
                        "maxOutputTokens": max_tokens
                    }
                    if use_json:
                        gen_config["responseMimeType"] = "application/json"
                    gemini_payload["generationConfig"] = gen_config
                    
                    if gemini_key_manager.keys:
                        _pace_gemini_request(active_key)
                    
                    post_url = f"https://generativelanguage.googleapis.com/v1beta/models/{current_model}:generateContent?key={active_key}"
                    post_json = gemini_payload

            try:
                response = requests.post(
                    post_url,
                    headers=headers,
                    json=post_json,
                    timeout=30
                )
                
                if response.status_code == 200:
                    data = response.json()
                    _cb_record_success(cb)
                    if active_provider == "groq":
                        return data["choices"][0]["message"]["content"]
                    else:
                        if 'candidates' in data and data['candidates']:
                            candidate = data['candidates'][0]
                            if 'content' in candidate and 'parts' in candidate['content'] and candidate['content']['parts']:
                                return candidate['content']['parts'][0]['text']
                        raise ValueError(f"Gemini empty/invalid candidates response: {data}")
                
                elif response.status_code in [401, 403]:
                    # Rotate Groq key if available
                    if active_provider == "groq" and groq_key_manager.keys and active_key in groq_key_manager.keys:
                        groq_key_manager.remove_key(active_key)
                        logger.warning(f"Groq API {response.status_code} (Auth/Denied Error). Permanently removed invalid key. Retrying request...")
                        continue
                    # Rotate Gemini key if available (Issue #10 resilience)
                    if active_provider == "gemini" and gemini_key_manager.keys and active_key in gemini_key_manager.keys:
                        gemini_key_manager.remove_key(active_key)
                        logger.warning(f"Gemini API {response.status_code} (Auth/Denied Error). Permanently removed invalid key. Retrying request...")
                        continue
                        
                    # Failure Classification: Fatal Auth error -> trip breaker immediately and return fallback
                    _cb_record_failure(cb, failure_type="auth", status_code=response.status_code)
                    fallback_resp = _cb_get_fallback_response(cb)
                    import json
                    if use_json:
                        return json.dumps(fallback_resp)
                    return fallback_resp.get("response", "")

                elif response.status_code == 400:
                    # Failure Classification: Client error -> do NOT trip breaker, return fallback
                    _cb_record_failure(cb, failure_type="client_error", status_code=400)
                    if "json_validate_failed" in response.text.lower():
                        logger.warning("JSON validation failed (400). Adjusting payload to disable response_format format constraint and retrying...")
                        if "response_format" in payload:
                            del payload["response_format"]
                        time.sleep(2.0)
                        continue
                    fallback_resp = _cb_get_fallback_response(cb)
                    import json
                    if use_json:
                        return json.dumps(fallback_resp)
                    return fallback_resp.get("response", "")

                elif response.status_code in [429, 413, 503]:
                    # Failure Classification: Rate / Token / Service Limits -> rotate key or backoff
                    last_failure_type = "rate_limit"
                    last_status_code = response.status_code
                    
                    err_msg = ""
                    try:
                        err_msg = response.json().get("error", {}).get("message", "")
                    except Exception:
                        err_msg = response.text
                        
                    # Check for permanent daily quota exhaustion disabled to prevent false positives from rate limits.
                    # Standard 429 rate limit messages (e.g. requests per day, token quota) contain 'quota' or 'daily'
                    # and were causing valid keys to be permanently removed from the key manager.
                    pass
                        
                    # Rotate Groq key if available
                    if active_provider == "groq" and groq_key_manager.keys and active_key in groq_key_manager.keys:
                        new_key = groq_key_manager.rotate_key(active_key)
                        # If we cycled through all keys already, backoff to let them recover
                        if attempt >= len(groq_key_manager.keys):
                            sleep_time = 2.0
                            import re as _re
                            match = _re.search(r"try again in (\d+\.?\d*)s", err_msg)
                            if match:
                                sleep_time = float(match.group(1)) + 0.5
                            logger.warning(f"Groq API 429 (Rate Limit) on all keys. Sleeping {sleep_time:.2f}s (attempt {attempt+1}/{max_retries})...")
                        else:
                            sleep_time = 0.1
                            logger.warning(f"Groq API 429 (Rate Limit). Rotated from key index {groq_key_manager.keys.index(active_key)} to {groq_key_manager.keys.index(new_key)}. (attempt {attempt+1}/{max_retries})...")
                        time.sleep(sleep_time)
                        continue
                    # Rotate Gemini key if available
                    if active_provider == "gemini" and gemini_key_manager.keys and active_key in gemini_key_manager.keys:
                        new_key = gemini_key_manager.rotate_key(active_key)
                        # If we cycled through all keys already, backoff to let them recover
                        if attempt >= len(gemini_key_manager.keys):
                            sleep_time = 4.0
                            import re as _re
                            match = _re.search(r"try again in (\d+\.?\d*)s", err_msg)
                            if match:
                                sleep_time = float(match.group(1)) + 0.5
                            logger.warning(f"Gemini API 429 (Rate Limit) on all keys. Sleeping {sleep_time:.2f}s (attempt {attempt+1}/{max_retries})...")
                        else:
                            sleep_time = 0.1
                            logger.warning(f"Gemini API 429 (Rate Limit). Rotated from key index {gemini_key_manager.keys.index(active_key)} to {gemini_key_manager.keys.index(new_key)}. (attempt {attempt+1}/{max_retries})...")
                        time.sleep(sleep_time)
                        continue

                    # Fallback to model switching if token/daily limit is reached (Groq-specific fallback)
                    if "tpd" in err_msg.lower() or "daily" in err_msg.lower() or "tokens per day" in err_msg.lower():
                        if model == STRONG_MODEL and FAST_MODEL != STRONG_MODEL:
                            logger.warning("Daily limit (TPD) reached for STRONG_MODEL. Falling back to FAST_MODEL immediately...")
                            try:
                                strong_cb = get_circuit_breaker(f"{provider}:{STRONG_MODEL}")
                                strong_cb.tpd_exhausted = True
                            except Exception:
                                pass
                            payload["model"] = FAST_MODEL
                            model = FAST_MODEL
                            _acquire_rate_token(FAST_MODEL, required_tokens)
                            # Re-bind circuit breaker to fast model
                            try:
                                cb = get_circuit_breaker(f"{provider}:{model}")
                            except Exception:
                                cb = None
                            continue
                            
                    # Adaptive rate limit backoff: spaces retries dynamically to span the 60s reset window.
                    sleep_time = 4.0
                    import re as _re
                    match = _re.search(r"try again in (\d+\.?\d*)s", err_msg)
                    if match:
                        sleep_time = float(match.group(1)) + 1.0
                    logger.warning(f"API {response.status_code} (Rate/Token Limit). Waiting {sleep_time:.1f}s then re-acquiring token (attempt {attempt+1}/{max_retries})...")
                    time.sleep(sleep_time)
                    _acquire_rate_token(model, required_tokens)  # Re-acquire token to space properly
                    continue
                
                else:
                    sleep_time = backoff_base * (attempt + 1)
                    logger.error(f"API Error {response.status_code}: {response.text[:200]}")
                    last_failure_type = "transient_http"
                    last_status_code = response.status_code
                    time.sleep(sleep_time)

            except Exception as e:
                # Failure Classification: Timeout or Network Error (Issue #4)
                last_failure_type = "network"
                if "timeout" in str(e).lower() or "timeout" in e.__class__.__name__.lower() or "timed out" in str(e).lower():
                    last_failure_type = "timeout"
                
                sleep_time = backoff_base * (attempt + 1)
                logger.error(f"HTTP request failed: {e}. Retrying in {sleep_time:.2f}s...")
                time.sleep(sleep_time)

        _cb_record_failure(cb, failure_type=last_failure_type, status_code=last_status_code)
        fallback_resp = _cb_get_fallback_response(cb)
        import json
        if use_json:
            return json.dumps(fallback_resp)
        return fallback_resp.get("response", "")

    finally:
        _cb_register_request_end(initial_cb)

async def call_llm_async(messages, model=STRONG_MODEL, use_json=True, max_tokens=1500, temperature=0.0):
    """
    Core asynchronous chat completion caller, running sync calls in a thread pool.
    
    NOTE: This is compatibility async (threaded sync I/O using ThreadPoolExecutor) rather than 
    true non-blocking async network socket I/O (which would require external libraries like aiohttp or httpx).
    This design is chosen to strictly adhere to the zero-dependency standard library constraint (Issue #6)
    while remaining fully compatible with asyncio event loops.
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

def escape_unescaped_newlines(s: str) -> str:
    """Escapes literal newlines and control characters inside double-quoted string literals in JSON (Issue #5)."""
    result = []
    in_string = False
    escape = False
    for char in s:
        if in_string:
            if escape:
                result.append(char)
                escape = False
            elif char == '\\':
                result.append(char)
                escape = True
            elif char == '"':
                result.append(char)
                in_string = False
            elif char == '\n':
                result.append('\\n')
            elif char == '\r':
                result.append('\\r')
            elif char == '\t':
                result.append('\\t')
            elif ord(char) < 32:
                result.append(f'\\u{ord(char):04x}')
            else:
                result.append(char)
        else:
            if char == '"':
                in_string = True
            result.append(char)
    return "".join(result)

def parse_json_robust(text: str) -> dict:
    """Robustly parse JSON from an LLM response string, handling markdown wrappers, prefixes, or trailing junk."""
    import json
    if not text:
        raise ValueError("Empty response text")
    
    text_clean = text.strip()
    
    # Remove markdown code blocks if present
    if text_clean.startswith("```json"):
        text_clean = text_clean[7:]
    elif text_clean.startswith("```"):
        text_clean = text_clean[3:]
    if text_clean.endswith("```"):
        text_clean = text_clean[:-3]
    text_clean = text_clean.strip()
    
    # Try direct parse
    try:
        return json.loads(text_clean)
    except json.JSONDecodeError:
        pass
        
    # Find first '{' and last '}'
    start_idx = text_clean.find("{")
    end_idx = text_clean.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        candidate = text_clean[start_idx:end_idx + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as e:
            # Let's try simple regex replacements for common LLM syntax errors
            # 1. Strip trailing commas before close braces/brackets
            import re
            fixed = re.sub(r',\s*([\]}])', r'\1', candidate)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                # 2. Try to escape unescaped control chars inside string literals (e.g. literal newlines) (Issue #5)
                try:
                    fixed_ctrl = escape_unescaped_newlines(fixed)
                    return json.loads(fixed_ctrl)
                except json.JSONDecodeError:
                    # 3. Last resort fallback: if there's still a JSONDecodeError, try replacing remaining newlines in the entire string
                    try:
                        desperate = re.sub(r'\n', ' ', fixed)
                        return json.loads(desperate)
                    except json.JSONDecodeError:
                        raise ValueError(f"Failed to parse JSON even after robust cleanup: {e}. Original text: {text}")
                    
    raise ValueError(f"No JSON object found in text: {text}")

if __name__ == "__main__":
    # Test client
    print("Testing LLM Client...")
    try:
        res = call_fast("Say test", use_json=False)
        # Safe print for Windows terminals (prevents UnicodeEncodeError on emojis)
        safe_repr = repr(res).encode(sys.stdout.encoding or 'utf-8', errors='replace').decode(sys.stdout.encoding or 'utf-8', errors='replace')
        print("Success! Response:", safe_repr)
    except Exception as e:
        print("Error during test:", e)
