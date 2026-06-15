"""
Minimal, thread-safe Circuit Breaker for LLM API calls.
Implements basic state machine (closed/open/half-open) with failure count and cooldown.
No production concerns: telemetry, retry budgeting, backpressure, or metrics.
"""

import os
import logging
import time
import threading
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)

class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

FAILURE_THRESHOLD = int(os.environ.get("CIRCUIT_BREAKER_THRESHOLD", "80"))
COOLDOWN_SECONDS = int(os.environ.get("CIRCUIT_BREAKER_COOLDOWN", "10"))

FROZEN_FALLBACK_RESPONSE = {
    "status": "escalated",
    "response": (
        "# ⚠️ SERVICE DEGRADED\n\n"
        "The automated support triage service is temporarily operating in restricted fallback mode "
        "due to downstream service degradation. Your request has been escalated for immediate human review.\n\n"
        "A support engineer will resolve this shortly."
    ),
    "justification": "Circuit breaker active on LLM backend.",
    "confidence_score": 0.0,
    "actions_taken": [
        {
            "action": "escalate_to_human",
            "name": "escalate_to_human",
            "parameters": {
                "priority": "high",
                "department": "technical",
                "summary": "Service degradation: Circuit breaker active on LLM backend."
            }
        }
    ]
}


class CircuitBreaker:
    """
    Minimal thread-safe circuit breaker with closed/open/half-open states, failure count, and cooldown.
    """
    def __init__(self, service_name: str = "groq") -> None:
        self.service_name = service_name
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.lock = threading.Lock()
        logger.info(f"CircuitBreaker initialized for service: {service_name}")

    @property
    def tpd_exhausted(self) -> bool:
        """Dummy property for backward compatibility."""
        return False

    @tpd_exhausted.setter
    def tpd_exhausted(self, val: bool) -> None:
        """Dummy setter for backward compatibility."""
        pass

    def get_state(self) -> CircuitState:
        """Determines the current circuit state based on failures and cooldowns."""
        with self.lock:
            if self.state == CircuitState.OPEN:
                elapsed = time.time() - self.last_failure_time
                if elapsed >= COOLDOWN_SECONDS:
                    self.state = CircuitState.HALF_OPEN
                    logger.info(f"Circuit {self.service_name}: OPEN -> HALF_OPEN (cooldown expired)")
                    return CircuitState.HALF_OPEN
                return CircuitState.OPEN
            return self.state

    def record_success(self) -> None:
        """Records a successful service call, closing the circuit."""
        with self.lock:
            self.failure_count = 0
            self.state = CircuitState.CLOSED
            logger.info(f"Circuit {self.service_name}: Success registered. State CLOSED.")

    def record_failure(self, failure_type: str = "generic", status_code: Optional[int] = None) -> CircuitState:
        """Records a failure and potentially trips the circuit."""
        with self.lock:
            # Auth/fatal failures trip immediately
            if status_code in (401, 403) or failure_type == "auth":
                self.state = CircuitState.OPEN
                self.last_failure_time = time.time()
                self.failure_count += 1
                logger.error(f"Circuit {self.service_name}: AUTH FAILURE ({status_code}). Tripping to OPEN.")
                return CircuitState.OPEN
                
            # Client errors don't trip the breaker
            if status_code == 400 or failure_type == "client_error":
                logger.warning(f"Circuit {self.service_name}: Client error (400). Breaker unchanged.")
                return self.state

            # Transient failures
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.failure_count >= FAILURE_THRESHOLD:
                self.state = CircuitState.OPEN
                logger.error(
                    f"Circuit {self.service_name}: OPENED. Failures: {self.failure_count}/{FAILURE_THRESHOLD}."
                )
                return CircuitState.OPEN
            
            logger.warning(f"Circuit {self.service_name}: Failure {self.failure_count}/{FAILURE_THRESHOLD}")
            return self.state

    def is_available(self) -> bool:
        """Checks if the service is available."""
        state = self.get_state()
        return state != CircuitState.OPEN

    def register_request_start(self) -> None:
        """Dummy method for backward compatibility."""
        pass

    def register_request_end(self) -> None:
        """Dummy method for backward compatibility."""
        pass

    def can_retry(self) -> bool:
        """Always allow retries for this minimal implementation."""
        return True

    def get_metrics(self) -> dict:
        """Returns basic state info."""
        with self.lock:
            return {
                "service_name": self.service_name,
                "current_state": self.state.value,
                "failure_count": self.failure_count,
            }

    def get_fallback_response(self) -> dict:
        """Returns the frozen fallback response."""
        return FROZEN_FALLBACK_RESPONSE


# Thread-safe registry of isolated circuit breakers (Issue #6)
_breakers = {}
_lock = threading.Lock()

def get_circuit_breaker(key: str = "groq") -> CircuitBreaker:
    """
    Retrieves or instantiates a specific circuit breaker for a key/endpoint (Issue #6).
    Enforces tenant/service isolation to prevent noisy workloads from contaminating others.
    """
    global _breakers
    with _lock:
        if key not in _breakers:
            _breakers[key] = CircuitBreaker(key)
        return _breakers[key]
