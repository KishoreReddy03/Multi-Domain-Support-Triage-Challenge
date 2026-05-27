"""
In-memory, thread-safe Circuit Breaker for LLM API calls.
Prevents cascading failures when Groq or other external services are down/degraded.
Does not require Redis (100% offline and zero-external-dependency compliant).
"""

import logging
import time
import threading
from enum import Enum

logger = logging.getLogger(__name__)

class CircuitState(str, Enum):
    CLOSED = "closed"        # Normal operation. Requests go through.
    OPEN = "open"            # Service down/rate-limited. Return fallback immediately.
    HALF_OPEN = "half_open"  # Testing recovery. Allow ONE request through.

# Default Thresholds
FAILURE_THRESHOLD = 20        # Open circuit after N consecutive failures (raised: parallel workers cause burst 429s)
COOLDOWN_SECONDS = 10         # Wait N seconds in OPEN state before transitioning to HALF_OPEN

class CircuitBreaker:
    """
    Thread-safe in-memory circuit breaker to manage API resilience.
    """
    def __init__(self, service_name: str = "groq") -> None:
        self.service_name = service_name
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.lock = threading.Lock()
        logger.info(f"CircuitBreaker initialized for service: {service_name}")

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

    def record_failure(self) -> CircuitState:
        """Records a failure. Trips the circuit to OPEN if threshold is exceeded."""
        with self.lock:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= FAILURE_THRESHOLD:
                self.state = CircuitState.OPEN
                logger.error(
                    f"Circuit {self.service_name}: OPENED. "
                    f"Consecutive failures: {self.failure_count}/{FAILURE_THRESHOLD}. "
                    f"Fallback will be triggered for next {COOLDOWN_SECONDS}s."
                )
                return CircuitState.OPEN
            else:
                logger.warning(
                    f"Circuit {self.service_name}: registered failure {self.failure_count}/{FAILURE_THRESHOLD}."
                )
                return self.state

    def is_available(self) -> bool:
        """Checks if the service is currently available (not OPEN)."""
        return self.get_state() != CircuitState.OPEN

    def get_fallback_response(self) -> dict:
        """Returns a safe, professional fallback response when circuit is open."""
        return {
            "status": "escalated",
            "response": (
                "# ⚠️ SERVICE TEMPORARILY DEGRADED\n\n"
                "We are currently experiencing unusually high demand, and our automated support triage system "
                "is temporarily operating in restricted fallback mode. "
                "Your request has been prioritized and escalated to our technical team for immediate human review.\n\n"
                "A support engineer will resolve this for you shortly. We apologize for the delay!"
            ),
            "justification": "Circuit breaker triggered: LLM service is offline or rate-limiting.",
            "confidence_score": 0.0,
            "actions_taken": [
                {
                    "name": "escalate_to_human",
                    "parameters": {
                        "priority": "high",
                        "department": "technical",
                        "summary": "Service degradation: Circuit breaker active on LLM backend."
                    }
                }
            ]
        }

# Module-level singleton
_breaker = None
_lock = threading.Lock()

def get_circuit_breaker() -> CircuitBreaker:
    global _breaker
    with _lock:
        if _breaker is None:
            _breaker = CircuitBreaker("groq")
        return _breaker
