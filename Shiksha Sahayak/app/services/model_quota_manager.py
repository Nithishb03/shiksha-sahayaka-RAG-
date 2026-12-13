"""Thread-safe, process-local cooldown tracking for generation models."""

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional


@dataclass(frozen=True)
class ModelQuotaStatus:
    """Snapshot of a model's quota cooldown state."""

    model: str
    quota_failures: int
    cooldown_until: float
    last_quota_error: Optional[str]

    def remaining_seconds(self, now: float) -> float:
        return max(0.0, self.cooldown_until - now)


class ModelQuotaManager:
    """Track quota failures and temporarily skip models that are rate-limited.

    State is process-local. Cooldowns expire lazily when availability is checked;
    no background thread or timer is required.
    """

    def __init__(
        self,
        base_cooldown_seconds: float = 60.0,
        max_cooldown_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if base_cooldown_seconds <= 0:
            raise ValueError("base_cooldown_seconds must be greater than zero")
        if max_cooldown_seconds < base_cooldown_seconds:
            raise ValueError("max_cooldown_seconds must be >= base cooldown")
        self.base_cooldown_seconds = float(base_cooldown_seconds)
        self.max_cooldown_seconds = float(max_cooldown_seconds)
        self._clock = clock
        self._lock = threading.RLock()
        self._states: Dict[str, ModelQuotaStatus] = {}

    def is_available(self, model: str) -> bool:
        """Return False while this model is in its quota cooldown."""
        return self.get_status(model).remaining_seconds(self._clock()) <= 0

    def remaining_seconds(self, model: str) -> float:
        """Return the active cooldown duration for a model."""
        return self.get_status(model).remaining_seconds(self._clock())

    def record_quota_error(self, model: str, error: Exception) -> ModelQuotaStatus:
        """Apply an exponential cooldown after a quota/rate-limit response."""
        now = self._clock()
        with self._lock:
            previous = self._states.get(model)
            failures = (previous.quota_failures if previous else 0) + 1
            cooldown = min(
                self.base_cooldown_seconds * (2 ** (failures - 1)),
                self.max_cooldown_seconds,
            )
            status = ModelQuotaStatus(
                model=model,
                quota_failures=failures,
                cooldown_until=now + cooldown,
                last_quota_error=f"{type(error).__name__}: {error}",
            )
            self._states[model] = status
            return status

    def record_success(self, model: str) -> None:
        """Clear previous quota history after a successful generation."""
        with self._lock:
            self._states.pop(model, None)

    def get_status(self, model: str) -> ModelQuotaStatus:
        """Return current status, or a ready status for an unseen model."""
        with self._lock:
            return self._states.get(
                model,
                ModelQuotaStatus(
                    model=model,
                    quota_failures=0,
                    cooldown_until=0.0,
                    last_quota_error=None,
                ),
            )

    def snapshot(self) -> Dict[str, ModelQuotaStatus]:
        """Return a copy of tracked model states for diagnostics and tests."""
        with self._lock:
            return dict(self._states)
