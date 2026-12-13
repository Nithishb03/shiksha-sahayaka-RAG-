"""Shared Redis-backed quota cooldowns with a process-local fallback."""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

# Redis performs the failure counter update atomically so concurrent app instances
# cannot overwrite one another's quota-failure count.
_RECORD_QUOTA_SCRIPT = """
local redis_failures = tonumber(redis.call('HGET', KEYS[1], 'quota_failures') or '0')
redis.call('DEL', KEYS[2])
local local_failures = tonumber(ARGV[6]) or 0
local failures = math.max(redis_failures, local_failures) + 1
redis.call('HSET', KEYS[1], 'quota_failures', failures)
local cooldown = math.min(
    tonumber(ARGV[1]) * (2 ^ (failures - 1)),
    tonumber(ARGV[2])
)
local until_time = tonumber(ARGV[3]) + cooldown
redis.call('HSET', KEYS[1],
    'cooldown_until', until_time,
    'last_quota_error', ARGV[4],
    'updated_at', ARGV[3])
redis.call('EXPIRE', KEYS[1], math.ceil(cooldown) + tonumber(ARGV[5]))
return {failures, until_time, cooldown}
"""


@dataclass(frozen=True)
class ModelQuotaStatus:
    """Snapshot of a model's quota cooldown state."""

    model: str
    quota_failures: int
    cooldown_until: float
    last_quota_error: Optional[str]
    updated_at: float = 0.0

    def remaining_seconds(self, now: float) -> float:
        return max(0.0, self.cooldown_until - now)


class ModelQuotaManager:
    """Track quota failures in Redis, falling back to local memory if needed.

    Redis uses wall-clock timestamps so independent serverless instances can
    interpret the same cooldown. Local-only mode uses the injected clock.
    """

    def __init__(
        self,
        base_cooldown_seconds: float = 60.0,
        max_cooldown_seconds: float = 300.0,
        clock: Callable[[], float] = time.time,
        redis_client=None,
        key_prefix: str = "shiksha_sahayaka:model_quota:",
        redis_retention_seconds: int = 3600,
    ) -> None:
        if base_cooldown_seconds <= 0:
            raise ValueError("base_cooldown_seconds must be greater than zero")
        if max_cooldown_seconds < base_cooldown_seconds:
            raise ValueError("max_cooldown_seconds must be >= base cooldown")
        self.base_cooldown_seconds = float(base_cooldown_seconds)
        self.max_cooldown_seconds = float(max_cooldown_seconds)
        self._clock = clock
        self._redis = redis_client
        self._key_prefix = key_prefix
        self._redis_retention_seconds = max(1, int(redis_retention_seconds))
        self._lock = threading.RLock()
        self._states: Dict[str, ModelQuotaStatus] = {}

    def _key(self, model: str) -> str:
        return f"{self._key_prefix}{model}"

    def _reset_key(self, model: str) -> str:
        return f"{self._key(model)}:reset"

    def _local_status(self, model: str) -> ModelQuotaStatus:
        with self._lock:
            return self._states.get(
                model,
                ModelQuotaStatus(model, 0, 0.0, None),
            )

    def _read_redis_status(self, model: str) -> Optional[ModelQuotaStatus]:
        if self._redis is None:
            return None
        try:
            data = self._redis.hgetall(self._key(model))
            local_status = self._local_status(model)
            reset_at = float(self._redis.get(self._reset_key(model)) or 0)
            if reset_at >= local_status.updated_at and reset_at > 0:
                return ModelQuotaStatus(model, 0, 0.0, None, reset_at)
            if not data:
                # Keep local failure history even after its cooldown expires.
                # Redis may reconnect without the old key still being present.
                return local_status

            redis_status = ModelQuotaStatus(
                model=model,
                quota_failures=int(data.get("quota_failures", 0)),
                cooldown_until=float(data.get("cooldown_until", 0)),
                last_quota_error=data.get("last_quota_error") or None,
                updated_at=float(data.get("updated_at", 0)),
            )
            # Local failures may be newer than the shared state if Redis was
            # unavailable. Prefer the stronger failure history, then deadline.
            if (local_status.quota_failures, local_status.cooldown_until) > (
                redis_status.quota_failures, redis_status.cooldown_until
            ):
                return local_status
            return redis_status
        except Exception as exc:
            logger.warning("Redis quota read failed; using local state: %s", exc)
            return None

    def is_available(self, model: str) -> bool:
        return self.remaining_seconds(model) <= 0

    def remaining_seconds(self, model: str) -> float:
        status = self.get_status(model)
        return status.remaining_seconds(self._clock())

    def record_quota_error(self, model: str, error: Exception) -> ModelQuotaStatus:
        message = f"{type(error).__name__}: {error}"[:500]
        now = self._clock()

        if self._redis is not None:
            try:
                result = self._redis.eval(
                    _RECORD_QUOTA_SCRIPT,
                    2,
                    self._key(model),
                    self._reset_key(model),
                    self.base_cooldown_seconds,
                    self.max_cooldown_seconds,
                    now,
                    message,
                    self._redis_retention_seconds,
                    self._local_status(model).quota_failures,
                )
                status = ModelQuotaStatus(
                    model=model,
                    quota_failures=int(result[0]),
                    cooldown_until=float(result[1]),
                    last_quota_error=message,
                    updated_at=now,
                )
                # Keep a process-local shadow so this instance can continue
                # the failure history if Redis becomes unavailable later.
                with self._lock:
                    previous = self._states.get(model)
                    if previous is None or (
                        status.quota_failures, status.cooldown_until
                    ) > (
                        previous.quota_failures, previous.cooldown_until
                    ):
                        self._states[model] = status
                return status
            except Exception as exc:
                logger.warning("Redis quota update failed; using local state: %s", exc)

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
                last_quota_error=message,
                updated_at=now,
            )
            self._states[model] = status
            return status

    def record_success(self, model: str) -> None:
        if self._redis is not None:
            try:
                self._redis.set(self._reset_key(model), self._clock(), ex=self._redis_retention_seconds)
                self._redis.delete(self._key(model))
            except Exception as exc:
                logger.warning("Redis quota reset failed; clearing local state: %s", exc)
        with self._lock:
            self._states.pop(model, None)

    def get_status(self, model: str) -> ModelQuotaStatus:
        redis_status = self._read_redis_status(model)
        if redis_status is not None:
            return redis_status
        return self._local_status(model)

    def snapshot(self) -> Dict[str, ModelQuotaStatus]:
        with self._lock:
            return dict(self._states)
