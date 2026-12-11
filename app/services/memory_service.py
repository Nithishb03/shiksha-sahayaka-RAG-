"""Persistent conversation memory backed by Upstash Redis."""
import json
import logging
import threading
from typing import Dict, List, Optional

import redis
from redis import Redis as RedisClient

from app.config import AppConfig

logger = logging.getLogger(__name__)


class MemoryService:
    """Use Redis persistence; permit in-process fallback only outside production."""

    def __init__(self) -> None:
        self.config = AppConfig
        self.production = self.config.FLASK_ENV == "production"
        self._client: Optional[RedisClient] = None
        self._fallback: Dict[str, List[Dict[str, str]]] = {}
        self._lock = threading.Lock()
        self._redis_available = False
        self._connect()

    def _connect(self) -> None:
        if not self.config.REDIS_URL:
            logger.error("REDIS_URL is not configured; conversation memory is unavailable.")
            return
        try:
            self._client = redis.from_url(
                self.config.REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
                health_check_interval=30,
            )
            self._client.ping()
            self._redis_available = True
            logger.info("Connected to configured Redis memory service.")
        except Exception as exc:
            self._client = None
            self._redis_available = False
            if self.production:
                logger.error("Redis unavailable in production (%s); memory is unhealthy.", type(exc).__name__)
            else:
                logger.warning("Redis unavailable (%s); using local in-memory fallback.", type(exc).__name__)

    @property
    def client(self) -> Optional[RedisClient]:
        return self._client

    def _key(self, session_id: str) -> str:
        return f"shiksha_sahayaka:conversation:{session_id}"

    def _use_fallback(self) -> bool:
        return not self.production and not self._redis_available

    def _redis_failed(self, exc: Exception) -> None:
        self._redis_available = False
        self._client = None
        if self.production:
            logger.error("Redis operation failed in production (%s); no ephemeral fallback used.", type(exc).__name__)
        else:
            logger.warning("Redis operation failed (%s); local fallback enabled.", type(exc).__name__)

    def get_conversation_history(self, session_id: str, max_turns: int = 10) -> List[Dict[str, str]]:
        if self._redis_available and self._client:
            try:
                raw = self._client.lrange(self._key(session_id), 0, -1)
                return [json.loads(item) for item in raw][-(max_turns * 2):]
            except Exception as exc:
                self._redis_failed(exc)
        if self._use_fallback():
            with self._lock:
                messages = self._fallback.get(session_id, [])
            return messages[-(max_turns * 2):]
        return []

    def add_to_conversation(self, session_id: str, role: str, content: str) -> None:
        message = {"role": role, "content": content}
        if self._redis_available and self._client:
            try:
                key = self._key(session_id)
                self._client.rpush(key, json.dumps(message))
                self._client.expire(key, self.config.REDIS_SESSION_TTL)
                return
            except Exception as exc:
                self._redis_failed(exc)
        if self._use_fallback():
            with self._lock:
                self._fallback.setdefault(session_id, []).append(message)

    def clear_conversation(self, session_id: str) -> None:
        if self._redis_available and self._client:
            try:
                self._client.delete(self._key(session_id))
            except Exception as exc:
                self._redis_failed(exc)
        if self._use_fallback():
            with self._lock:
                self._fallback.pop(session_id, None)

    def health_check(self) -> bool:
        if not self._client:
            return False
        try:
            healthy = bool(self._client.ping())
            self._redis_available = healthy
            return healthy
        except Exception as exc:
            self._redis_failed(exc)
            return False
