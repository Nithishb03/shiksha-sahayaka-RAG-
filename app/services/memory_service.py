"""Per-instance conversation memory for serverless deployments without Redis."""
import logging
import threading
from typing import Dict, List

logger = logging.getLogger(__name__)


class MemoryService:
    """Keep short-lived conversation history in the current function instance.

    Vercel instances are ephemeral and may scale independently. This service is
    deliberately best-effort: conversation history can reset after a cold start
    or when a request reaches another instance. RAG document storage remains in
    Weaviate and is not affected.
    """

    def __init__(self) -> None:
        self._messages: Dict[str, List[Dict[str, str]]] = {}
        self._lock = threading.Lock()

    def get_conversation_history(
        self, session_id: str, max_turns: int = 10
    ) -> List[Dict[str, str]]:
        with self._lock:
            messages = list(self._messages.get(session_id, []))
        return messages[-(max_turns * 2):]

    def add_to_conversation(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            messages = self._messages.setdefault(session_id, [])
            messages.append({"role": role, "content": content})
            # Bound memory growth in long-lived function instances.
            del messages[:-40]

    def clear_conversation(self, session_id: str) -> None:
        with self._lock:
            self._messages.pop(session_id, None)

    def health_check(self) -> bool:
        """In-process memory requires no external service."""
        return True
