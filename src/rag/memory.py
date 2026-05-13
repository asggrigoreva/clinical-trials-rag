"""Conversation memory (per-user, Redis-backed).

Stores recent conversation turns per user in Redis.
Uses a sliding window (last N turns) to keep context manageable.

Usage::

    memory = ConversationMemory.from_settings(get_settings())
    memory.add_turn(user_id=123, role="user", content="What trials for EGFR?")
    memory.add_turn(user_id=123, role="assistant", content="Here are some...")
    history = memory.get_history(user_id=123)
    memory.clear(user_id=123)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import redis
from loguru import logger


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""

    role: str  # "user" or "assistant"
    content: str


@dataclass
class ConversationMemory:
    """Per-user conversation memory backed by Redis.

    Each user's history is stored as a Redis list under key
    `chat:{user_id}`. The list is capped to `max_turns` entries.
    Entries expire after `ttl_seconds` of inactivity.
    """

    max_turns: int = 10  # keep last N turns (5 user + 5 assistant)
    ttl_seconds: int = 3600  # 1 hour inactivity → forget
    _redis: redis.Redis = field(init=False, repr=False)

    redis_url: str = "redis://localhost:6379/0"

    def __post_init__(self) -> None:
        self._redis = redis.from_url(self.redis_url, decode_responses=True)

    @classmethod
    def from_settings(cls, settings: Any) -> ConversationMemory:
        return cls(redis_url=settings.redis_url)

    def _key(self, user_id: int | str) -> str:
        return f"chat:{user_id}"

    def add_turn(self, user_id: int | str, role: str, content: str) -> None:
        """Add a conversation turn (user or assistant message).

        Args:
            user_id: Telegram user ID or any unique identifier.
            role:    "user" or "assistant".
            content: Message text.
        """
        key = self._key(user_id)
        turn = json.dumps({"role": role, "content": content})

        pipe = self._redis.pipeline()
        pipe.rpush(key, turn)
        pipe.ltrim(key, -self.max_turns, -1)
        pipe.expire(key, self.ttl_seconds)
        pipe.execute()

    def get_history(self, user_id: int | str) -> list[ConversationTurn]:
        """Get conversation history for a user.

        Returns:
            List of ConversationTurn objects, oldest first.
        """
        key = self._key(user_id)
        raw_turns = self._redis.lrange(key, 0, -1)

        turns = []
        for raw in raw_turns:
            try:
                data = json.loads(raw)
                turns.append(ConversationTurn(role=data["role"], content=data["content"]))
            except (json.JSONDecodeError, KeyError):
                continue

        return turns

    def get_history_text(self, user_id: int | str) -> str:
        """Get conversation history formatted as text for the prompt.

        Returns:
            Formatted string like:
                User: What trials for EGFR?
                Assistant: Here are some trials...
                User: Tell me more about NCT001
        """
        turns = self.get_history(user_id)
        if not turns:
            return ""

        lines = []
        for turn in turns:
            prefix = "User" if turn.role == "user" else "Assistant"
            lines.append(f"{prefix}: {turn.content}")

        return "\n".join(lines)

    def clear(self, user_id: int | str) -> None:
        """Clear conversation history for a user."""
        self._redis.delete(self._key(user_id))
        logger.debug("Cleared memory for user {uid}.", uid=user_id)

    def has_history(self, user_id: int | str) -> bool:
        """Check if a user has any conversation history."""
        return self._redis.exists(self._key(user_id)) > 0
