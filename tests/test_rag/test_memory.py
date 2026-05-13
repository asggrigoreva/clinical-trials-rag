"""Unit tests for ConversationMemory."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.rag.memory import ConversationMemory, ConversationTurn


class TestConversationMemory:
    @pytest.fixture
    def memory(self) -> ConversationMemory:
        with patch("src.rag.memory.redis") as mock_redis_mod:
            mock_client = MagicMock()
            mock_redis_mod.from_url.return_value = mock_client
            m = ConversationMemory(redis_url="redis://localhost:6379/0")
            m._redis = mock_client
            return m

    def test_add_turn(self, memory: ConversationMemory) -> None:
        memory.add_turn(123, "user", "Hello!")

        pipe = memory._redis.pipeline.return_value
        pipe.rpush.assert_called_once()
        call_args = pipe.rpush.call_args[0]
        assert call_args[0] == "chat:123"
        data = json.loads(call_args[1])
        assert data["role"] == "user"
        assert data["content"] == "Hello!"

    def test_add_turn_trims(self, memory: ConversationMemory) -> None:
        memory.add_turn(123, "user", "Hello!")

        pipe = memory._redis.pipeline.return_value
        pipe.ltrim.assert_called_once_with("chat:123", -memory.max_turns, -1)

    def test_add_turn_sets_ttl(self, memory: ConversationMemory) -> None:
        memory.add_turn(123, "user", "Hello!")

        pipe = memory._redis.pipeline.return_value
        pipe.expire.assert_called_once_with("chat:123", memory.ttl_seconds)

    def test_get_history(self, memory: ConversationMemory) -> None:
        memory._redis.lrange.return_value = [
            json.dumps({"role": "user", "content": "Question 1"}),
            json.dumps({"role": "assistant", "content": "Answer 1"}),
            json.dumps({"role": "user", "content": "Question 2"}),
        ]

        history = memory.get_history(123)

        assert len(history) == 3
        assert history[0].role == "user"
        assert history[0].content == "Question 1"
        assert history[1].role == "assistant"
        assert history[2].content == "Question 2"

    def test_get_history_empty(self, memory: ConversationMemory) -> None:
        memory._redis.lrange.return_value = []
        history = memory.get_history(999)
        assert history == []

    def test_get_history_text(self, memory: ConversationMemory) -> None:
        memory._redis.lrange.return_value = [
            json.dumps({"role": "user", "content": "What trials for EGFR?"}),
            json.dumps({"role": "assistant", "content": "Here are some trials..."}),
        ]

        text = memory.get_history_text(123)

        assert "User: What trials for EGFR?" in text
        assert "Assistant: Here are some trials..." in text

    def test_get_history_text_empty(self, memory: ConversationMemory) -> None:
        memory._redis.lrange.return_value = []
        text = memory.get_history_text(123)
        assert text == ""

    def test_get_history_text_preserves_full_messages(self, memory: ConversationMemory) -> None:
        long_msg = "x" * 3000
        memory._redis.lrange.return_value = [
            json.dumps({"role": "user", "content": long_msg}),
        ]

        text = memory.get_history_text(123)
        assert long_msg in text

    def test_clear(self, memory: ConversationMemory) -> None:
        memory.clear(123)
        memory._redis.delete.assert_called_once_with("chat:123")

    def test_has_history(self, memory: ConversationMemory) -> None:
        memory._redis.exists.return_value = 1
        assert memory.has_history(123) is True

        memory._redis.exists.return_value = 0
        assert memory.has_history(999) is False

    def test_handles_malformed_json(self, memory: ConversationMemory) -> None:
        memory._redis.lrange.return_value = [
            json.dumps({"role": "user", "content": "Valid"}),
            "not valid json",
            json.dumps({"role": "assistant", "content": "Also valid"}),
        ]

        history = memory.get_history(123)
        assert len(history) == 2  # skips malformed entry
