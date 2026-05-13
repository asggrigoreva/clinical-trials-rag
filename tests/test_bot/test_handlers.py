"""Unit tests for bot handlers."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.bot.handlers import cmd_start, cmd_help, handle_question, set_chain


class TestBotHandlers:
    @pytest.fixture
    def message(self) -> AsyncMock:
        """Create a mock Telegram message."""
        msg = AsyncMock()
        msg.text = "What trials exist for diabetes?"
        msg.chat = MagicMock()
        msg.chat.id = 12345
        msg.from_user = MagicMock()
        msg.from_user.id = 67890
        msg.from_user.username = "testuser"
        msg.bot = AsyncMock()
        return msg

    @pytest.mark.asyncio
    async def test_start_command(self, message: AsyncMock) -> None:
        await cmd_start(message)
        message.answer.assert_called_once()
        call_text = message.answer.call_args[0][0]
        assert "clinical trials" in call_text.lower()

    @pytest.mark.asyncio
    async def test_help_command(self, message: AsyncMock) -> None:
        await cmd_help(message)
        message.answer.assert_called_once()
        call_text = message.answer.call_args[0][0]
        assert "/start" in call_text

    @pytest.mark.asyncio
    async def test_handle_question_no_chain(self, message: AsyncMock) -> None:
        set_chain(None)
        await handle_question(message)
        message.answer.assert_called_once()
        call_text = message.answer.call_args[0][0]
        assert "starting up" in call_text.lower()

    @pytest.mark.asyncio
    async def test_handle_question_with_chain(self, message: AsyncMock) -> None:
        mock_chain = MagicMock()
        mock_answer = MagicMock()
        mock_answer.text = "Here are some diabetes trials..."
        mock_answer.sources = []
        mock_chain.ask.return_value = mock_answer
        set_chain(mock_chain)

        await handle_question(message)

        mock_chain.ask.assert_called_once_with("What trials exist for diabetes?", user_id=67890)
        message.answer.assert_called_once()
        call_text = message.answer.call_args[0][0]
        assert "diabetes trials" in call_text

    @pytest.mark.asyncio
    async def test_handle_question_with_sources(self, message: AsyncMock) -> None:
        mock_chain = MagicMock()
        mock_source = MagicMock()
        mock_source.nct_id = "NCT001"
        mock_answer = MagicMock()
        mock_answer.text = "Found a trial."
        mock_answer.sources = [mock_source]
        mock_chain.ask.return_value = mock_answer
        set_chain(mock_chain)

        await handle_question(message)

        call_text = message.answer.call_args[0][0]
        assert "NCT001" in call_text
        assert "Sources" in call_text

    @pytest.mark.asyncio
    async def test_handle_empty_message(self, message: AsyncMock) -> None:
        message.text = ""
        set_chain(MagicMock())
        await handle_question(message)
        message.answer.assert_not_called()

    @pytest.mark.asyncio
    async def test_handle_question_error(self, message: AsyncMock) -> None:
        mock_chain = MagicMock()
        mock_chain.ask.side_effect = RuntimeError("LLM failed")
        set_chain(mock_chain)

        await handle_question(message)

        call_text = message.answer.call_args[0][0]
        assert "something went wrong" in call_text.lower()
