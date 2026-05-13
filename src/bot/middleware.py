"""Bot middleware (logging, rate limiting)."""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import Message
from loguru import logger


class LoggingMiddleware(BaseMiddleware):
    """Log every incoming message."""

    async def __call__(
        self,
        handler: Callable[[Message, dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: dict[str, Any],
    ) -> Any:
        user = event.from_user
        user_info = f"{user.id} (@{user.username})" if user else "unknown"
        text_preview = (event.text or "")[:50]
        logger.info("Message from {user}: '{text}'", user=user_info, text=text_preview)

        return await handler(event, data)
