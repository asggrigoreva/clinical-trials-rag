"""Aiogram bot initialisation and startup.

Run:  python -m src.bot.app
      (or: make bot)
"""

from __future__ import annotations

import asyncio

from aiogram import Bot, Dispatcher
from loguru import logger

from src.config import get_settings
from src.bot.handlers import router, set_chain
from src.bot.middleware import LoggingMiddleware
from src.rag.chain import RAGChain


async def main() -> None:
    """Start the Telegram bot."""
    settings = get_settings()

    try:
        from src.observability import setup_observability
        setup_observability(settings)
    except Exception as e:
        logger.warning("Observability setup skipped: {err}", err=str(e))

    if not settings.telegram_bot_token or settings.telegram_bot_token.startswith("123456"):
        logger.error(
            "TELEGRAM_BOT_TOKEN is not set. "
            "Get one from @BotFather on Telegram and add it to .env"
        )
        return

    logger.info("Initializing RAG chain...")
    chain = RAGChain.from_settings(settings)
    set_chain(chain)
    logger.info("RAG chain ready.")

    bot = Bot(token=settings.telegram_bot_token)
    dp = Dispatcher()

    dp.message.middleware(LoggingMiddleware())
    dp.include_router(router)

    logger.info("Starting Telegram bot...")
    try:
        await dp.start_polling(bot, skip_updates=True)
    finally:
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
