"""Telegram message handlers."""

from __future__ import annotations

import re

from aiogram import Router, types
from aiogram.filters import CommandStart, Command
from loguru import logger

from src.rag.chain import RAGChain
from src.ingestion.parser import parse_study

router = Router()

_chain: RAGChain | None = None

_NCT_ID_RE = re.compile(r"NCT\d{7,8}", re.IGNORECASE)


def set_chain(chain: RAGChain) -> None:
    """Set the RAG chain instance (called on startup)."""
    global _chain
    _chain = chain


@router.message(CommandStart())
async def cmd_start(message: types.Message) -> None:
    """Handle /start command."""
    await message.answer(
        "👋 Hi! I'm a clinical trials assistant.\n\n"
        "Ask me anything about clinical trials from ClinicalTrials.gov. "
        "For example:\n\n"
        "• What Phase 3 immunotherapy trials exist for lung cancer?\n"
        "• Are there any recruiting trials for diabetes?\n"
        "• What are the eligibility criteria for pembrolizumab trials?\n\n"
        "I remember our conversation, so you can ask follow-up questions!\n"
        "Use /clear to reset conversation history.\n"
        "Use /details NCT_ID to see full trial details."
    )


@router.message(Command("help"))
async def cmd_help(message: types.Message) -> None:
    """Handle /help command."""
    await message.answer(
        "🔍 **How to use this bot:**\n\n"
        "Simply type your question about clinical trials and I'll search "
        "the database and provide an answer with sources.\n\n"
        "**Commands:**\n"
        "/start — Welcome message\n"
        "/help — This help message\n"
        "/clear — Clear conversation history\n"
        "/details NCT\\_ID — Show full trial details\n\n"
        "**Tips:**\n"
        "• Be specific about conditions, drugs, or phases\n"
        "• Ask follow-up questions — I remember the context\n"
        "• Each answer includes NCT IDs you can look up on clinicaltrials.gov",
        parse_mode="Markdown",
    )


@router.message(Command("clear"))
async def cmd_clear(message: types.Message) -> None:
    """Handle /clear command — reset conversation memory."""
    if _chain and _chain.memory and message.from_user:
        _chain.memory.clear(message.from_user.id)
    await message.answer("🧹 Conversation history cleared. Ask me a new question!")


@router.message(Command("details"))
async def cmd_details(message: types.Message) -> None:
    """Handle /details NCT_ID — show full trial details from S3."""
    if _chain is None:
        await message.answer("⚠️ Bot is still starting up, please wait a moment...")
        return

    if not _chain.retriever.storage:
        await message.answer("⚠️ S3 storage is not configured.")
        return

    text = message.text or ""
    match = _NCT_ID_RE.search(text)

    if not match:
        await message.answer(
            "Please provide an NCT ID. Example:\n"
            "/details NCT01854034"
        )
        return

    nct_id = match.group(0).upper()

    logger.info(
        "User {user_id}: /details {nct_id}",
        user_id=message.from_user.id if message.from_user else "unknown",
        nct_id=nct_id,
    )

    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")

    try:
        raw = _chain.retriever.storage.download_trial(nct_id)

        if raw is None:
            await message.answer(
                f"Trial {nct_id} not found in the database.\n\n"
                f"You can look it up directly at:\n"
                f"https://clinicaltrials.gov/study/{nct_id}"
            )
            return

        response = _format_trial_details(nct_id, raw)

        if len(response) > 4000:
            await message.answer(response[:4000])
            remaining = response[4000:]
            if remaining.strip():
                await message.answer(remaining[:4000])
        else:
            await message.answer(response)

    except Exception as e:
        logger.error("Error fetching details for {nct_id}: {err}", nct_id=nct_id, err=str(e))
        await message.answer(
            f"Sorry, something went wrong fetching details for {nct_id}. "
            "Please try again."
        )


def _escape_md(text: str) -> str:
    """Escape Markdown special characters for Telegram."""
    for ch in ("_", "*", "[", "]", "(", ")", "~", "`", ">", "#", "+", "-", "=", "|", "{", "}", ".", "!"):
        text = text.replace(ch, f"\\{ch}")
    return text


def _format_trial_details(nct_id: str, raw: dict) -> str:
    """Format a raw trial JSON into a readable Telegram message (plain text)."""
    parsed = parse_study(raw)

    meta = parsed.metadata
    parts = [f"📋 Trial {nct_id}\n"]

    title = meta.get("brief_title", "")
    if title:
        parts.append(f"Title: {title}\n")

    status = meta.get("status", "Unknown")
    parts.append(f"Status: {status}")

    phases = meta.get("phases", [])
    if phases:
        parts.append(f"Phase: {', '.join(phases)}")

    conditions = meta.get("conditions", [])
    if conditions:
        parts.append(f"\nConditions: {', '.join(conditions[:10])}")

    interventions = meta.get("interventions", [])
    if interventions:
        parts.append(f"Interventions: {', '.join(interventions[:10])}")

    start = meta.get("start_date", "")
    completion = meta.get("completion_date", "")
    if start or completion:
        date_str = ""
        if start:
            date_str += f"Start: {start}"
        if completion:
            date_str += f" | Completion: {completion}"
        parts.append(f"\nDates: {date_str.strip()}")

    sponsor = meta.get("sponsor", "")
    if sponsor:
        parts.append(f"Sponsor: {sponsor}")

    enrollment = meta.get("enrollment_count", "")
    if enrollment:
        parts.append(f"Enrollment: {enrollment}")

    text = parsed.text
    if text:
        preview = text[:2500]
        if len(text) > 2500:
            preview += "..."
        parts.append(f"\nDetails:\n{preview}")

    parts.append(f"\n🔗 https://clinicaltrials.gov/study/{nct_id}")

    return "\n".join(parts)


@router.message()
async def handle_question(message: types.Message) -> None:
    """Handle any text message as a clinical trials question."""
    if not message.text:
        return

    if _chain is None:
        await message.answer("⚠️ Bot is still starting up, please wait a moment...")
        return

    question = message.text.strip()
    if not question:
        return

    user_id = message.from_user.id if message.from_user else None

    logger.info(
        "User {user_id}: '{q}'",
        user_id=user_id or "unknown",
        q=question[:80],
    )

    await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")

    try:
        answer = _chain.ask(question, user_id=user_id)

        response_parts = [answer.text]

        if answer.sources:
            sources_str = ", ".join(
                f"[{s.nct_id}](https://clinicaltrials.gov/study/{s.nct_id})"
                for s in answer.sources[:5]
            )
            response_parts.append(f"\n\n📎 **Sources:** {sources_str}")

        response = "".join(response_parts)

        if len(response) > 4000:
            response = response[:3950] + "\n\n_(truncated)_"

        await message.answer(response, parse_mode="Markdown")

    except Exception as e:
        try:
            from src.observability import record_error
            record_error(type(e).__name__)
        except ImportError:
            pass
        logger.error("Error processing question: {err}", err=str(e))
        await message.answer(
            "Sorry, something went wrong while processing your question. "
            "Please try again."
        )
