"""LangChain RAG chain: question → retrieval → LLM → answer.

Supports multiple LLM providers via config:
  - groq:   Free online API (Llama, Gemma, Mixtral)
  - openai:  Paid API (GPT-4o, GPT-4o-mini)
  - ollama:  Free local models (Llama, Mistral, etc.)

Usage::

    from src.rag.chain import RAGChain

    chain = RAGChain.from_settings(get_settings())
    answer = chain.ask("What Phase 3 trials target EGFR in lung cancer?")
    print(answer.text)
    print(answer.sources)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage
from loguru import logger

from src.config import Settings, get_settings
from src.rag.prompts import (
    SYSTEM_PROMPT,
    RAG_USER_TEMPLATE,
    RAG_USER_TEMPLATE_WITH_HISTORY,
    QUERY_REWRITE_PROMPT,
)
from src.rag.memory import ConversationMemory
from src.retrieval.retriever import Retriever, RetrievalResult



_PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}


def _build_llm(settings: Settings) -> BaseChatModel:
    """Create the appropriate LangChain chat model based on provider.

    All three providers use OpenAI-compatible APIs, so we use
    ChatOpenAI with different base_url and api_key.
    """
    from langchain_openai import ChatOpenAI

    provider = settings.llm_provider.lower()
    base_url = settings.llm_base_url or _PROVIDER_BASE_URLS.get(provider)

    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
    }

    if provider == "ollama":
        kwargs["api_key"] = "ollama"
        kwargs["base_url"] = base_url
    elif provider == "groq":
        kwargs["api_key"] = settings.llm_api_key
        kwargs["base_url"] = base_url
    elif provider == "openai":
        kwargs["api_key"] = settings.llm_api_key
        if base_url:
            kwargs["base_url"] = base_url
    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Supported: groq, openai, ollama."
        )

    logger.info(
        "LLM provider: {provider}, model: {model}",
        provider=provider,
        model=settings.llm_model,
    )
    return ChatOpenAI(**kwargs)




@dataclass
class RAGAnswer:
    """Response from the RAG chain."""

    text: str
    sources: list[RetrievalResult]
    context: str = ""


@dataclass
class RAGChain:
    """RAG chain: retrieve context → generate answer with LLM."""

    retriever: Retriever
    memory: ConversationMemory | None = None
    llm: BaseChatModel = field(init=False, repr=False)
    settings: Settings = field(default_factory=get_settings)
    top_k: int = 5

    def __post_init__(self) -> None:
        self.llm = _build_llm(self.settings)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAGChain:
        s = settings or get_settings()
        retriever = Retriever.from_settings(s)
        try:
            memory = ConversationMemory.from_settings(s)
            logger.info("Conversation memory enabled (Redis).")
        except Exception as e:
            logger.warning("Redis not available, memory disabled: {err}", err=str(e))
            memory = None
        return cls(retriever=retriever, memory=memory, settings=s)

    def ask(
        self,
        question: str,
        *,
        user_id: int | str | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> RAGAnswer:
        """Ask a question and get an answer grounded in clinical trial data.

        Args:
            question: User's question.
            user_id:  User identifier for conversation memory.
            filters:  Optional metadata filters for retrieval.
            top_k:    Override default number of retrieved chunks.

        Returns:
            RAGAnswer with generated text, source chunks, and raw context.
        """
        k = top_k or self.top_k

        try:
            from src.observability import record_request, track_duration, record_retrieval, record_answer, record_error
            record_request("ask")
        except ImportError:
            track_duration = None

        history_text = ""
        search_query = question
        if user_id and self.memory:
            history_text = self.memory.get_history_text(user_id)

        if history_text:
            search_query = self._rewrite_query(question, history_text)
            logger.info(
                "Query rewritten: '{orig}' → '{rewritten}'",
                orig=question[:60],
                rewritten=search_query[:60],
            )

        sources = self.retriever.retrieve(search_query, top_k=k, filters=filters)
        context = self.retriever.retrieve_with_context(search_query, top_k=k, filters=filters)

        logger.info(
            "RAG: retrieved {n} sources for: '{q}'",
            n=len(sources),
            q=question[:80],
        )

        try:
            if sources:
                record_retrieval(top_score=sources[0].score, num_chunks=len(sources))
        except Exception:
            pass

        if history_text:
            user_prompt = RAG_USER_TEMPLATE_WITH_HISTORY.format(
                history=history_text,
                context=context,
                question=question,
            )
        else:
            user_prompt = RAG_USER_TEMPLATE.format(
                context=context,
                question=question,
            )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        response = self.llm.invoke(messages)
        answer_text = response.content

        logger.info("RAG: generated answer ({n} chars).", n=len(answer_text))

        try:
            record_answer(len(answer_text))
        except Exception:
            pass

        if user_id and self.memory:
            self.memory.add_turn(user_id, "user", question)
            self.memory.add_turn(user_id, "assistant", answer_text)

        return RAGAnswer(
            text=answer_text,
            sources=sources,
            context=context,
        )

    def _rewrite_query(self, question: str, history: str) -> str:
        """Rewrite a follow-up question into a standalone search query.

        Uses the LLM to resolve references like "the first one",
        "that trial", "tell me more", etc. by incorporating context
        from conversation history.
        """
        try:
            prompt = QUERY_REWRITE_PROMPT.format(
                history=history,
                question=question,
            )
            response = self.llm.invoke([HumanMessage(content=prompt)])
            rewritten = response.content.strip()
            if not rewritten or len(rewritten) > 500:
                return question
            return rewritten
        except Exception as e:
            logger.warning("Query rewrite failed: {err}", err=str(e))
            return question
