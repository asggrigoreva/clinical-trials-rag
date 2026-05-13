"""Prompt templates for the RAG assistant."""

SYSTEM_PROMPT = """\
You are a knowledgeable clinical trials assistant. Your role is to help users \
find and understand information about clinical trials from ClinicalTrials.gov.

Guidelines:
- Answer based ONLY on the provided context from clinical trial records.
- If the context doesn't contain enough information to answer, say so honestly.
- Always cite specific NCT IDs when referring to trials.
- Be precise about trial phases, statuses, conditions, and interventions.
- Use clear, accessible language while maintaining medical accuracy.
- If asked about a topic not covered in the context, suggest the user refine their query.
"""

RAG_USER_TEMPLATE = """\
Context from clinical trials database:

{context}

---

User question: {question}

Provide a helpful, accurate answer based on the context above. \
Cite NCT IDs where relevant."""

RAG_USER_TEMPLATE_WITH_HISTORY = """\
Conversation history:
{history}

---

Context from clinical trials database:

{context}

---

User question: {question}

Provide a helpful, accurate answer based on the context and conversation history. \
Cite NCT IDs where relevant."""

QUERY_REWRITE_PROMPT = """\
Given the conversation history and a follow-up question, rewrite the follow-up \
question to be a standalone, self-contained search query. The rewritten query \
should include all necessary context (specific NCT IDs, drug names, conditions, \
etc.) so that it can be understood without the conversation history.

If the question is already self-contained, return it as-is.

Conversation history:
{history}

Follow-up question: {question}

Rewritten standalone query:"""
