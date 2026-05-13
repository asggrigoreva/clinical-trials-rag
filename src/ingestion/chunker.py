"""Split parsed trial documents into chunks with metadata.

Chunking strategy:
  - Split by section boundaries (double newline) first, then by sentences
    within sections if a section exceeds chunk_size.
  - Each chunk carries full metadata from the parent trial (nct_id, status,
    phase, etc.) plus a chunk index and the S3 key for full-text retrieval.

Usage::

    from src.ingestion.parser import parse_study
    from src.ingestion.chunker import chunk_trial, TrialChunk

    parsed = parse_study(raw_dict)
    chunks: list[TrialChunk] = chunk_trial(parsed, chunk_size=512, chunk_overlap=64)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.ingestion.parser import ParsedTrial


@dataclass
class TrialChunk:
    """A single chunk of a trial document, ready for embedding."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_trial(
    trial: ParsedTrial,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[TrialChunk]:
    """Split a ParsedTrial into overlapping text chunks.

    Args:
        trial:         Parsed trial with text and metadata.
        chunk_size:    Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks in characters.

    Returns:
        List of TrialChunk objects with text and metadata.
    """
    if not trial.text.strip():
        return []

    raw_chunks = _split_text(trial.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    s3_key = f"trials/{trial.nct_id}.json"

    result = []
    for idx, text in enumerate(raw_chunks):
        chunk_meta = {
            **trial.metadata,
            "chunk_index": idx,
            "total_chunks": len(raw_chunks),
            "s3_key": s3_key,
        }
        result.append(TrialChunk(text=text, metadata=chunk_meta))

    return result


def _split_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text into chunks respecting section and sentence boundaries.

    Strategy:
      1. Split text into sections (separated by blank lines).
      2. Greedily accumulate sections into chunks up to chunk_size.
      3. If a single section exceeds chunk_size, split it by sentences.
      4. Apply overlap between chunks.
    """
    sections = re.split(r"\n{2,}", text.strip())

    pieces: list[str] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if len(section) <= chunk_size:
            pieces.append(section)
        else:
            sentences = _split_into_sentences(section)
            pieces.extend(sentences)

    if not pieces:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for piece in pieces:
        piece_len = len(piece)

        if current_len > 0 and current_len + piece_len + 1 > chunk_size:
            chunks.append("\n".join(current_parts))
            overlap_text = _get_overlap(current_parts, chunk_overlap)
            if overlap_text:
                current_parts = [overlap_text]
                current_len = len(overlap_text)
            else:
                current_parts = []
                current_len = 0

        current_parts.append(piece)
        current_len += piece_len + (1 if current_len > 0 else 0)  # +1 for newline

    if current_parts:
        chunks.append("\n".join(current_parts))

    return chunks


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentence-level pieces.

    Simple approach: split on sentence-ending punctuation followed by
    whitespace, but keep the punctuation with the sentence.
    """
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    merged: list[str] = []
    for part in parts:
        if merged and len(merged[-1]) < 80:
            merged[-1] = merged[-1] + " " + part
        else:
            merged.append(part)
    return merged


def _get_overlap(parts: list[str], overlap_size: int) -> str:
    """Extract trailing text from parts to use as overlap for the next chunk."""
    if overlap_size <= 0:
        return ""

    full = "\n".join(parts)
    if len(full) <= overlap_size:
        return full
    return full[-overlap_size:]
