"""Render an Episode as a podvoice-format script.

Layout per section:

    [Narrator | neutral]
    Section title.
    First sentence-group (<200 chars).

    [Narrator | neutral]
    Next sentence-group...

    [Reviewer | thoughtful]
    Reviewer commentary (also chunked if long).

    [Narrator | neutral]
    Noted.

The narrator's "Noted." acknowledgment after each reviewer turn gives the audio
a meeting-style rhythm and a clean handoff to the next section.

XTTS warns at >250 chars per call and may truncate. We chunk to <=200 chars at
sentence boundaries so nothing is lost.
"""

from __future__ import annotations

import re

from .chunker import Episode
from .cleaner import clean


NARRATOR_VOICE = "Narrator"
REVIEWER_VOICE = "Reviewer"

# XTTS warns and may truncate any single SENTENCE longer than ~250 chars.
# We keep individual sentences under this; multiple sentences can share a
# block (podvoice ships the whole block to coqui which splits at sentence
# boundaries internally). Block-level concatenation is unlimited.
MAX_SENTENCE_CHARS = 240

# Soft cap for chunk packing — keeps each block listenable without forcing
# tiny blocks (podvoice inserts a 300ms gap between consecutive blocks, so
# over-chunking creates choppy pauses).
SOFT_BLOCK_CHARS = 800


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long_segment(segment: str, max_chars: int) -> list[str]:
    """Split a single oversize segment with progressively harder strategies.

    Layered fallback:
    1. On semicolons / colons (clause boundaries).
    2. On commas (sub-clause boundaries).
    3. Hard word-boundary split at max_chars (last resort — preserves words).

    Guarantees: every returned chunk is <= max_chars (unless it's a single word
    longer than max_chars, which can't be split).
    """
    if len(segment) <= max_chars:
        return [segment]

    # Try clause-level breaks first.
    for delimiter in ["; ", ": ", ", "]:
        if delimiter in segment:
            parts = segment.split(delimiter)
            # Rejoin parts under max_chars greedily.
            packed: list[str] = []
            current = ""
            for i, p in enumerate(parts):
                # Restore the delimiter on every part except the last.
                piece = p + delimiter if i < len(parts) - 1 else p
                if not current:
                    current = piece
                elif len(current) + len(piece) <= max_chars:
                    current = current + piece
                else:
                    packed.append(current.rstrip())
                    current = piece
            if current:
                packed.append(current.rstrip())
            # Recurse — any remaining oversize part falls to the next strategy.
            out: list[str] = []
            for piece in packed:
                if len(piece) <= max_chars:
                    out.append(piece)
                else:
                    out.extend(_split_long_segment(piece, max_chars))
            return out

    # No clause delimiter left — hard split at word boundaries.
    words = segment.split()
    out2: list[str] = []
    current = ""
    for w in words:
        if not current:
            current = w
        elif len(current) + 1 + len(w) <= max_chars:
            current = current + " " + w
        else:
            out2.append(current)
            current = w
    if current:
        out2.append(current)
    return out2


def chunk_for_tts(
    text: str,
    max_sentence_chars: int = MAX_SENTENCE_CHARS,
    soft_block_chars: int = SOFT_BLOCK_CHARS,
) -> list[str]:
    """Split text into speaker blocks for podvoice.

    Rules:
    - Multi-sentence blocks are fine — coqui splits at sentence boundaries internally.
    - Pack sentences into blocks up to soft_block_chars to avoid choppy 300ms
      inter-block gaps from podvoice.
    - Any single sentence longer than max_sentence_chars is broken down with the
      clause/word-boundary fallback to avoid XTTS truncation.
    """
    text = text.strip()
    if not text:
        return []

    # Treat blank lines as hard breaks (preserves paragraph structure).
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []

    for para in paragraphs:
        # Collapse internal newlines into spaces.
        para = re.sub(r"\s+", " ", para)
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]

        current = ""
        for s in sentences:
            # Long single sentence — break it down and flush the accumulator.
            if len(s) > max_sentence_chars:
                if current:
                    chunks.append(current)
                    current = ""
                for piece in _split_long_segment(s, max_sentence_chars):
                    chunks.append(piece)
                continue

            # Pack the sentence into the current block if it fits the soft cap.
            if not current:
                current = s
            elif len(current) + 1 + len(s) <= soft_block_chars:
                current = current + " " + s
            else:
                chunks.append(current)
                current = s

        if current:
            chunks.append(current)

    return chunks


def _emit_block(lines: list[str], speaker: str, emotion: str, text: str) -> None:
    """Append a single speaker block to the script."""
    if not text.strip():
        return
    lines.append(f"[{speaker} | {emotion}]")
    lines.append(text.strip())
    lines.append("")


def _emit_chunked(lines: list[str], speaker: str, emotion: str, text: str) -> None:
    """Append one speaker block per TTS-safe chunk of `text`."""
    for chunk in chunk_for_tts(text):
        _emit_block(lines, speaker, emotion, chunk)


def render_episode_script(
    episode: Episode,
    reviewer_commentaries: dict[int, str],
    narrator_emotion: str = "neutral",
    reviewer_emotion: str = "thoughtful",
) -> str:
    """Build a podvoice script.md for one episode.

    No episode-number announcement. The MP3 filename and folder structure
    already carry that information for the listener; saying it out loud in
    every episode is noise.
    """
    lines: list[str] = []

    for i, section in enumerate(episode.sections):
        # Section announcement (own block for a brief pause before the body).
        _emit_block(lines, NARRATOR_VOICE, narrator_emotion,
                    f"Section: {section.title}.")

        # Section body, chunked.
        body = clean(section.body)
        _emit_chunked(lines, NARRATOR_VOICE, narrator_emotion, body)

        # Reviewer reaction, chunked.
        commentary = reviewer_commentaries.get(i, "").strip()
        if commentary:
            _emit_chunked(lines, REVIEWER_VOICE, reviewer_emotion, commentary)
            # Narrator acknowledges and signals the next section.
            _emit_block(lines, NARRATOR_VOICE, narrator_emotion, "Noted.")

    return "\n".join(lines)
