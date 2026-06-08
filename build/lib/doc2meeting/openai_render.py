"""OpenAI TTS renderer for podvoice-format scripts.

Reads the same `[Speaker | emotion]` markdown that podvoice consumes, calls
OpenAI's text-to-speech API once per speaker block (with a role-appropriate
steering prompt for `gpt-4o-mini-tts`), and stitches the resulting audio
segments into a single MP3 per episode using pydub.

Voices: defaults to `cedar` (Narrator) and `marin` (Reviewer) — OpenAI's
recommended highest-quality voices, audibly distinct.

Cost: roughly $5–10 per ~50k-word document on `gpt-4o-mini-tts`.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
from pydub import AudioSegment


DEFAULT_MODEL = "gpt-4o-mini-tts"
DEFAULT_NARRATOR_VOICE = "cedar"
DEFAULT_REVIEWER_VOICE = "marin"
INTER_BLOCK_GAP_MS = 300

# Steering prompts for `gpt-4o-mini-tts`. These are ignored by `tts-1` /
# `tts-1-hd`; the model parameter dispatches.
NARRATOR_INSTRUCTIONS = (
    "Speak as a clear, neutral, professional technical narrator reading "
    "an engineering specification aloud in a meeting. Measured pace, natural "
    "sentence rhythm, no extra emotion or inflection — your job is to "
    "communicate the content clearly so engineers can follow along."
)

REVIEWER_INSTRUCTIONS = (
    "Speak as an experienced engineering reviewer reacting in a meeting "
    "after just hearing the narrator read a section aloud. Natural "
    "conversational tone, slightly thoughtful and skeptical, like someone "
    "thinking out loud about a colleague's spec. Pause briefly at commas."
)


# Matches `[Speaker | emotion]` or `[Speaker]` at the start of a line.
_SPEAKER_HEADER_RE = re.compile(r"^\[([^|\]]+?)(?:\s*\|\s*[^\]]+)?\]\s*$")


@dataclass
class SpeakerBlock:
    speaker: str
    text: str


def parse_script(script_path: Path) -> list[SpeakerBlock]:
    """Parse the podvoice-style script.md into a list of speaker blocks."""
    blocks: list[SpeakerBlock] = []
    current_speaker: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_speaker, current_lines
        if current_speaker is not None and current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                blocks.append(SpeakerBlock(speaker=current_speaker, text=text))
        current_lines = []

    for raw in script_path.read_text(encoding="utf-8").splitlines():
        m = _SPEAKER_HEADER_RE.match(raw.strip())
        if m:
            flush()
            current_speaker = m.group(1).strip()
            continue
        if current_speaker is None:
            continue
        current_lines.append(raw)
    flush()
    return blocks


class OpenAIRenderer:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        narrator_voice: str = DEFAULT_NARRATOR_VOICE,
        reviewer_voice: str = DEFAULT_REVIEWER_VOICE,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.voices = {
            "Narrator": narrator_voice,
            "Reviewer": reviewer_voice,
        }
        self.instructions = {
            "Narrator": NARRATOR_INSTRUCTIONS,
            "Reviewer": REVIEWER_INSTRUCTIONS,
        }
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def _voice_for(self, speaker: str) -> str:
        return self.voices.get(speaker, self.voices["Narrator"])

    def _instructions_for(self, speaker: str) -> str | None:
        return self.instructions.get(speaker)

    def _synthesise_block(self, block: SpeakerBlock) -> AudioSegment:
        """Call OpenAI TTS for one block, return decoded audio."""
        params = {
            "model": self.model,
            "voice": self._voice_for(block.speaker),
            "input": block.text,
            "response_format": "mp3",
        }
        # `instructions` is only honoured by `gpt-4o-mini-tts` and ignored by
        # the older `tts-1` / `tts-1-hd` — passing it on those raises.
        if self.model == "gpt-4o-mini-tts":
            instructions = self._instructions_for(block.speaker)
            if instructions:
                params["instructions"] = instructions

        with self.client.audio.speech.with_streaming_response.create(**params) as resp:
            mp3_bytes = b"".join(resp.iter_bytes())
        return AudioSegment.from_file(io.BytesIO(mp3_bytes), format="mp3")

    def render_script(self, script_path: Path, out_path: Path) -> Path:
        """Render one podvoice script.md into one MP3 via the OpenAI TTS API."""
        blocks = parse_script(script_path)
        if not blocks:
            raise ValueError(f"No speaker blocks found in {script_path}")

        gap = AudioSegment.silent(duration=INTER_BLOCK_GAP_MS)
        combined: AudioSegment | None = None
        for i, block in enumerate(blocks):
            segment = self._synthesise_block(block)
            if combined is None:
                combined = segment
            else:
                combined = combined + gap + segment

        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert combined is not None
        combined.export(out_path, format=out_path.suffix.lstrip(".") or "mp3")
        return out_path
