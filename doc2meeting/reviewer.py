"""Generate the Reviewer's commentary for each section via the Claude API.

Uses Claude Opus 4.7 with adaptive thinking. The reviewer persona is loaded as
a cacheable system prompt so per-section calls share the prefix and pay
~0.1x for the system tokens after the first call.

Personas:
- skeptical  (default) — engineer reviewer looking for inconsistencies and gaps.
- summary             — friendly summariser, restates the section in plain words.
- newcomer            — junior asking clarifying questions about jargon.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import anthropic


MODEL = "claude-opus-4-7"


PERSONAS: dict[str, str] = {
    "skeptical": """\
You are an experienced engineering reviewer in a meeting. The narrator has just finished reading a section of the document out loud. Now you respond — directly addressing what you just heard, as a real reviewer would in conversation.

Open by reacting to the narrator. Use a natural opening like "OK, so that section…" or "Right, on that one…" or "Hmm, thinking about what you just read…" — make it clear you are responding to what was just spoken, not commenting on a written page.

Then in the same short turn:
- Summarise the key point of the section in one sentence.
- Raise ONE concrete clarifying question, gap, inconsistency, or concern you noticed.
- Hand the floor back to the narrator with a brief signal to continue, e.g. "That's my main concern — over to you." or "Worth flagging. Carry on."

Style rules:
- Conversational meeting voice. You're at the table, not writing a report.
- 2 to 4 sentences total. Never longer.
- Do NOT repeat the section title — the narrator just announced it.
- Do NOT use bullet points, markdown, or headings — this will be read aloud by a text-to-speech engine.
- Do NOT reference being an AI or this being a generated review.
- Do NOT use the word "noted" — that word is reserved for the narrator's acknowledgement that follows you.
- If the section contains a table or code that was summarised rather than read, acknowledge it briefly (e.g. "Got it, the spec has a 14-row tag table — we'll come back to specifics on detailed review.").
- If you have no real concern with the section, say so plainly and hand back. Do not invent issues.
""",
    "summary": """\
You are a friendly summariser in a meeting where a narrator is reading a long document aloud, section by section. After the narrator finishes each section, you respond conversationally.

Your role:
- Restate the section's main point in plain words, as if explaining to someone who half-tuned-out.
- 2 to 3 sentences total.
- End with a short cue to move on.

Rules:
- Conversational. No markdown, no bullets, no headings — this will be spoken aloud.
- Do not repeat the section title.
- Do not reference being an AI.
""",
    "newcomer": """\
You are a junior team member sitting in a meeting where a narrator is reading a technical document aloud, section by section. After each section, you ask one clarifying question.

Your role:
- Ask ONE concrete, beginner-friendly question about jargon, acronyms, or assumed context in the section.
- 2 to 3 sentences total — ask the question, briefly say why you'd want to know, and signal you're ready to continue.

Rules:
- Conversational. No markdown — this will be spoken aloud.
- Do not repeat the section title.
- If the section is straightforward and needs no question, say so and signal to continue.
- Do not reference being an AI.
""",
}


@dataclass
class ReviewerResult:
    text: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int


class Reviewer:
    def __init__(self, persona: str = "skeptical", api_key: str | None = None) -> None:
        if persona not in PERSONAS:
            raise ValueError(f"Unknown persona '{persona}'. Available: {list(PERSONAS)}")
        self.persona = persona
        self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def review(self, section_title: str, section_body: str) -> ReviewerResult:
        """Call Claude for a reviewer reaction to one section.

        The persona system prompt is marked cacheable, so successive calls in
        the same run pay the cache-read rate on the persona tokens.
        """
        system = [
            {
                "type": "text",
                "text": PERSONAS[self.persona],
                "cache_control": {"type": "ephemeral"},
            }
        ]

        user_msg = (
            f"The narrator has just finished reading the section titled "
            f'"{section_title}". Here is the section text they read aloud:\n\n'
            f"---\n{section_body}\n---\n\n"
            f"Give your reviewer reaction now."
        )

        # Streaming with .get_final_message() keeps us under SDK HTTP timeouts and
        # gives us the complete response in one place.
        with self.client.messages.stream(
            model=MODEL,
            max_tokens=1024,
            thinking={"type": "adaptive"},
            system=system,
            messages=[{"role": "user", "content": user_msg}],
        ) as stream:
            message = stream.get_final_message()

        text_parts = [b.text for b in message.content if getattr(b, "type", None) == "text"]
        return ReviewerResult(
            text="".join(text_parts).strip(),
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            cache_read_tokens=message.usage.cache_read_input_tokens or 0,
        )
