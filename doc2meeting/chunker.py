"""Group parsed sections into episodes.

An episode is one MP3. The user wanted "dynamic split based on heading count
and word count" — so each episode accumulates sections until it would exceed
either the per-episode word budget or the per-episode heading budget. H1
boundaries always force a new episode (chapters never share an MP3).

Tunable budgets default to ~10-15 minutes of audio per episode at ~150 wpm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .parser import Section


@dataclass
class Episode:
    index: int                       # 1-based
    title: str                       # human-readable episode title
    sections: list[Section] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(s.word_count for s in self.sections)

    @property
    def slug(self) -> str:
        slug = (
            self.title.lower()
            .replace("/", "-")
            .replace(" ", "-")
            .replace(":", "")
        )
        slug = "".join(c for c in slug if c.isalnum() or c == "-")
        while "--" in slug:
            slug = slug.replace("--", "-")
        return f"episode-{self.index:02d}-{slug.strip('-')}"


def group(
    sections: list[Section],
    max_words_per_episode: int = 2000,
    max_sections_per_episode: int = 5,
) -> list[Episode]:
    """Pack sections into episodes under the per-episode budgets.

    Rules (in order):
    1. A new H1 always starts a new episode.
    2. If adding the next section would exceed either budget, start a new episode.
    3. A single oversized section gets its own episode (the budget is a soft limit).
    """
    episodes: list[Episode] = []
    current: Episode | None = None
    current_h1: str | None = None

    def open_episode(seed_section: Section) -> Episode:
        idx = len(episodes) + 1
        # Title the episode after the first section. For multi-section episodes
        # we'll suffix with "(part N)" if needed (rare — let the user rename).
        title = seed_section.full_path or seed_section.title
        ep = Episode(index=idx, title=title)
        episodes.append(ep)
        return ep

    for section in sections:
        starts_h1 = section.level == 1 and section.title != current_h1
        if section.level == 1:
            current_h1 = section.title

        if current is None or starts_h1:
            current = open_episode(section)
            current.sections.append(section)
            continue

        # Soft budget checks.
        would_exceed_words = current.word_count + section.word_count > max_words_per_episode
        would_exceed_sections = len(current.sections) >= max_sections_per_episode
        if would_exceed_words or would_exceed_sections:
            current = open_episode(section)
        current.sections.append(section)

    # If multiple episodes share the same H1, append "part N" suffixes.
    by_h1: dict[str, list[Episode]] = {}
    for ep in episodes:
        h1 = ep.sections[0].full_path.split(" / ")[0] if ep.sections else ep.title
        by_h1.setdefault(h1, []).append(ep)
    for h1, eps in by_h1.items():
        if len(eps) > 1:
            for i, ep in enumerate(eps, 1):
                ep.title = f"{h1} (part {i})"

    return episodes
