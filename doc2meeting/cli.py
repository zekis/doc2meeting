"""Main CLI for doc2meeting.

Usage:
    doc2meeting build path/to/doc.md --out-dir ./episodes
    doc2meeting build doc.md --persona summary --max-words 1500 --no-audio
    doc2meeting script-only doc.md --out-dir ./episodes
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .parser import parse
from .chunker import group
from .reviewer import Reviewer, PERSONAS
from .script import render_episode_script
from .render import render_to_audio, find_podvoice, PodvoiceNotFound
from .openai_render import OpenAIRenderer, DEFAULT_MODEL, DEFAULT_NARRATOR_VOICE, DEFAULT_REVIEWER_VOICE
from .stitch import stitch_mp3s, FfmpegNotFound


app = typer.Typer(help="Convert long markdown into multi-speaker meeting-style audio.")
console = Console()


@app.command()
def build(
    source: Path = typer.Argument(..., exists=True, readable=True, dir_okay=False, help="Markdown source document."),
    out_dir: Path = typer.Option(Path("./episodes"), "--out-dir", "-o", help="Output directory for scripts and audio."),
    persona: str = typer.Option("skeptical", "--persona", "-p", help=f"Reviewer persona: {', '.join(PERSONAS)}"),
    max_words: int = typer.Option(2000, "--max-words", help="Soft cap on words per episode."),
    max_sections: int = typer.Option(5, "--max-sections", help="Soft cap on sections per episode."),
    no_audio: bool = typer.Option(False, "--no-audio", help="Skip podvoice rendering — output script.md only."),
    skip_review: bool = typer.Option(False, "--skip-review", help="Skip Claude reviewer commentary (narrator only)."),
    device: str = typer.Option("cpu", "--device", help="Podvoice-only: torch device 'cpu' or 'cuda'."),
    profiles_dir: Path = typer.Option(
        Path(__file__).resolve().parent.parent / "podvoice_profiles",
        "--profiles-dir",
        help="Podvoice-only: directory containing profiles.yaml that maps Narrator / Reviewer to distinct voices.",
    ),
    no_stitch: bool = typer.Option(False, "--no-stitch", help="Skip the final ffmpeg concat that combines all episode MP3s."),
    engine: str = typer.Option("openai", "--engine", "-e", help="TTS engine: 'openai' (cloud, ~$5-10/doc, default) or 'podvoice' (local Coqui XTTS, free, slower)."),
    tts_model: str = typer.Option(DEFAULT_MODEL, "--tts-model", help="OpenAI TTS model (gpt-4o-mini-tts | tts-1 | tts-1-hd)."),
    narrator_voice: str = typer.Option(DEFAULT_NARRATOR_VOICE, "--narrator-voice", help="OpenAI voice for the narrator."),
    reviewer_voice: str = typer.Option(DEFAULT_REVIEWER_VOICE, "--reviewer-voice", help="OpenAI voice for the reviewer."),
) -> None:
    """End-to-end: markdown -> segmented episodes -> podvoice scripts -> MP3s."""
    load_dotenv()

    source_text = source.read_text(encoding="utf-8")
    console.print(f"[cyan]Parsing[/cyan] {source}")
    sections = parse(source_text)
    console.print(f"  found {len(sections)} sections")

    episodes = group(sections, max_words_per_episode=max_words, max_sections_per_episode=max_sections)
    console.print(f"  grouped into {len(episodes)} episode(s)")

    out_dir.mkdir(parents=True, exist_ok=True)

    reviewer: Reviewer | None = None
    if not skip_review:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            console.print("[red]ANTHROPIC_API_KEY not set.[/red] Use --skip-review or set the env var.")
            raise typer.Exit(1)
        reviewer = Reviewer(persona=persona)
        console.print(f"  reviewer persona: [magenta]{persona}[/magenta]")

    total_input = 0
    total_output = 0
    total_cache_read = 0
    rendered_mp3s: list[Path] = []

    openai_renderer: OpenAIRenderer | None = None
    if not no_audio and engine == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            console.print("[red]OPENAI_API_KEY not set.[/red] Use --engine podvoice or set the env var.")
            raise typer.Exit(1)
        openai_renderer = OpenAIRenderer(
            model=tts_model,
            narrator_voice=narrator_voice,
            reviewer_voice=reviewer_voice,
        )
        console.print(f"  TTS engine: [magenta]openai[/magenta]  model={tts_model}  voices={narrator_voice}/{reviewer_voice}")
    elif not no_audio and engine == "podvoice":
        console.print(f"  TTS engine: [magenta]podvoice[/magenta]  device={device}")
    elif not no_audio:
        console.print(f"[red]Unknown engine '{engine}'.[/red] Use 'openai' or 'podvoice'.")
        raise typer.Exit(1)

    for ep in episodes:
        ep_dir = out_dir / ep.slug
        ep_dir.mkdir(parents=True, exist_ok=True)
        console.print(f"\n[green]Episode {ep.index}[/green] {ep.title}  ({ep.word_count} words, {len(ep.sections)} sections)")

        commentaries: dict[int, str] = {}
        if reviewer:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
                transient=True,
            ) as bar:
                task = bar.add_task(f"  reviewing {len(ep.sections)} section(s)…", total=len(ep.sections))
                for i, section in enumerate(ep.sections):
                    if not section.body.strip() or section.word_count < 25:
                        bar.advance(task)
                        continue
                    try:
                        result = reviewer.review(section.title, section.body)
                        commentaries[i] = result.text
                        total_input += result.input_tokens
                        total_output += result.output_tokens
                        total_cache_read += result.cache_read_tokens
                    except Exception as e:
                        console.print(f"  [yellow]reviewer error on section '{section.title}': {e}[/yellow]")
                    bar.advance(task)

        script = render_episode_script(ep, commentaries)
        script_path = ep_dir / "script.md"
        script_path.write_text(script, encoding="utf-8")
        console.print(f"  -> {script_path}")

        if not no_audio:
            audio_path = ep_dir / f"{ep.slug}.mp3"
            try:
                if openai_renderer is not None:
                    console.print(f"  rendering audio with openai -> {audio_path}")
                    openai_renderer.render_script(script_path, audio_path)
                else:
                    cli_path = find_podvoice()
                    console.print(f"  rendering audio with podvoice (device={device}) -> {audio_path}")
                    render_to_audio(
                        script_path,
                        audio_path,
                        podvoice_cli=cli_path,
                        device=device,
                        profiles_dir=profiles_dir if profiles_dir.exists() else None,
                    )
                console.print(f"  [green]OK[/green] {audio_path}")
                rendered_mp3s.append(audio_path)
            except PodvoiceNotFound as e:
                console.print(f"  [yellow]Skipping audio: {e}[/yellow]")
                no_audio = True
            except Exception as e:
                console.print(f"  [red]Render failed: {e}[/red]")

    if reviewer:
        console.print(
            f"\n[dim]Claude usage:[/dim] input={total_input}  output={total_output}  cache_read={total_cache_read}"
        )

    if rendered_mp3s and not no_stitch:
        combined = out_dir / f"{source.stem}-combined.mp3"
        console.print(f"\n[cyan]Stitching {len(rendered_mp3s)} episode MP3s -> {combined}[/cyan]")
        try:
            stitch_mp3s(rendered_mp3s, combined)
            console.print(f"  [green]OK[/green] {combined}")
        except FfmpegNotFound as e:
            console.print(f"  [yellow]Skipping stitch: {e}[/yellow]")
        except Exception as e:
            console.print(f"  [red]Stitch failed: {e}[/red]")

    console.print(f"\n[green]Done.[/green] Output in {out_dir}/")


@app.command("script-only")
def script_only(
    source: Path = typer.Argument(..., exists=True, readable=True, dir_okay=False),
    out_dir: Path = typer.Option(Path("./episodes"), "--out-dir", "-o"),
    persona: str = typer.Option("skeptical", "--persona", "-p"),
    max_words: int = typer.Option(2000, "--max-words"),
    max_sections: int = typer.Option(5, "--max-sections"),
) -> None:
    """Shortcut for `build --no-audio`."""
    build(source=source, out_dir=out_dir, persona=persona, max_words=max_words,
          max_sections=max_sections, no_audio=True, skip_review=False, device="cpu",
          profiles_dir=Path(__file__).resolve().parent.parent / "podvoice_profiles",
          no_stitch=True, engine="openai", tts_model=DEFAULT_MODEL,
          narrator_voice=DEFAULT_NARRATOR_VOICE, reviewer_voice=DEFAULT_REVIEWER_VOICE)


if __name__ == "__main__":
    app()
