"""Concatenate per-episode MP3s into one combined MP3 with ffmpeg.

Strategy: use ffmpeg's `concat` demuxer with `-c copy`. This works for MP3s
that share the same codec / sample rate / channels — which they do because
podvoice produces them with the same settings.

If `-c copy` fails (encoding mismatch), fall back to re-encoding via
`-c:a libmp3lame -b:a 192k`.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


class FfmpegNotFound(RuntimeError):
    pass


def _find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if not found:
        raise FfmpegNotFound("ffmpeg not on PATH — install via chocolatey or similar.")
    return found


def stitch_mp3s(mp3_paths: list[Path], out_path: Path) -> Path:
    """Concatenate the given MP3s in order into a single MP3 at `out_path`."""
    if not mp3_paths:
        raise ValueError("No MP3 inputs to stitch.")
    ffmpeg = _find_ffmpeg()

    # ffmpeg concat demuxer reads a text file with `file '<path>'` lines.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        listfile = Path(f.name)
        for p in mp3_paths:
            # Escape single quotes per ffmpeg's concat-list spec.
            escaped = str(p.resolve()).replace("'", r"'\''")
            f.write(f"file '{escaped}'\n")

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Try fast path: stream-copy (no re-encode).
        fast = [
            ffmpeg, "-y", "-f", "concat", "-safe", "0",
            "-i", str(listfile), "-c", "copy", str(out_path),
        ]
        result = subprocess.run(fast, capture_output=True, text=True)
        if result.returncode == 0:
            return out_path

        # Fallback: re-encode to a uniform MP3.
        slow = [
            ffmpeg, "-y", "-f", "concat", "-safe", "0",
            "-i", str(listfile),
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(out_path),
        ]
        result = subprocess.run(slow, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg stitch failed (exit {result.returncode}):\n{result.stderr}"
            )
        return out_path
    finally:
        try:
            listfile.unlink()
        except OSError:
            pass
