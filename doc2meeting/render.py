"""Invoke podvoice as a subprocess to turn a script.md into an MP3.

We don't import podvoice as a library because it has heavy ML dependencies
(Coqui XTTS, torch, ffmpeg) and a separate environment is cleaner. We require
the user to have a working `podvoice` CLI on PATH (typically a venv at
d:/Git/podvoice).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


class PodvoiceNotFound(RuntimeError):
    pass


def find_podvoice() -> str:
    """Locate the podvoice CLI executable.

    Search order:
    1. `podvoice` on PATH.
    2. d:/Git/podvoice/.venv/Scripts/podvoice.exe (Windows) or .venv/bin/podvoice.
    """
    found = shutil.which("podvoice")
    if found:
        return found

    candidates = [
        Path("d:/Git/podvoice/.venv/Scripts/podvoice.exe"),
        Path("d:/Git/podvoice/.venv/bin/podvoice"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)

    raise PodvoiceNotFound(
        "podvoice CLI not found. Install it from https://github.com/aman179102/podvoice "
        "or add it to PATH. See d:/Git/doc2meeting/README.md for setup."
    )


def render_to_audio(
    script_path: Path,
    out_path: Path,
    podvoice_cli: str | None = None,
    device: str = "cpu",
    profiles_dir: Path | None = None,
) -> Path:
    """Run `podvoice render <script> --out <out> --device <device>` and return the output path.

    Use `device="cuda"` if a CUDA torch is installed in podvoice's venv — typically
    3x+ faster for XTTS than CPU.

    `profiles_dir` points at a directory containing `profiles.yaml`. When set,
    podvoice uses the speaker -> voice mapping defined there instead of its
    deterministic name-hash voice picker.
    """
    cli = podvoice_cli or find_podvoice()
    cmd = [cli, "render", str(script_path), "--out", str(out_path), "--device", device]
    if profiles_dir is not None:
        cmd += ["--profiles-dir", str(profiles_dir)]
    # COQUI_TOS_AGREED=1 pre-accepts the XTTS v2 non-commercial license prompt.
    env = {**os.environ, "COQUI_TOS_AGREED": "1"}
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise RuntimeError(
            f"podvoice failed (exit {result.returncode}):\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    return out_path
