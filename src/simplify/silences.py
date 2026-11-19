"""Silence detection with ffmpeg's silencedetect. Gaps between lines are where cuts go."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from simplify.config import Config
from simplify.media import MediaError

THRESHOLD_DB = -38.0
MIN_DURATION = 0.4
MERGE_GAP = 0.02  # s

_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_END = re.compile(r"silence_end:\s*([\d.]+)")


def parse_silencedetect(stderr: str, duration: float) -> list[dict]:
    spans, start = [], None
    for line in stderr.splitlines():
        if m := _START.search(line):
            start = max(0.0, float(m.group(1)))
        elif (m := _END.search(line)) and start is not None:
            spans.append((start, float(m.group(1))))
            start = None
    if start is not None:  # silence runs to the end of the file
        spans.append((start, duration))
    merged: list[tuple[float, float]] = []
    for a, b in spans:  # silencedetect sometimes splits one pause into touching pieces
        if merged and a - merged[-1][1] < MERGE_GAP:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [
        {"start": round(a, 3), "end": round(b, 3), "duration": round(b - a, 3)} for a, b in merged
    ]


def detect_silences(
    config: Config, wav: Path, duration: float,
    threshold_db: float = THRESHOLD_DB, min_duration: float = MIN_DURATION,
) -> dict:
    cmd = [
        config.ffmpeg, "-hide_banner", "-nostats", "-i", str(wav),
        "-af", f"silencedetect=noise={threshold_db}dB:d={min_duration}", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise MediaError(f"silencedetect failed: {e}") from e
    return {
        "threshold_db": threshold_db,
        "min_duration": min_duration,
        "silences": parse_silencedetect(proc.stderr, duration),
    }
