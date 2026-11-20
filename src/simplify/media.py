"""Thin wrappers around ffprobe/ffmpeg. Always pass argument lists, never shell strings."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from simplify.config import Config


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, check=True, **kw)
    except FileNotFoundError as e:
        raise MediaError(f"{cmd[0]} not found; run `simplify doctor`") from e
    except subprocess.CalledProcessError as e:
        tail = e.stderr.decode(errors="replace").strip().splitlines()[-3:]
        raise MediaError(f"{Path(cmd[0]).name} failed: {' / '.join(tail)}") from e


def ffprobe(config: Config, path: Path) -> dict:
    out = _run([
        config.ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path),
    ]).stdout
    return json.loads(out)


def decode_audio(config: Config, path: Path, stream: int = 0) -> tuple[np.ndarray, int]:
    """Decode one audio stream at its native rate. Returns (samples[n, channels] float32, rate)."""
    info = ffprobe(config, path)
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not audio:
        raise MediaError(f"{path.name} has no audio")
    s = audio[stream]
    channels, rate = int(s["channels"]), int(s["sample_rate"])
    raw = _run([
        config.ffmpeg, "-v", "error", "-i", str(path), "-map", f"0:a:{stream}",
        "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels), rate


def write_wav(config: Config, samples: np.ndarray, rate: int, dst: Path, codec: str = "pcm_s24le") -> None:
    """Write mono float samples as a WAV through ffmpeg."""
    _run([
        config.ffmpeg, "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "-",
        "-acodec", codec, str(dst),
    ], input=np.ascontiguousarray(samples, dtype=np.float32).tobytes())


def extract_channel(
    config: Config, src: Path, dst: Path, channel: int, rate: int, codec: str = "pcm_s16le"
) -> None:
    """Write one source channel (0-based) as a mono WAV."""
    _run([
        config.ffmpeg, "-v", "error", "-y", "-i", str(src), "-map", "0:a:0",
        "-af", f"pan=mono|c0=c{channel}", "-ar", str(rate), "-acodec", codec, str(dst),
    ])
