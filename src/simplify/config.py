"""Where things live. All state is files under $SIMPLIFY_ROOT; nothing hidden."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path.home() / "Videos" / "Simplify AI"
DEFAULT_WHISPER_MODEL = "ggml-small.en.bin"
FIXTURE_NAME = "IMG_6157.MOV"
# Homebrew's plain `ffmpeg` has no libass (needed to burn in captions); `ffmpeg-full`
# does but is keg-only, so it isn't on PATH. Prefer it when present.
FFMPEG_FULL_DIRS = [Path("/opt/homebrew/opt/ffmpeg-full/bin"), Path("/usr/local/opt/ffmpeg-full/bin")]


@dataclass(frozen=True)
class Config:
    root: Path
    whisper_model: str = DEFAULT_WHISPER_MODEL
    ffmpeg_dir: Path | None = None

    @property
    def ffmpeg(self) -> str:
        return str(self.ffmpeg_dir / "ffmpeg") if self.ffmpeg_dir else "ffmpeg"

    @property
    def ffprobe(self) -> str:
        return str(self.ffmpeg_dir / "ffprobe") if self.ffmpeg_dir else "ffprobe"

    @property
    def raw(self) -> Path:
        return self.root / "Raw"

    @property
    def tools(self) -> Path:
        return self.root / "Tools"

    @property
    def sfx(self) -> Path:
        return self.tools / "SFX"

    @property
    def music(self) -> Path:
        return self.tools / "Music"

    @property
    def fonts(self) -> Path:
        return self.tools / "Fonts"

    @property
    def exports(self) -> Path:
        return self.root / "Exports"

    @property
    def work(self) -> Path:
        return self.root / "Work"

    @property
    def whisper_model_path(self) -> Path:
        return self.tools / self.whisper_model

    def required_dirs(self) -> list[Path]:
        return [self.raw, self.sfx, self.music, self.fonts, self.exports, self.work]

    def ensure_dirs(self) -> list[Path]:
        """Create any missing folders. Returns the ones that were created."""
        created = []
        for d in self.required_dirs():
            if not d.is_dir():
                d.mkdir(parents=True, exist_ok=True)
                created.append(d)
        return created


def load_config(
    env: Mapping[str, str] | None = None, ffmpeg_full_dirs: list[Path] = FFMPEG_FULL_DIRS
) -> Config:
    env = os.environ if env is None else env
    root = Path(env.get("SIMPLIFY_ROOT") or DEFAULT_ROOT).expanduser()
    model = env.get("SIMPLIFY_WHISPER_MODEL") or DEFAULT_WHISPER_MODEL
    if env.get("SIMPLIFY_FFMPEG_DIR"):
        ffmpeg_dir = Path(env["SIMPLIFY_FFMPEG_DIR"]).expanduser()
    else:
        ffmpeg_dir = next((d for d in ffmpeg_full_dirs if (d / "ffmpeg").is_file()), None)
    return Config(root=root, whisper_model=model, ffmpeg_dir=ffmpeg_dir)
