"""`simplify doctor`: one line per check, with a fix for anything that fails."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from simplify.config import FIXTURE_NAME, Config

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".aif", ".aiff"}
FONT_EXTS = {".ttf", ".otf", ".ttc", ".woff", ".woff2"}
# Family name -> filename prefix (lowercased, spaces/dashes/underscores removed).
BRAND_FONTS = {"Fraunces": "fraunces", "Inter": "inter", "JetBrains Mono": "jetbrainsmono"}
SYSTEM_FONT_DIRS = [Path.home() / "Library" / "Fonts", Path("/Library/Fonts")]
WHISPER_BINARIES = ["whisper-cli", "whisper-cpp"]

Which = Callable[[str], str | None]


class Status(Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Result:
    name: str
    status: Status
    detail: str
    fix: str = ""

    def line(self) -> str:
        text = self.detail + (f". Fix: {self.fix}" if self.fix else "")
        return f"  {self.status.value:<5} {self.name:<20} {text}"


def check_folders(config: Config) -> Result:
    created = config.ensure_dirs()
    if created:
        names = ", ".join(str(d.relative_to(config.root)) for d in created)
        return Result("folders", Status.OK, f"created {names}")
    return Result("folders", Status.OK, "all present")


def check_ffmpeg(config: Config, which: Which = shutil.which) -> Result:
    fix = "brew install ffmpeg-full"
    paths = {name: which(name) for name in (config.ffmpeg, config.ffprobe)}
    missing = [Path(n).name for n, p in paths.items() if not p]
    if missing:
        return Result("ffmpeg", Status.FAIL, f"{' and '.join(missing)} not found", fix)
    ffmpeg = paths[config.ffmpeg]
    filters = _run([ffmpeg, "-hide_banner", "-filters"])
    if " subtitles " not in filters:
        return Result(
            "ffmpeg", Status.FAIL, f"{ffmpeg} has no libass, so captions can't be burned in", fix
        )
    version = _first_line([ffmpeg, "-hide_banner", "-version"]).split(" Copyright")[0]
    return Result("ffmpeg", Status.OK, f"{version.removeprefix('ffmpeg version ')} ({ffmpeg})")


def check_whisper(which: Which = shutil.which) -> Result:
    for name in WHISPER_BINARIES:
        if path := which(name):
            return Result("whisper.cpp", Status.OK, path)
    return Result("whisper.cpp", Status.FAIL, "whisper-cli not found", "brew install whisper-cpp")


def check_whisper_model(config: Config) -> Result:
    path = config.whisper_model_path
    if path.is_file() and path.stat().st_size > 1_000_000:
        return Result("whisper model", Status.OK, f"Tools/{config.whisper_model}")
    url = f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{config.whisper_model}"
    return Result(
        "whisper model", Status.FAIL, f"Tools/{config.whisper_model} missing",
        f'curl -L -o "{path}" {url}',
    )


def check_chromium() -> Result:
    fix = "uv run playwright install chromium"
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return Result("chromium", Status.FAIL, "playwright not installed", "uv sync")
    try:
        with sync_playwright() as p:
            exe = Path(p.chromium.executable_path)
    except Exception as e:  # driver failed to start
        return Result("chromium", Status.FAIL, f"playwright error: {e}".splitlines()[0], fix)
    if not exe.exists():
        return Result("chromium", Status.FAIL, "Playwright's Chromium is not installed", fix)
    build = next((part for part in exe.parts if part.startswith("chromium")), str(exe))
    return Result("chromium", Status.OK, build)


def find_font(prefix: str, dirs: Iterable[Path]) -> Path | None:
    for d in dirs:
        if not d.is_dir():
            continue
        for f in d.rglob("*"):
            if f.suffix.lower() in FONT_EXTS and _normalize(f.stem).startswith(prefix):
                return f
    return None


def check_fonts(config: Config, system_dirs: Iterable[Path] = SYSTEM_FONT_DIRS) -> list[Result]:
    dirs = [config.fonts, *system_dirs]
    results = []
    for family, prefix in BRAND_FONTS.items():
        found = find_font(prefix, dirs)
        if found:
            results.append(Result(f"font {family}", Status.OK, str(found)))
        else:
            slug = family.replace(" ", "+")
            results.append(Result(
                f"font {family}", Status.FAIL, "not found in Tools/Fonts or system fonts",
                f"download from https://fonts.google.com/specimen/{slug} and put the .ttf files in Tools/Fonts",
            ))
    return results


def check_sfx(config: Config) -> Result:
    files = [f for f in config.sfx.glob("*") if f.suffix.lower() in AUDIO_EXTS]
    if files:
        return Result("sfx", Status.OK, f"{len(files)} sounds in Tools/SFX")
    return Result(
        "sfx", Status.FAIL, "Tools/SFX has no sounds",
        "add commercially licensed whoosh, pop, tick, ding and hit sounds, and record each one's source and license in Tools/SFX/sources.json",
    )


def check_fixture(config: Config) -> Result:
    if (config.raw / FIXTURE_NAME).is_file():
        return Result("fixture", Status.OK, f"Raw/{FIXTURE_NAME}")
    stray = config.root / FIXTURE_NAME
    if stray.is_file():
        return Result(
            "fixture", Status.WARN, f"{FIXTURE_NAME} is in the root folder, not Raw/",
            f"move it into {config.raw}",
        )
    return Result(
        "fixture", Status.WARN, f"Raw/{FIXTURE_NAME} missing; later steps test against it",
        "copy the first test take into Raw/",
    )


def collect(config: Config) -> list[Result]:
    return [
        check_folders(config),
        check_ffmpeg(config),
        check_whisper(),
        check_whisper_model(config),
        check_chromium(),
        *check_fonts(config),
        check_sfx(config),
        check_fixture(config),
    ]


def run_doctor(config: Config) -> int:
    print(f"simplify doctor (SIMPLIFY_ROOT={config.root})")
    results = collect(config)
    for r in results:
        print(r.line())
    fails = sum(r.status is Status.FAIL for r in results)
    warns = sum(r.status is Status.WARN for r in results)
    if fails or warns:
        print(f"{fails} to fix, {warns} warning{'s' if warns != 1 else ''}.")
    else:
        print("All good.")
    return 1 if fails else 0


def _normalize(s: str) -> str:
    return s.lower().replace(" ", "").replace("-", "").replace("_", "")


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _first_line(cmd: list[str]) -> str:
    out = _run(cmd)
    return out.splitlines()[0] if out else ""
