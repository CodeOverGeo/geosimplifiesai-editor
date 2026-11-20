"""Overlay templates (templates/*.html) rendered to transparent PNG frames with Playwright.

Each template defines window.renderFrame({t, duration, props, reveals, box}) and is a
pure function of time, so a frame is the same every time it's rendered. Frames are
cached under Work/<take-id>/overlays/<hash>/, keyed by everything that affects them;
a re-render after a caption-only plan change reuses them.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from simplify.timeline import to_cut

FPS = 30
FRAME_W, FRAME_H = 1080, 1920
# Bump to invalidate cached frames when the way they're written changes.
# 2: every frame is RGBA (Chromium writes fully opaque screenshots as RGB, and a
#    format switch mid-sequence makes ffmpeg rebuild the graph and drop frames).
FRAME_FORMAT = 2
SHARED = ("base.css", "runtime.js")
# (CSS family, filename prefix as normalised by doctor, style)
FONT_FILES = [
    ("Fraunces", "fraunces", "normal"),
    ("Inter", "inter", "normal"),
    ("JetBrains Mono", "jetbrainsmono", "normal"),
]


def templates_dir() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent / "templates", here.parents[2] / "templates"):
        if (candidate / "base.css").is_file():
            return candidate
    raise FileNotFoundError("templates/ not found")


@dataclass
class Job:
    index: int
    template: str
    cut_start: float
    duration: float
    frames: int
    state: dict  # everything the template sees except t

    def key(self, scale: float, font_css: str) -> str:
        tdir = templates_dir()
        h = hashlib.sha256()
        for name in (f"{self.template}.html", *SHARED):
            h.update((tdir / name).read_bytes())
        h.update(json.dumps([self.state, self.frames, scale, font_css, FRAME_FORMAT], sort_keys=True).encode())
        return h.hexdigest()[:16]


def jobs_for(plan: dict, pieces: list[dict]) -> list[Job]:
    jobs = []
    for i, o in enumerate(plan.get("overlays", [])):
        if o["template"] == "clip":  # a video file, not an HTML template (render.clip_for)
            continue
        start, end = to_cut(o["start"], pieces), to_cut(o["end"], pieces)
        frames = max(1, round((end - start) * FPS))
        reveals = {r["item"]: round(to_cut(r["at"], pieces) - start, 4) for r in o.get("reveals", [])}
        state = {
            "duration": round(frames / FPS, 4),
            "props": o.get("props", {}),
            "reveals": reveals,
            "box": o.get("box", {"x": 0, "y": 0, "w": FRAME_W, "h": FRAME_H}),
        }
        jobs.append(Job(i, o["template"], round(start, 4), frames / FPS, frames, state))
    return jobs


def font_css(font_dirs: list[Path]) -> str:
    """@font-face rules for the brand fonts, pointing at the variable font files."""
    from simplify.doctor import FONT_EXTS, _normalize

    rules = []
    for family, prefix, _ in FONT_FILES:
        for d in font_dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.suffix.lower() not in FONT_EXTS or not _normalize(f.stem).startswith(prefix):
                    continue
                style = "italic" if "italic" in f.stem.lower() else "normal"
                rules.append(
                    f'@font-face {{ font-family: "{family}"; src: url("{f.as_uri()}"); '
                    f"font-weight: 100 900; font-style: {style}; }}"
                )
            if any(family in r for r in rules):
                break
    missing = [fam for fam, _, _ in FONT_FILES if not any(f'"{fam}"' in r for r in rules)]
    if missing:
        raise FileNotFoundError(f"fonts not found: {', '.join(missing)}; run `simplify doctor`")
    return "\n".join(rules)


def write_rgba(png: bytes, path: Path) -> None:
    """Save a screenshot as RGBA whatever Chromium chose, so a frame sequence never
    changes pixel format partway through."""
    import io

    from PIL import Image

    img = Image.open(io.BytesIO(png))
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    img.save(path, format="PNG", compress_level=1)


def render_frames(jobs: list[Job], out_root: Path, scale: float, font_dirs: list[Path]) -> list[Path]:
    """Render each job to out_root/<key>/00000.png...; returns the frame folders in job order."""
    css = font_css(font_dirs)
    out_root.mkdir(parents=True, exist_ok=True)
    folders = [out_root / job.key(scale, css) for job in jobs]
    todo = [(j, f) for j, f in zip(jobs, folders) if not (f / "done").is_file()]
    for stale in out_root.iterdir():  # drop frames no current overlay uses
        if stale.is_dir() and stale not in folders:
            shutil.rmtree(stale)
    if not todo:
        return folders

    from playwright.sync_api import sync_playwright

    tdir = templates_dir()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for job, folder in todo:
                if folder.exists():
                    shutil.rmtree(folder)
                folder.mkdir(parents=True)
                page = browser.new_page(viewport={"width": FRAME_W, "height": FRAME_H}, device_scale_factor=scale)
                page.goto((tdir / f"{job.template}.html").as_uri())
                page.add_style_tag(content=css)
                page.evaluate("""async () => {
                    await Promise.all([
                        document.fonts.load('600 64px "Fraunces"'),
                        document.fonts.load('600 32px "JetBrains Mono"'),
                        document.fonts.load('400 32px "Inter"'),
                    ]);
                    await document.fonts.ready;
                }""")
                for i in range(job.frames):
                    page.evaluate("s => window.renderFrame(s)", {**job.state, "t": i / FPS})
                    write_rgba(page.screenshot(omit_background=True), folder / f"{i:05d}.png")
                page.close()
                (folder / "done").write_text(json.dumps({"template": job.template, "frames": job.frames}))
        finally:
            browser.close()
    return folders
