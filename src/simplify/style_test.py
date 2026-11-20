"""`simplify style-test`: render templates/style-test/plan.json over stand-in footage.

Uses the same overlay, caption and finish code as a real render, so it shows exactly
the look a real edit gets.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from simplify import captions, overlays
from simplify.config import Config
from simplify.media import MediaError
from simplify.render import CUT_ENCODE, FPS, RATE, SIZES, _run, finish_command, visible_captions

SLATE = "0x475569"


def plan_path() -> Path:
    return overlays.templates_dir() / "style-test" / "plan.json"


def render_style_test(config: Config, footage: Path | None, proxy: bool) -> dict:
    plan = json.loads(plan_path().read_text())
    duration = plan["keep"][0]["out"] - plan["keep"][0]["in"]
    pieces = [{"src_in": 0.0, "src_out": duration, "cut_in": 0.0, "cut_out": duration}]
    quality = "proxy" if proxy else "full"
    w, h = SIZES[quality]
    work = config.work / "style-test"
    work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    base = work / f"base_{quality}.mov"
    if footage is not None:
        if not footage.is_file():
            raise MediaError(f"{footage} not found")
        video = ["-loop", "1", "-framerate", str(FPS), "-t", f"{duration}", "-i", str(footage)]
    else:
        video = ["-f", "lavfi", "-i", f"color=c={SLATE}:s={w}x{h}:r={FPS}:d={duration}"]
    _run([
        config.ffmpeg, "-v", "error", "-y", *video,
        "-f", "lavfi", "-t", f"{duration}", "-i", f"anullsrc=r={RATE}:cl=mono",
        "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,format=yuv420p",
        "-map", "0:v", "-map", "1:a", *CUT_ENCODE[quality], "-r", str(FPS), "-c:a", "pcm_s24le",
        "-shortest", str(base),
    ], work, "style-test base")

    measure = captions.measurer_for(config)
    if measure is None:
        raise MediaError("Fraunces not found; run `simplify doctor`")
    (work / "captions.ass").write_text(captions.build_ass(visible_captions(plan), pieces, measure))

    from simplify.doctor import SYSTEM_FONT_DIRS

    jobs = overlays.jobs_for(plan, pieces)
    try:
        folders = overlays.render_frames(
            jobs, work / "overlays" / quality, w / overlays.FRAME_W, [config.fonts, *SYSTEM_FONT_DIRS]
        )
    except FileNotFoundError as e:
        raise MediaError(str(e)) from e

    out = work / ("style_test_proxy.mp4" if proxy else "style_test.mp4")
    subs = ("style-test/captions.ass", captions.FONT_CACHE)
    _run(finish_command(config, base, quality, out, subs, [(f, j.cut_start) for f, j in zip(folders, jobs)]),
         config.work, "style-test finish")
    return {"out": out, "seconds": time.monotonic() - started, "size": (w, h)}
