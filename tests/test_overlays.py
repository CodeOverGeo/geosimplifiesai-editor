import json
import struct
import subprocess
from pathlib import Path

import pytest
from conftest import CONFIG, needs_ffmpeg

from simplify import cli, overlays
from simplify.captions import measurer_for
from simplify.doctor import SYSTEM_FONT_DIRS, Status, check_chromium
from simplify.plan_check import check_plan
from simplify.style_test import plan_path

FONT_DIRS = [CONFIG.fonts, *SYSTEM_FONT_DIRS]


def _fonts_ok():
    try:
        overlays.font_css(FONT_DIRS)
        return True
    except FileNotFoundError:
        return False


needs_browser = pytest.mark.skipif(
    check_chromium().status is not Status.OK or not _fonts_ok(), reason="Playwright Chromium or brand fonts missing"
)

PIECES = [
    {"src_in": 1.0, "src_out": 3.0, "cut_in": 0.0, "cut_out": 2.0},
    {"src_in": 10.0, "src_out": 14.0, "cut_in": 2.0, "cut_out": 6.0},
]


def png_size(path: Path) -> tuple[int, int, int]:
    data = path.read_bytes()[16:26]
    w, h, _, color_type = struct.unpack(">IIBB", data)
    return w, h, color_type  # color type 6 = RGBA


def test_jobs_map_times_and_reveals_onto_the_cut():
    plan = {"overlays": [{
        "template": "blueprint-steps", "start": 2.0, "end": 12.0, "fullscreen": True,
        "props": {"goal": "g", "steps": ["a"]},
        "reveals": [{"item": "goal", "at": 2.5}, {"item": "step-1", "at": 11.0}],
    }]}
    [job] = overlays.jobs_for(plan, PIECES)
    assert job.cut_start == 1.0
    assert job.frames == 90  # source 2.0-12.0 is cut 1.0-4.0 at 30 fps
    assert job.state["reveals"] == {"goal": 0.5, "step-1": 2.0}
    assert job.state["box"] == {"x": 0, "y": 0, "w": 1080, "h": 1920}


def test_every_template_defines_render_frame():
    tdir = overlays.templates_dir()
    for name in ("card", "blueprint-steps", "signoff"):
        html = (tdir / f"{name}.html").read_text()
        assert "window.renderFrame" in html and 'src="runtime.js"' in html


def test_font_css_reports_missing_fonts(tmp_path):
    with pytest.raises(FileNotFoundError, match="Fraunces"):
        overlays.font_css([tmp_path])


def test_style_test_plan_is_valid():
    plan = json.loads(plan_path().read_text())
    issues, _ = check_plan(plan, measure=measurer_for(CONFIG))
    assert [i for i in issues if i.level == "error"] == []


@needs_browser
def test_render_frames_are_transparent_cached_and_pruned(tmp_path):
    plan = {"overlays": [{"template": "card", "start": 1.0, "end": 1.1, "box": {"x": 90, "y": 170, "w": 860, "h": 260},
                          "props": {"label": "// AI AGENT", "text": "An intern"}}]}
    jobs = overlays.jobs_for(plan, PIECES)
    (tmp_path / "stale").mkdir()
    [folder] = overlays.render_frames(jobs, tmp_path, 0.25, FONT_DIRS)
    frames = sorted(folder.glob("*.png"))
    assert len(frames) == jobs[0].frames == 3
    assert png_size(frames[0]) == (270, 480, 6)
    assert not (tmp_path / "stale").exists()
    before = frames[0].stat().st_mtime_ns
    overlays.render_frames(jobs, tmp_path, 0.25, FONT_DIRS)  # cached: nothing re-rendered
    assert frames[0].stat().st_mtime_ns == before


@needs_ffmpeg
@needs_browser
def test_fullscreen_overlay_replaces_the_picture(clip, tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "Tools").mkdir(parents=True)
    (root / "Tools" / "Fonts").symlink_to(CONFIG.fonts)
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"
    (work / "silences.json").write_text(json.dumps({"silences": []}))
    plan = {"version": 1, "take_id": "IMG_0001", "keep": [{"in": 0.0, "out": 1.9}], "captions": [],
            "overlays": [{"template": "blueprint-steps", "start": 1.0, "end": 1.8, "fullscreen": True,
                          "props": {"goal": "Goal", "steps": ["One"]}}]}
    (work / "plan.json").write_text(json.dumps(plan))
    assert cli.main(["render", "IMG_0001", "--proxy"]) == 0

    def corner(t):  # mean colour of the top-left 40x40 block
        raw = subprocess.run(
            [CONFIG.ffmpeg, "-v", "error", "-ss", str(t), "-i", str(work / "render_proxy.mp4"), "-frames:v", "1",
             "-vf", "crop=40:40:0:0,scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True,
        ).stdout
        return tuple(raw)
    for t in (1.05, 1.3, 1.5):  # the whole overlay, not just its first frames
        r, g, b = corner(t)
        assert b > r and b > g and 25 < b < 60, t  # Dark Blueprint navy, not the test pattern
    assert corner(0.4) != corner(1.3)
    # Every frame is RGBA, even fully opaque ones (a format switch makes ffmpeg drop frames).
    folder = next((work / "overlays" / "proxy").iterdir())
    assert {png_size(f)[2] for f in folder.glob("*.png")} == {6}


@needs_ffmpeg
@needs_browser
def test_style_test_renders(tmp_path, monkeypatch, capsys):
    (tmp_path / "Tools").mkdir()
    (tmp_path / "Tools" / "Fonts").symlink_to(CONFIG.fonts)
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    assert cli.main(["style-test", "--proxy"]) == 0
    out = tmp_path / "Work" / "style-test" / "style_test_proxy.mp4"
    dur = subprocess.run([CONFIG.ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                         capture_output=True, text=True, check=True).stdout
    assert float(dur) == pytest.approx(10.0, abs=0.1)
