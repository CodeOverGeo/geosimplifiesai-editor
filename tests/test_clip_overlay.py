import copy
import json
import subprocess
from pathlib import Path

import pytest
from conftest import CONFIG, needs_ffmpeg

from simplify import cli
from simplify.plan_check import check_plan, load_and_check
from simplify.render import Clip, finish_command

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "IMG_6157"
PLAN = json.loads((FIXTURE / "plan.json").read_text())
CLIP = {"template": "clip", "start": 39.81, "end": 49.67, "fullscreen": True, "props": {"file": "clips/analogy.mp4"}}


def with_clip(clip):
    plan = copy.deepcopy(PLAN)
    plan["overlays"][1] = clip  # replace the blueprint with a clip
    return plan


def test_schema_accepts_a_full_screen_clip():
    issues, _ = check_plan(with_clip(CLIP))
    assert [i for i in issues if i.level == "error"] == []


def test_schema_requires_full_screen_and_a_file():
    errors, _ = check_plan(with_clip({**CLIP, "fullscreen": False, "box": {"x": 0, "y": 0, "w": 100, "h": 100}}))
    assert any(i.where.startswith("overlays[1]") for i in errors if i.level == "error")
    no_file = {k: v for k, v in CLIP.items() if k != "props"}
    errors, _ = check_plan(with_clip(no_file))
    assert any("props" in i.message for i in errors if i.level == "error")


def test_plan_check_finds_missing_or_outside_files(tmp_path):
    work = tmp_path / "T"
    work.mkdir()
    (work / "plan.json").write_text(json.dumps(with_clip(CLIP)))
    issues, _ = load_and_check(work)
    assert any(i.where == "overlays[1].props.file" and "not found" in i.message for i in issues)
    (work / "clips").mkdir()
    (work / "clips" / "analogy.mp4").write_bytes(b"")
    issues, _ = load_and_check(work)
    assert not any(i.where == "overlays[1].props.file" for i in issues)
    (work / "plan.json").write_text(json.dumps(with_clip({**CLIP, "props": {"file": "../elsewhere.mp4"}})))
    issues, _ = load_and_check(work)
    assert any("inside the take's folder" in i.message for i in issues)


def test_finish_pass_fills_holds_and_cuts_a_clip(tmp_path):
    ovs = [(tmp_path / "card", 1.0), Clip(tmp_path / "a.mp4", 19.74, 7.3)]
    cmd = finish_command(CONFIG, tmp_path / "cut.mov", "proxy", tmp_path / "o.mp4", None, ovs)
    assert str(tmp_path / "a.mp4") in cmd and str(tmp_path / "card" / "%05d.png") in cmd
    graph = cmd[cmd.index("-filter_complex") + 1]
    clip_chain = graph.split(";")[2]
    assert clip_chain.startswith("[2:v]") and "crop=540:960" in clip_chain
    assert "tpad=stop_mode=clone:stop_duration=7.3000" in clip_chain and "trim=duration=7.3000" in clip_chain
    assert "setpts=PTS-STARTPTS+19.7400/TB" in clip_chain
    assert graph.index("[ov0]") < graph.index("[ov1]")  # plan order


@needs_ffmpeg
def test_render_plays_a_short_clip_full_screen_and_holds_its_last_frame(clip, tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"
    (work / "silences.json").write_text(json.dumps({"silences": []}))
    (work / "clips").mkdir()
    # A 0.5 s red clip, landscape and the wrong size on purpose: it must fill 540x960.
    subprocess.run([CONFIG.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=640x360:r=25:d=0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(work / "clips" / "red.mp4")], check=True)
    plan = {"version": 1, "take_id": "IMG_0001", "keep": [{"in": 0.0, "out": 1.9}], "captions": [],
            "overlays": [{"template": "clip", "start": 0.6, "end": 1.6, "fullscreen": True,
                          "props": {"file": "clips/red.mp4"}}]}
    (work / "plan.json").write_text(json.dumps(plan))
    assert cli.main(["render", "IMG_0001", "--proxy"]) == 0

    def pixel(t, x, y):
        raw = subprocess.run([CONFIG.ffmpeg, "-v", "error", "-ss", str(t), "-i", str(work / "render_proxy.mp4"),
                              "-frames:v", "1", "-vf", f"crop=8:8:{x}:{y},scale=1:1", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        return tuple(raw)

    def red(p):
        return p[0] > 180 and p[1] < 70 and p[2] < 70

    for t in (0.75, 1.0, 1.45):  # inside the span; 1.45 is after the 0.5 s clip ran out (held)
        assert red(pixel(t, 10, 10)) and red(pixel(t, 520, 940)), t  # fills the frame, corner to corner
    assert not red(pixel(1.75, 10, 10))  # gone after the overlay ends
    assert not red(pixel(0.3, 10, 10))
