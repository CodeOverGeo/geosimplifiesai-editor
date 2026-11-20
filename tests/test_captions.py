import json
import subprocess
from pathlib import Path

import pytest
from conftest import CONFIG, needs_ffmpeg

from simplify import captions, cli
from simplify.plan_check import check_plan
from simplify.timeline import build_pieces

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "IMG_6157"
PLAN = json.loads((FIXTURE / "plan.json").read_text())
MEASURE = captions.measurer_for(CONFIG)
needs_font = pytest.mark.skipif(MEASURE is None, reason="Fraunces not installed")


class FixedWidth:
    """Stand-in measurer: every character is 40 px."""
    ass_size = 100

    def width(self, text):
        return 40 * len(text)


PIECES = [
    {"src_in": 1.0, "src_out": 3.0, "cut_in": 0.0, "cut_out": 2.0},
    {"src_in": 10.0, "src_out": 12.0, "cut_in": 2.0, "cut_out": 4.0},
]


def test_layout_one_line_when_it_fits():
    assert captions.layout("Say you want", FixedWidth(), max_width=600) == ["Say you want"]


def test_layout_balances_two_lines():
    # 31 chars = 1240 px; the most even split under 800 px.
    assert captions.layout("First, it checks your calendar,", FixedWidth(), max_width=800) == [
        "First, it checks", "your calendar,",
    ]


def test_layout_overflows_to_three_lines_when_it_must():
    assert len(captions.layout("aaaaaaaaaa bbbbbbbbbb cccccccccc", FixedWidth(), max_width=440)) == 3


def test_cue_times_map_hold_and_bridge():
    caps = [
        {"start": 1.0, "end": 1.5, "text": "a b c"},  # next starts 0.2 s later: bridged
        {"start": 1.7, "end": 2.0, "text": "d e f"},  # next is after a cut: short hold
        {"start": 10.5, "end": 11.0, "text": "g h i"},
    ]
    t = captions.cue_times(caps, PIECES)
    assert t[0] == (0.0, pytest.approx(0.7))
    assert t[1] == (pytest.approx(0.7), pytest.approx(1.0 + captions.HOLD))
    assert t[2][0] == pytest.approx(2.5)


def test_ass_has_style_highlight_and_breaks():
    caps = [{"start": 1.0, "end": 2.0, "text": "an intern with a checklist.", "highlight": ["intern"]}]
    ass = captions.build_ass(caps, PIECES, FixedWidth())
    assert f"Style: Caption,{captions.FAMILY},100," in ass
    assert "PlayResX: 1080" in ass and "WrapStyle: 2" in ass
    line = [l for l in ass.splitlines() if l.startswith("Dialogue:")][0]
    assert line.startswith("Dialogue: 0,0:00:00.00,0:00:01.12,Caption")
    assert f"{{\\1c{captions.ORANGE}&}}intern{{\\1c{captions.WHITE}&}}" in line
    assert "\\N" in line  # 27 chars * 40 px doesn't fit one line


def test_ass_escapes_override_braces():
    caps = [{"start": 1.0, "end": 2.0, "text": "a {b} c"}]
    assert "a (b) c" in captions.build_ass(caps, PIECES, FixedWidth())


def test_ass_time_format():
    assert captions._ass_time(3723.456) == "1:02:03.46"


@needs_font
def test_caption_font_is_a_static_instance():
    from fontTools.ttLib import TTFont

    font = TTFont(str(MEASURE.font_path))
    assert "fvar" not in font
    assert font["name"].getDebugName(1) == captions.FAMILY


@needs_font
def test_fixture_captions_fit_two_measured_lines():
    issues, _ = check_plan(PLAN, measure=MEASURE)
    assert [i for i in issues if i.level == "error"] == []
    assert not any(i.where == "captions" for i in issues)  # measured, not estimated
    widest = max(MEASURE.width(l) for c in PLAN["captions"] for l in captions.layout(c["text"], MEASURE))
    assert widest <= captions.MAX_WIDTH


@needs_font
def test_measured_check_rejects_a_caption_that_needs_three_lines():
    plan = json.loads(json.dumps(PLAN))
    plan["captions"][0]["text"] = "Incomprehensibilities overwhelmingly characteristically"
    issues, _ = check_plan(plan, measure=MEASURE)
    assert any(i.where == "captions[0]" and "wraps to" in i.message for i in issues)


@needs_font
def test_caption_box_stays_in_safe_zone():
    assert captions.MARGIN_L + captions.MAX_WIDTH <= 1080 * 0.9
    assert captions.BOTTOM_Y <= 1920 * 0.8


@needs_ffmpeg
@needs_font
def test_render_burns_captions(clip, tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "Tools").mkdir(parents=True)
    (root / "Tools" / "Fonts").symlink_to(CONFIG.fonts)
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"
    (work / "silences.json").write_text(json.dumps({"silences": []}))
    plan = {"version": 1, "take_id": "IMG_0001", "keep": [{"in": 0.0, "out": 1.9}],
            "captions": [{"start": 0.2, "end": 1.5, "text": "What's an AI agent?", "highlight": ["agent?"]}]}
    (work / "plan.json").write_text(json.dumps(plan))

    assert cli.main(["render", "IMG_0001", "--proxy"]) == 0
    assert "agent?" in (work / "captions.ass").read_text()
    assert not (work / "captions.srt").exists()  # burned in only; no second set for platforms
    # Pixels in the caption band differ from a render without captions.
    def band(path):
        return subprocess.run(
            [CONFIG.ffmpeg, "-v", "error", "-ss", "0.8", "-i", str(path), "-frames:v", "1",
             "-vf", "crop=540:120:0:620", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True, check=True,
        ).stdout
    with_caps = band(work / "render_proxy.mp4")
    plan["captions"] = []
    (work / "plan.json").write_text(json.dumps(plan))
    assert cli.main(["render", "IMG_0001", "--proxy"]) == 0
    assert band(work / "render_proxy.mp4") != with_caps
    assert not (work / "captions.ass").exists()


def test_pieces_fixture_maps_first_caption_to_start():
    pieces = build_pieces(PLAN["keep"], json.loads((FIXTURE / "silences.json").read_text())["silences"], 0.25)
    first = captions.cue_times(PLAN["captions"][:1], pieces)[0]
    assert first[0] == pytest.approx(PLAN["captions"][0]["start"] - PLAN["keep"][0]["in"], abs=0.04)
