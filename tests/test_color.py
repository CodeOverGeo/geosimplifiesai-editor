import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import CONFIG, needs_ffmpeg

from simplify import cli, color
from simplify.config import load_config
from simplify.media import MediaError
from simplify.plan_check import check_plan

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "IMG_6157"
PLAN = json.loads((FIXTURE / "plan.json").read_text())
GRID = np.stack(np.meshgrid(*[np.linspace(0, 1, 9)] * 3, indexing="ij"), -1).reshape(-1, 3)


def s(**kw):
    return {**color.DEFAULTS, **kw}


def test_defaults_are_an_exact_identity():
    assert np.allclose(color.transform(GRID, s()), GRID, atol=1e-9)
    assert color.is_identity(s())
    assert not color.is_identity(s(), card_gains=np.ones(3))


def test_white_balance_keeps_grey_luminance():
    for t, tint in ((1, 0), (-1, 0), (0, 1), (0.4, -0.7)):
        assert color.wb_gains(t, tint) @ color.LUMA == pytest.approx(1.0)


def test_temperature_and_tint_directions():
    grey = np.array([[0.5, 0.5, 0.5]])
    r, g, b = color.transform(grey, s(temperature=0.5))[0]
    assert r > g > b  # warmer
    r, g, b = color.transform(grey, s(tint=0.5))[0]
    assert g < r and g < b  # magenta


def test_exposure_doubles_linear_light():
    x = np.array([[0.4, 0.4, 0.4]])
    out = color.transform(x, s(exposure=1))[0, 0]
    assert out ** color.GAMMA == pytest.approx(2 * 0.4 ** color.GAMMA)


def test_saturation_and_contrast():
    px = np.array([[0.8, 0.4, 0.2]])
    grey = color.transform(px, s(saturation=0))[0]
    assert np.ptp(grey) < 1e-9
    assert color.transform(np.array([[0.5, 0.5, 0.5]]), s(contrast=1.3))[0, 0] == pytest.approx(0.5)


def test_cube_text_is_red_fastest():
    lines = color.cube_text(s(), size=2).splitlines()
    assert "LUT_3D_SIZE 2" in lines
    data = [tuple(map(float, l.split())) for l in lines if l[0].isdigit()]
    assert data[:3] == [(0, 0, 0), (1, 0, 0), (0, 1, 0)]


def test_white_card_gains_neutralise_the_card():
    frame = np.full((1920, 1080, 3), 0.3)
    frame[100:400, 100:500] = [0.92, 0.88, 0.78]  # warm card
    gains = color.card_gains_from(frame, {"x": 100, "y": 100, "w": 400, "h": 300})
    card = color.transform(np.array([[0.92, 0.88, 0.78]]), s(), gains)[0]
    assert np.ptp(card) < 0.01
    with pytest.raises(MediaError, match="too dark"):
        color.card_gains_from(np.zeros((1920, 1080, 3)), {"x": 0, "y": 0, "w": 10, "h": 10})


def test_suggest_cools_a_warm_take_and_matches_the_reference():
    ref = {"luma_median": 0.1, "contrast_std": 0.2, "saturation_mean": 0.3}
    warm = {**ref, "neutral_rgb": [1.07, 1.0, 0.85]}
    sug = color.suggest(warm, ref)
    assert sug["temperature"] < 0 and sug["exposure"] == 0 and sug["contrast"] == 1 and sug["saturation"] == 1
    dark = {**ref, "luma_median": 0.05, "neutral_rgb": [1, 1, 1]}
    assert color.suggest(dark, ref)["exposure"] == 1.0  # one stop under, clamped to 1
    assert color.suggest({**ref, "neutral_rgb": [1, 1, 1], "saturation_mean": 0.1}, ref)["saturation"] == 1.2


def test_plan_check_requires_the_white_card_to_be_cut():
    plan = copy.deepcopy(PLAN)
    plan["color"]["white_card"] = {"at": 10.0, "box": {"x": 100, "y": 100, "w": 400, "h": 300}}
    issues, _ = check_plan(plan)
    assert any(i.where == "color.white_card.at" and "must be cut" in i.message for i in issues)
    plan["color"]["white_card"] = {"at": 0.5, "box": {"x": 900, "y": 100, "w": 400, "h": 300}}
    issues, _ = check_plan(plan)
    assert not any(i.where == "color.white_card.at" for i in issues)
    assert any(i.where == "color.white_card.box" for i in issues)


@needs_ffmpeg
def test_identity_lut_round_trip_is_near_lossless(tmp_path):
    (tmp_path / "id.cube").write_text(color.cube_text(s()))

    # A BT.709 frame like the iPhone footage, softened so chroma is smooth as in camera
    # video (hard-edged synthetic colour blocks don't survive 4:2:0 -> RGB -> 4:2:0 on any path).
    subprocess.run([CONFIG.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=270x480:d=1", "-frames:v", "1",
                    "-vf", "gblur=sigma=4,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "rawvideo",
                    "-f", "nut", str(tmp_path / "src.nut")], check=True)

    def frame(extra):
        return np.frombuffer(subprocess.run(
            [CONFIG.ffmpeg, "-v", "error", "-i", "src.nut", "-frames:v", "1",
             "-vf", "null" + extra + ",format=yuv420p", "-f", "rawvideo", "-"], capture_output=True, check=True, cwd=tmp_path,
        ).stdout, np.uint8).astype(int)
    plain = frame("")
    rgb_trip = frame(f",{color.TO_RGB},{color.FROM_RGB}")
    with_lut = frame(f",{color.TO_RGB},lut3d=file=id.cube:interp=tetrahedral,{color.FROM_RGB}")
    assert np.abs(with_lut - rgb_trip).max() <= 1  # the identity LUT itself changes nothing
    assert np.abs(plain - with_lut).mean() < 0.2  # and the BT.709 round trip is near lossless


@needs_ffmpeg
def test_render_applies_plan_color(clip, tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"
    (work / "silences.json").write_text(json.dumps({"silences": []}))
    plan = {"version": 1, "take_id": "IMG_0001", "keep": [{"in": 0.0, "out": 1.9}], "captions": []}

    def render(col):
        (work / "plan.json").write_text(json.dumps({**plan, "color": col}))
        assert cli.main(["render", "IMG_0001", "--proxy"]) == 0
        raw = subprocess.run([CONFIG.ffmpeg, "-v", "error", "-ss", "1", "-i", str(work / "render_proxy.mp4"),
                              "-frames:v", "1", "-vf", "scale=in_color_matrix=bt709,format=rgb24", "-f", "rawvideo", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, 3).mean(0)

    plain = render({})
    assert not (work / "color.cube").exists()
    warm = render({"temperature": 1.0})
    assert (work / "color.cube").exists() and json.loads((work / "color.json").read_text())["applied"]
    assert warm[0] - warm[2] > plain[0] - plain[2] + 5  # red up, blue down


@needs_ffmpeg
def test_color_match_suggests_brightening_the_darker_take(clip, tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    dark = tmp_path / "IMG_0002.MOV"
    subprocess.run([CONFIG.ffmpeg, "-v", "error", "-i", str(clip), "-vf", "eq=brightness=-0.15", "-c:a", "copy", str(dark)], check=True)
    for f in (clip, dark):
        assert cli.main(["ingest", str(f)]) == 0
    assert cli.main(["color-match", "IMG_0001", "IMG_0002"]) == 0
    result = json.loads((root / "Work" / "color_match.json").read_text())["takes"]
    assert result["IMG_0002"]["suggested"]["exposure"] > result["IMG_0001"]["suggested"]["exposure"]
    assert "suggestions only" in capsys.readouterr().out
