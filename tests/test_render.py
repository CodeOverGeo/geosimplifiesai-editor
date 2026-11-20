import json
import subprocess

import pytest
from conftest import CONFIG, needs_ffmpeg

from simplify import cli
from simplify.render import FADE, cut_command, finish_command, visible_captions
from simplify.timeline import build_pieces, to_cut

KEEPS = [{"in": 1.9, "out": 10.0}, {"in": 20.0, "out": 25.0}]
SILENCES = [{"start": 4.0, "end": 6.0}, {"start": 12.0, "end": 19.9}]


def test_pieces_split_keeps_around_trimmed_pauses():
    pieces = build_pieces(KEEPS, SILENCES, 0.25)
    spans = [(p["src_in"], p["src_out"]) for p in pieces]
    # 4.0-6.0 pause inside keep 1 keeps 0.125 s each side; the 12-19.9 pause is between keeps.
    assert spans == [(1.9, pytest.approx(4.1333, abs=1e-3)), (pytest.approx(5.8667, abs=1e-3), 10.0), (20.0, 25.0)]
    assert pieces[0]["cut_in"] == 0.0
    for a, b in zip(pieces, pieces[1:]):
        assert b["cut_in"] == pytest.approx(a["cut_out"])


def test_piece_edges_on_frame_grid():
    for p in build_pieces(KEEPS, SILENCES, 0.25, fps=30):
        for t in (p["src_in"], p["src_out"], p["cut_in"], p["cut_out"]):
            assert abs(t * 30 - round(t * 30)) < 0.005  # stored to 4 decimals


def test_to_cut_maps_source_times():
    pieces = build_pieces(KEEPS, SILENCES, 0.25)
    assert to_cut(1.9, pieces) == 0.0
    assert to_cut(3.0, pieces) == pytest.approx(1.1)
    assert to_cut(5.0, pieces) == pieces[1]["cut_in"]  # removed middle of a pause -> join
    assert to_cut(15.0, pieces) == pieces[2]["cut_in"]  # cut material -> next join
    assert to_cut(0.5, pieces) == 0.0
    assert to_cut(99, pieces) == pieces[-1]["cut_out"]


def test_cut_pass_seeks_each_piece_and_fades_every_edge(tmp_path):
    pieces = build_pieces(KEEPS, SILENCES, 0.25)
    cmd = cut_command(CONFIG, tmp_path / "src.MOV", tmp_path / "a.wav", pieces, (540, 960), "proxy", tmp_path / "c.mov")
    assert cmd.count("-ss") == len(pieces)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.count(f"afade=t=in:d={FADE}") == len(pieces)
    assert f"concat=n={len(pieces)}:v=1:a=1" in graph
    assert "crop=540:960" in graph
    assert "pcm_s24le" in cmd  # audio stays uncompressed until the finish pass
    assert "overlay" not in graph


def test_finish_pass_stacks_overlays_then_captions(tmp_path):
    ovs = [(tmp_path / "a", 1.31), (tmp_path / "b", 19.74)]
    cmd = finish_command(CONFIG, tmp_path / "cut.mov", "proxy", tmp_path / "o.mp4", ("T/captions.ass", ".fonts"), ovs)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.index("setpts=PTS-STARTPTS+1.3100/TB") < graph.index("setpts=PTS-STARTPTS+19.7400/TB")
    assert graph.count("overlay=eof_action=pass") == 2
    assert graph.index("overlay") < graph.index("subtitles=filename=T/captions.ass")
    assert str(tmp_path / "a" / "%05d.png") in cmd
    assert "bt709" in cmd and "aac" in cmd


def test_hide_captions_drops_overlapping_captions():
    plan = {
        "captions": [{"start": 1, "end": 2, "text": "a b c"}, {"start": 5, "end": 6, "text": "d e f"}],
        "overlays": [{"template": "signoff", "start": 4.5, "end": 7, "hide_captions": True},
                     {"template": "card", "start": 0, "end": 3}],
    }
    assert [c["text"] for c in visible_captions(plan)] == ["a b c"]


@needs_ffmpeg
def test_render_proxy_end_to_end(clip, tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"
    (work / "silences.json").write_text(json.dumps({"silences": [{"start": 0.3, "end": 0.7}]}))
    plan = {"version": 1, "take_id": "IMG_0001", "keep": [{"in": 0.1, "out": 0.9}, {"in": 1.2, "out": 1.9}], "captions": []}
    (work / "plan.json").write_text(json.dumps(plan))

    assert cli.main(["render", "IMG_0001", "--proxy"]) == 0
    timemap = json.loads((work / "timemap.json").read_text())
    out = subprocess.run(
        [CONFIG.ffprobe, "-v", "error", "-show_entries", "stream=codec_type,width,height,duration",
         "-of", "json", str(work / "render_proxy.mp4")], capture_output=True, text=True, check=True,
    ).stdout
    streams = {s["codec_type"]: s for s in json.loads(out)["streams"]}
    assert (streams["video"]["width"], streams["video"]["height"]) == (540, 960)
    assert float(streams["video"]["duration"]) == pytest.approx(timemap["duration"], abs=1 / 30)
    assert float(streams["audio"]["duration"]) == pytest.approx(timemap["duration"], abs=0.03)
    assert len(timemap["pieces"]) == 3  # the 0.3-0.7 pause inside keep 1 is shortened
    assert "rendered" in capsys.readouterr().out


def test_render_refuses_a_broken_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    work = tmp_path / "Work" / "T"
    work.mkdir(parents=True)
    for name in ("probe.json", "ch1_48k.wav"):
        (work / name).write_text("{}")
    (work / "silences.json").write_text(json.dumps({"silences": []}))
    (work / "plan.json").write_text(json.dumps({"version": 1, "take_id": "T", "keep": [{"in": 2, "out": 1}], "captions": []}))
    assert cli.main(["render", "T", "--proxy"]) == 1
    assert "keep[0]" in capsys.readouterr().err
