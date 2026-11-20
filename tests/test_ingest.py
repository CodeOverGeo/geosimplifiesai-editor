"""End to end: build a tiny iPhone-like clip (landscape pixels + -90 rotation flag,
stereo with ch2 6 dB under ch1), ingest it, check the files in Work/."""

import json
import shutil
import wave

import pytest
from conftest import needs_ffmpeg

from simplify import cli
from simplify.ingest import take_id_for

pytestmark = needs_ffmpeg


def test_ingest_writes_probe_report_and_wavs(clip, tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    before = clip.read_bytes()

    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"

    probe = json.loads((work / "probe.json").read_text())
    v = probe["video"]
    assert (v["display_width"], v["display_height"], v["rotation"]) == (180, 320, -90)
    assert v["orientation"] == "vertical"
    assert probe["duration"] == pytest.approx(2.0, abs=0.1)

    report = json.loads((work / "audio_report.json").read_text())
    assert report["ch2_gain_db"] == pytest.approx(6.02, abs=0.2)
    assert report["clipped"] == [] and report["dropouts"] == []

    with wave.open(str(work / "audio16k.wav")) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 16_000)
    for name in ("ch1_48k.wav", "ch2_48k.wav"):
        with wave.open(str(work / name)) as w:
            assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 48_000, 3)

    assert clip.read_bytes() == before, "source must never be modified"
    assert "ingested IMG_0001" in capsys.readouterr().out


def test_ingest_finds_bare_name_in_raw(clip, tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "Raw").mkdir(parents=True)
    shutil.copy(clip, root / "Raw" / clip.name)
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", clip.name]) == 0
    assert (root / "Work" / "IMG_0001" / "probe.json").is_file()


def test_missing_file_is_a_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    assert cli.main(["ingest", "nope.MOV"]) == 1
    assert "not found" in capsys.readouterr().err


def test_take_id_is_filesystem_safe(tmp_path):
    assert take_id_for(tmp_path / "IMG_6157.MOV") == "IMG_6157"
    assert take_id_for(tmp_path / "take 2 (final).mov") == "take_2_final"
