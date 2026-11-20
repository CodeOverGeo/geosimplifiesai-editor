import json
import subprocess

import pytest
from conftest import CONFIG, needs_ffmpeg

from simplify import cli
from simplify.export import Check, check_file, qa_markdown, top_level_atoms


@needs_ffmpeg
def test_faststart_atoms(tmp_path):
    for name, flags in (("fast.mp4", ["-movflags", "+faststart"]), ("slow.mp4", [])):
        subprocess.run([CONFIG.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:d=1", "-c:v", "libx264",
                        *flags, str(tmp_path / name)], check=True)
    fast, slow = top_level_atoms(tmp_path / "fast.mp4"), top_level_atoms(tmp_path / "slow.mp4")
    assert fast.index("moov") < fast.index("mdat")
    assert slow.index("moov") > slow.index("mdat")


@needs_ffmpeg
def test_check_file_fails_wrong_format(tmp_path):
    out = tmp_path / "small.mp4"
    subprocess.run([CONFIG.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=720x1280:r=25:d=1",
                    "-f", "lavfi", "-i", "sine=d=1", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(out)], check=True)
    checks, _ = check_file(CONFIG, out, "x")
    fmt = next(c for c in checks if c.name == "x: format")
    assert fmt.status == "FAIL" and "width 720" in fmt.detail and "r_frame_rate 25/1" in fmt.detail
    assert next(c for c in checks if c.name == "x: faststart").status == "FAIL"


def test_qa_markdown_lists_checks_and_flags():
    md = qa_markdown(
        "T", {"title": "Test", "flags": [{"type": "fact-check", "at": 6.66, "note": "Check this."}]},
        [Check("loudness", "pass", "-14.2 LUFS"), Check("length", "warn", "40 s")],
        {"nomusic": {"duration": 40.2, "lufs": -14.2, "true_peak": -1.9}}, "T_contact.jpg",
    )
    assert "**Ready:** 0 failure(s), 1 warning(s)" in md
    assert "| warn | length | 40 s |" in md
    assert "- **fact-check** at 6.7 s: Check this." in md
    assert "![contact sheet](T_contact.jpg)" in md


@needs_ffmpeg
def test_export_end_to_end(clip, tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    (root / "Tools").mkdir(parents=True)
    (root / "Tools" / "Fonts").symlink_to(CONFIG.fonts)
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"
    (work / "silences.json").write_text(json.dumps({"silences": []}))
    plan = {"version": 1, "take_id": "IMG_0001", "keep": [{"in": 0.0, "out": 1.9}], "captions": [],
            "flags": [{"type": "other", "note": "A note for Geo."}]}
    (work / "plan.json").write_text(json.dumps(plan))

    assert cli.main(["export", "IMG_0001"]) == 0  # warnings (length, no music) don't fail it
    out = capsys.readouterr().out
    exports = root / "Exports"
    for name in ("IMG_0001_nomusic.mp4", "IMG_0001_yt.mp4", "IMG_0001_qa.md", "IMG_0001_contact.jpg", "IMG_0001_assets.json"):
        assert (exports / name).is_file(), name
    report = (exports / "IMG_0001_qa.md").read_text()
    assert "0 failure(s)" in report and "| pass | yt: format |" in report and "A note for Geo." in report
    assert "QA: 0 failure(s)" in out
    for name in ("IMG_0001_nomusic.mp4", "IMG_0001_yt.mp4"):
        probe = json.loads(subprocess.run([CONFIG.ffprobe, "-v", "error", "-show_entries", "stream=codec_type,duration",
                                           "-of", "json", str(exports / name)], capture_output=True, text=True).stdout)
        d = {s["codec_type"]: float(s["duration"]) for s in probe["streams"]}
        assert d["video"] == pytest.approx(1.9, abs=1 / 30) and d["audio"] == pytest.approx(d["video"], abs=0.05)
