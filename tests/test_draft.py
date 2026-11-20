import json
import shutil
from pathlib import Path

import pytest

from simplify import cli, draft
from simplify.config import load_config

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "IMG_6157"
TRANSCRIPT = json.loads((FIXTURE / "transcript.json").read_text())
REFERENCE = json.loads((FIXTURE / "plan.json").read_text())
WORDS = draft.flat_words(TRANSCRIPT)


def w(word, start, end=None):
    return {"word": word, "start": start, "end": end if end is not None else start + 0.2, "p": 1.0}


def line(text, start, step=0.25):
    return [w(t, start + i * step) for i, t in enumerate(text.split())]


def test_norm_treats_plurals_and_punctuation_alike():
    assert draft.norm("Agents") == draft.norm("agent,") == "agent"
    assert draft.norm("is") == "is"  # short words keep their s


def test_fixture_restarts_are_found():
    restarts = draft.find_restarts(draft.split_lines(WORDS))
    assert [(r["cut_start"], r["cut_end"]) for r in restarts] == [(27.3, 39.81), (53.72, 57.04)]
    assert restarts[0]["dropped"].startswith("Say you want to book a client meeting.")
    assert "checks the times" in restarts[0]["dropped"]


def test_restart_needs_matching_opening_inside_the_window():
    words = line("Then it emails the client.", 0) + line("Then it confirms the times.", 3)  # different 3rd word
    assert draft.find_restarts(draft.split_lines(words)) == []
    words = line("Say you want to book.", 0) + line("Say you want to book.", 30)  # 30 s apart: a callback, not a restart
    assert draft.find_restarts(draft.split_lines(words)) == []


def test_history_resets_after_a_restart():
    words = (line("Say you want this.", 0) + line("First it checks.", 2)
             + line("Say you want this.", 5) + line("First it checks.", 7))
    restarts = draft.find_restarts(draft.split_lines(words))
    assert len(restarts) == 1  # the second "First it checks" belongs to the retake


def test_keep_spans_pad_and_stay_clear_of_cut_words():
    words = [w("a", 1.0, 1.2), w("b", 1.3, 1.5), w("cut", 1.6, 1.8), w("c", 1.9, 2.1)]
    spans = draft.keep_spans(words, {2}, duration=3.0)
    assert [(s["in"], s["out"]) for s in spans] == [(0.88, 1.58), (1.82, 2.32)]


def test_chunks_are_3_to_5_words_and_prefer_natural_breaks():
    words = line("Then it uses tools you approve, like your calendar, your email, and your web browser", 0)
    chunks = draft.chunk_phrase(words, lambda text: True)
    assert all(3 <= len(c) <= 5 for c in chunks)
    assert sum(len(c) for c in chunks) == len(words)
    ends = [c[-1]["word"] for c in chunks[:-1]]
    assert not any(draft._weak_end(e) for e in ends)
    assert any(e.endswith(",") for e in ends)


def test_chunks_respect_the_two_line_limit():
    words = line("one two three four five six seven eight", 0)
    chunks = draft.chunk_phrase(words, lambda text: len(text.split()) <= 4)
    assert all(len(c) <= 4 for c in chunks)


def test_consistent_face_ignores_an_occasional_bigger_box():
    real = (316, 460, 464, 464)
    loose = (266, 236, 574, 574)
    found = [[loose, real], [real], [loose, (302, 458, 478, 478)]]
    x, y, w_, h, frames = draft.consistent_face(found)
    assert frames == 3 and abs(y - 460) < 10
    assert draft.consistent_face([[], []]) is None


def test_card_box_clears_the_face_or_says_why_not():
    box, note = draft.card_box({"x": 316, "y": 460, "w": 464, "h": 464})
    assert box["y"] + box["h"] <= 460 - draft.FACE_MARGIN and note == "clears the face"
    box, note = draft.card_box({"x": 316, "y": 390, "w": 464, "h": 464})
    assert box["h"] == 200 and "shortened" in note
    _, note = draft.card_box({"x": 316, "y": 250, "w": 464, "h": 464})
    assert "cover part of it" in note


@pytest.fixture
def root(tmp_path, monkeypatch):
    work = tmp_path / "Work" / "IMG_6157"
    work.mkdir(parents=True)
    for name in ("transcript.json", "silences.json", "probe.json", "audio_report.json"):
        shutil.copy(FIXTURE / name, work / name)
    real_fonts = load_config().fonts
    if real_fonts.is_dir():
        (tmp_path / "Tools").mkdir()
        (tmp_path / "Tools" / "Fonts").symlink_to(real_fonts)
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    return tmp_path


def test_draft_of_the_fixture_matches_the_reference(root, capsys):
    assert cli.main(["draft-plan", "IMG_6157", "--no-face"]) == 0
    plan = json.loads((root / "Work" / "IMG_6157" / "plan.json").read_text())
    assert len(plan["keep"]) == 3
    for d, r in zip(plan["keep"], REFERENCE["keep"]):
        assert d["in"] == pytest.approx(r["in"], abs=0.1) and d["out"] == pytest.approx(r["out"], abs=0.1)
    ref_starts = {round(c["start"], 2) for c in REFERENCE["captions"]}
    shared = sum(round(c["start"], 2) in ref_starts for c in plan["captions"])
    assert shared >= 0.75 * len(REFERENCE["captions"])
    assert plan["sfx"] == [{"at": plan["captions"][0]["start"], "sound": "hit", "gain_db": -12}]
    assert sum(f["type"] == "other" and "Restart cut" in f["note"] for f in plan["flags"]) == 2
    md = (root / "Work" / "IMG_6157" / "plan.md").read_text()
    assert "27.3 to 39.8" in md and "Still to do" in md
    assert "0 error(s)" in capsys.readouterr().out


def test_draft_refuses_to_overwrite_a_plan(root, capsys):
    (root / "Work" / "IMG_6157" / "plan.json").write_text("{}")
    assert cli.main(["draft-plan", "IMG_6157", "--no-face"]) == 1
    assert "--force" in capsys.readouterr().err
    assert cli.main(["draft-plan", "IMG_6157", "--no-face", "--force"]) == 0
