import numpy as np
import pytest

from simplify import cli, transcribe
from simplify.silences import parse_silencedetect


def tok(text, t_dtw=-1, frm=0, p=0.9):
    return {"text": text, "t_dtw": t_dtw, "offsets": {"from": frm, "to": frm}, "p": p}


RAW = {"transcription": [
    {"tokens": [tok("[_BEG_]"), tok(" What", 204, 0), tok("'s", 216, 810, p=0.5),
                tok(" an", 224), tok(" AI", 242), tok(" agent", 282), tok("?", 328), tok("[_TT_166]")]},
    {"tokens": [tok(" Think", 356), tok(" of", 380)]},
    {"tokens": [tok("[_TT_1]")]},  # no words: dropped
]}


@pytest.mark.parametrize("name,preset", [
    ("ggml-base.en.bin", "base.en"),
    ("ggml-small.en.bin", "small.en"),
    ("ggml-large-v3-turbo.bin", "large.v3.turbo"),
    ("ggml-base.en-q5_1.bin", "base.en"),
    ("my-model.bin", None),
])
def test_dtw_preset(name, preset):
    assert transcribe.dtw_preset(name) == preset


def test_build_words_joins_pieces_and_skips_specials():
    segs = transcribe.build_words(RAW, use_dtw=True)
    assert [[w["word"] for w in s] for s in segs] == [["What's", "an", "AI", "agent?"], ["Think", "of"]]
    first = segs[0][0]
    assert first["start"] == pytest.approx(2.04 - transcribe.DTW_LEAD)
    assert first["p"] == 0.5  # lowest token probability in the word


def test_build_words_falls_back_to_offsets_without_dtw():
    segs = transcribe.build_words(RAW, use_dtw=False)
    assert segs[0][0]["start"] == 0.0


def words(*starts):
    return [[{"word": f"w{i}", "start": s, "p": 1.0} for i, s in enumerate(starts)]]


def test_word_ends_at_next_word_or_silence():
    segs = words(1.0, 1.5, 3.0)
    transcribe.assign_ends(segs, [{"start": 2.0, "end": 2.9}], duration=4.0)
    assert [(w["start"], w["end"]) for w in segs[0]] == [(1.0, 1.5), (1.5, 2.0), (3.0, 4.0)]


def test_start_inside_silence_moves_to_nearer_edge():
    segs = words(1.0, 2.8, 3.5)  # 2.8 is late in the 2.0-3.0 pause: first word after it
    transcribe.assign_ends(segs, [{"start": 2.0, "end": 3.0}], duration=4.0)
    assert segs[0][1]["start"] == 3.0
    segs = words(1.0, 2.1)  # 2.1 is early in the pause: last word before it
    transcribe.assign_ends(segs, [{"start": 2.0, "end": 3.0}], duration=4.0)
    assert segs[0][1]["start"] == pytest.approx(2.0 - transcribe.MIN_WORD)
    assert segs[0][1]["end"] == 2.0


def test_refine_onset_pulls_late_line_start_back_and_ignores_lip_noise():
    rate = 16_000
    t = np.arange(rate * 3) / rate
    x = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    x[: int(1.0 * rate)] = 0.0003  # pause until 1.0
    x[int(1.0 * rate):int(1.04 * rate)] = 0.003  # quiet lip noise 1.00-1.04
    x[int(1.04 * rate):int(1.2 * rate)] = 0.0003  # word really starts at 1.2
    segs = words(0.0, 1.38)  # DTW says 1.38: 180 ms late
    silences = [{"start": 0.3, "end": 1.0}]
    transcribe.refine_onsets(segs, silences, x, rate)
    assert segs[0][1]["start"] == pytest.approx(1.2, abs=0.021)


def test_parse_silencedetect_merges_touching_and_closes_trailing():
    stderr = "\n".join([
        "[silencedetect @ 0x1] silence_start: -0.01",
        "[silencedetect @ 0x1] silence_end: 1.977 | silence_duration: 1.98",
        "[silencedetect @ 0x1] silence_start: 13.959",
        "[silencedetect @ 0x1] silence_end: 14.594 | silence_duration: 0.63",
        "[silencedetect @ 0x1] silence_start: 14.594",
        "[silencedetect @ 0x1] silence_end: 15.544 | silence_duration: 0.95",
        "[silencedetect @ 0x1] silence_start: 71.003",
    ])
    spans = parse_silencedetect(stderr, duration=72.233)
    assert [(s["start"], s["end"]) for s in spans] == [(0.0, 1.977), (13.959, 15.544), (71.003, 72.233)]


def test_transcript_text_format():
    t = {"segments": [{"start": 1.99, "end": 2.98, "text": "What's an AI agent?"}]}
    assert transcribe.transcript_text(t) == "  1.99-  2.98 What's an AI agent?\n"


def test_transcribe_before_ingest_is_a_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    assert cli.main(["transcribe", "IMG_0001"]) == 1
    assert "run `simplify ingest` first" in capsys.readouterr().err
