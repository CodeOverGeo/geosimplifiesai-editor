"""`simplify transcribe <take-id>`: word-level transcript with whisper.cpp (Metal).

Word start times come from whisper.cpp's DTW token alignment, which lands within
about 100 ms of the spoken onset. Its plain token timestamps can be off by seconds
(on the fixture the first word was stamped 0.00 s; speech starts at 1.95 s), so they
are only a fallback. DTW needs flash attention off (`-nfa`).

A word ends where the next word starts, or where a detected silence begins if that
comes first, so words next to pauses (the cut points) end on the pause.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from simplify import audio
from simplify.config import Config
from simplify.media import MediaError
from simplify.silences import detect_silences

WHISPER_BINARIES = ["whisper-cli", "whisper-cpp"]
# DTW stamps land a little after the spoken onset (median about +50 ms on the fixture
# where the onset is clean), so starts are pulled earlier by this much.
DTW_LEAD = 0.05
MIN_WORD = 0.12  # s; shortest span given to a word pushed out of a silence
ONSET_WINDOW = 0.02  # s
ONSET_SEARCH = 0.4  # s; only refine a word that starts this soon after a pause
DTW_PRESETS = {
    "tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en",
    "large.v1", "large.v2", "large.v3", "large.v3.turbo",
}


def dtw_preset(model_file: str) -> str | None:
    """ggml-base.en.bin -> base.en; ggml-large-v3-turbo-q5_0.bin -> large.v3.turbo."""
    m = re.match(r"ggml-(.+?)(?:-q\d+_\d+)?\.bin$", model_file)
    if not m:
        return None
    name = m.group(1).replace("-", ".")
    return name if name in DTW_PRESETS else None


def whisper_binary() -> str:
    for name in WHISPER_BINARIES:
        if path := shutil.which(name):
            return path
    raise MediaError("whisper-cli not found; run `simplify doctor`")


def run_whisper(config: Config, wav: Path, out_stem: Path) -> tuple[dict, str | None]:
    model = config.whisper_model_path
    if not model.is_file():
        raise MediaError(f"model {model} missing; run `simplify doctor`")
    preset = dtw_preset(config.whisper_model)
    cmd = [whisper_binary(), "-m", str(model), "-f", str(wav), "-l", "en", "-ojf", "-np", "-sns",
           "-of", str(out_stem)]
    if preset:
        cmd += ["-dtw", preset, "-nfa"]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        tail = " / ".join(e.stderr.strip().splitlines()[-3:])
        raise MediaError(f"whisper-cli failed: {tail}") from e
    return json.loads(out_stem.with_suffix(".json").read_text()), preset


def _is_special(token: dict) -> bool:
    return token["text"].startswith("[_") or token["text"].startswith("<|")


def _token_time(token: dict, use_dtw: bool) -> float:
    if use_dtw and token.get("t_dtw", -1) >= 0:
        return max(0.0, token["t_dtw"] / 100 - DTW_LEAD)
    return token["offsets"]["from"] / 1000


def build_words(raw: dict, use_dtw: bool) -> list[list[dict]]:
    """Group whisper tokens into words, per segment. Times are starts only at this point."""
    segments = []
    for seg in raw["transcription"]:
        words: list[dict] = []
        for tok in seg.get("tokens", []):
            if _is_special(tok):
                continue
            text = tok["text"]
            if text.startswith(" ") or not words:
                words.append({"word": text.strip(), "start": _token_time(tok, use_dtw), "p": tok["p"]})
            else:  # continuation ("'s") or punctuation ("?") joins the previous word
                words[-1]["word"] += text
                words[-1]["p"] = min(words[-1]["p"], tok["p"])
        words = [w for w in words if w["word"]]
        if words:
            segments.append(words)
    return segments


def assign_ends(segments: list[list[dict]], silences: list[dict], duration: float) -> None:
    """End each word at the next word's start, or at a silence that begins in between.

    A start that lands inside a silence is moved to that silence's nearer edge: near
    the end it's the first word after the pause; near the start it's the last word
    before it, so it gets a short span ending where the pause begins.
    """
    flat = [w for seg in segments for w in seg]
    for w in flat:
        for s in silences:
            if s["start"] < w["start"] < s["end"]:
                if s["end"] - w["start"] <= w["start"] - s["start"]:
                    w["start"] = s["end"]
                else:
                    w["start"] = max(0.0, s["start"] - MIN_WORD)
                break
    prev = 0.0
    for w in flat:  # DTW times can wobble backwards by a frame; keep them ordered
        w["start"] = max(w["start"], prev)
        prev = w["start"]
    for i, w in enumerate(flat):
        nxt = flat[i + 1]["start"] if i + 1 < len(flat) else duration
        end = nxt
        for s in silences:
            if w["start"] < s["start"] < end:
                end = s["start"]
                break
        w["end"] = max(end, w["start"])


def _round(segments: list[list[dict]]) -> None:
    for w in (w for seg in segments for w in seg):
        w["start"] = round(w["start"], 2)
        w["end"] = round(max(w["end"], w["start"]), 2)
        w["p"] = round(w["p"], 3)


def read_wav(wav: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav)) as w:
        if w.getsampwidth() != 2:
            raise MediaError(f"{wav.name}: expected 16-bit PCM")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        return x.reshape(-1, w.getnchannels())[:, 0], w.getframerate()


def speech_threshold_db(x: np.ndarray, rate: int) -> float:
    """Loud enough to be a word, not a breath or lip noise: 12 dB under the take's loud speech."""
    rms = audio.window_rms_db(x, rate, ONSET_WINDOW)
    return float(np.clip(np.percentile(rms, 90) - 12, -45, -25))


def refine_onsets(
    segments: list[list[dict]], silences: list[dict], x: np.ndarray, rate: int
) -> None:
    """Start the first word after each pause where the audio first reaches speech level.

    DTW can be 100-200 ms late on the first word of a line, which is exactly where
    the cut goes. Searching forward from the pause's end finds the real onset; a
    breath or lip noise right after the pause stays under the threshold.
    """
    flat = [w for seg in segments for w in seg]
    thr = speech_threshold_db(x, rate)
    win = int(ONSET_WINDOW * rate)
    for s in silences:
        after = [w for w in flat if w["start"] >= s["end"] - 1e-6]
        if not after or after[0]["start"] - s["end"] > ONSET_SEARCH:
            continue
        w = after[0]
        t = s["end"]
        while t <= w["start"] + DTW_LEAD:
            seg = x[int(t * rate):int(t * rate) + win]
            if len(seg) and audio.db(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) > thr:
                w["start"] = t
                break
            t += ONSET_WINDOW


def transcribe(config: Config, take_id: str) -> dict:
    work = config.work / take_id
    wav = work / "audio16k.wav"
    if not wav.is_file():
        raise MediaError(f"{wav} missing; run `simplify ingest` first")
    x, rate = read_wav(wav)
    duration = len(x) / rate

    silences = detect_silences(config, wav, duration)
    raw, preset = run_whisper(config, wav, work / "whisper_raw")
    segments = build_words(raw, use_dtw=preset is not None)
    assign_ends(segments, silences["silences"], duration)
    refine_onsets(segments, silences["silences"], x, rate)
    _round(segments)

    transcript = {
        "take_id": take_id,
        "model": config.whisper_model,
        "word_timing": f"dtw:{preset}" if preset else "token offsets (no DTW preset for this model; less accurate)",
        "duration": round(duration, 3),
        "segments": [
            {
                "id": i,
                "start": words[0]["start"],
                "end": words[-1]["end"],
                "text": " ".join(w["word"] for w in words),
                "words": words,
            }
            for i, words in enumerate(segments)
        ],
    }
    (work / "transcript.json").write_text(json.dumps(transcript, indent=2) + "\n")
    (work / "transcript.txt").write_text(transcript_text(transcript))
    (work / "silences.json").write_text(json.dumps(silences, indent=2) + "\n")
    return {"work": work, "transcript": transcript, "silences": silences}


def transcript_text(transcript: dict) -> str:
    return "".join(f"{s['start']:6.2f}-{s['end']:6.2f} {s['text']}\n" for s in transcript["segments"])
