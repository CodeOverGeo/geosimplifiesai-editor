"""Audio checks for the DJI Mic Mini safety-track setup.

Channel 1 is the normal track, channel 2 the quieter backup. Render uses channel 1
and swaps in channel 2 (raised by `ch2_gain_db`) for any span where channel 1 clips.
A dropout is lost audio on the wireless link: flag it, never hide it.
"""

from __future__ import annotations

import numpy as np

CLIP_THRESHOLD = 0.98  # about -0.18 dBFS; AAC decode can overshoot, so not exactly 1.0
CLIP_MERGE_GAP = 0.05  # s; clipped samples closer than this form one span
CLIP_PAD = 0.02  # s added each side so the swap starts and ends before the distortion

WINDOW = 0.01  # s, for RMS measurements
DIGITAL_SILENCE_DB = -90.0  # room tone sits around -70; a dead link is far below that
DROPOUT_MIN = 0.03  # s
SPEECH_DB = -40.0  # a window this loud counts as speech
DROPOUT_CONTEXT = 0.3  # s; speech must be this close on both sides to count as mid-speech


def db(x: np.ndarray | float) -> np.ndarray | float:
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def window_rms_db(ch: np.ndarray, rate: int, window: float = WINDOW) -> np.ndarray:
    w = max(1, int(window * rate))
    n = len(ch) // w
    if n == 0:
        return np.array([db(np.sqrt(np.mean(ch.astype(np.float64) ** 2))) if len(ch) else -240.0])
    frames = ch[: n * w].astype(np.float64).reshape(n, w)
    return db(np.sqrt(np.mean(frames**2, axis=1)))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True values."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _span(start: float, end: float, **extra) -> dict:
    return {"start": round(start, 3), "end": round(end, 3), **extra}


def find_clipped_spans(
    ch: np.ndarray, rate: int, threshold: float = CLIP_THRESHOLD,
    merge_gap: float = CLIP_MERGE_GAP, pad: float = CLIP_PAD,
) -> list[tuple[float, float]]:
    idx = np.flatnonzero(np.abs(ch) >= threshold)
    if len(idx) == 0:
        return []
    duration = len(ch) / rate
    breaks = np.flatnonzero(np.diff(idx) > merge_gap * rate)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    spans = []
    for s, e in zip(starts, ends):
        a, b = max(0.0, s / rate - pad), min(duration, (e + 1) / rate + pad)
        if spans and a <= spans[-1][1]:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


def find_dropouts(
    ch: np.ndarray, rate: int, silent_db: float = DIGITAL_SILENCE_DB,
    min_len: float = DROPOUT_MIN, speech_db: float = SPEECH_DB, context: float = DROPOUT_CONTEXT,
) -> list[tuple[float, float]]:
    """Digital silence with speech on both sides. Pauses between lines have room tone, so they don't match."""
    rms = window_rms_db(ch, rate)
    ctx = int(round(context / WINDOW))
    out = []
    for s, e in _runs(rms < silent_db):
        if (e - s) * WINDOW < min_len:
            continue
        before, after = rms[max(0, s - ctx):s], rms[e:e + ctx]
        if len(before) and len(after) and before.max() > speech_db and after.max() > speech_db:
            out.append((s * WINDOW, e * WINDOW))
    return out


def channel_gain_db(ch1: np.ndarray, ch2: np.ndarray, rate: int) -> float | None:
    """How much to raise ch2 to match ch1, measured over speech where ch1 isn't clipping."""
    w = max(1, int(WINDOW * rate))
    n = min(len(ch1), len(ch2)) // w
    if n == 0:
        return None
    a = ch1[: n * w].astype(np.float64).reshape(n, w)
    b = ch2[: n * w].astype(np.float64).reshape(n, w)
    rms_a = np.sqrt(np.mean(a**2, axis=1))
    mask = (db(rms_a) > SPEECH_DB) & (np.abs(a).max(axis=1) < CLIP_THRESHOLD)
    if not mask.any():
        return None
    ea, eb = np.sum(a[mask] ** 2), np.sum(b[mask] ** 2)
    return round(float(10 * np.log10(ea / eb)), 2) if eb > 0 else None


SWAP_FADE = 0.01  # s crossfade into and out of the safety track


def repair_voice(
    ch1: np.ndarray, ch2: np.ndarray | None, rate: int, clipped: list[dict], ch2_gain_db: float | None,
) -> tuple[np.ndarray, int]:
    """Channel 1 with each clipped span replaced by channel 2 raised to ch1's level.

    Short crossfades at both edges hide the switch. Returns (voice, spans swapped).
    """
    voice = ch1.astype(np.float32).copy()
    if ch2 is None or not clipped:
        return voice, 0
    gain = np.float32(10 ** ((ch2_gain_db or 0.0) / 20))
    fade = max(1, int(SWAP_FADE * rate))
    swapped = 0
    for span in clipped:
        a, b = int(span["start"] * rate), min(len(voice), int(span["end"] * rate))
        if b <= a:
            continue
        mix = np.ones(b - a, dtype=np.float32)  # 1 = all ch2
        n = min(fade, (b - a) // 2)
        if n:
            ramp = np.linspace(0, 1, n, dtype=np.float32)
            mix[:n], mix[-n:] = ramp, ramp[::-1]
        voice[a:b] = ch1[a:b] * (1 - mix) + ch2[a:b] * gain * mix
        swapped += 1
    return voice, swapped


def analyze(samples: np.ndarray, rate: int) -> dict:
    """Build `audio_report.json` from decoded samples[n, channels]."""
    ch1 = samples[:, 0]
    ch2 = samples[:, 1] if samples.shape[1] > 1 else None
    report: dict = {
        "sample_rate": rate,
        "main_channel": 1,
        "safety_channel": 2 if ch2 is not None else None,
        "peak_dbfs": {
            f"ch{i + 1}": round(float(db(np.abs(samples[:, i]).max())), 2) if len(samples) else None
            for i in range(min(2, samples.shape[1]))
        },
        "ch2_gain_db": channel_gain_db(ch1, ch2, rate) if ch2 is not None else None,
    }

    clipped = []
    for a, b in find_clipped_spans(ch1, rate):
        extra = {}
        if ch2 is not None:
            seg = ch2[int(a * rate):int(b * rate)]
            extra["ch2_clean"] = bool(len(seg) and np.abs(seg).max() < CLIP_THRESHOLD)
        clipped.append(_span(a, b, **extra))
    report["clipped"] = clipped

    dropouts = []
    for a, b in find_dropouts(ch1, rate):
        extra = {}
        if ch2 is not None:
            seg = ch2[int(a * rate):int(b * rate)]
            extra["ch2_has_audio"] = bool(window_rms_db(seg, rate).max() > DIGITAL_SILENCE_DB)
        dropouts.append(_span(a, b, **extra))
    report["dropouts"] = dropouts

    flags = []
    for c in clipped:
        if c.get("ch2_clean") is False:
            flags.append(f"ch1 and ch2 both clip at {c['start']:.2f}-{c['end']:.2f}s")
    for d in dropouts:
        flags.append(f"dropout at {d['start']:.2f}-{d['end']:.2f}s (audio lost, check the take)")
    if ch2 is None:
        flags.append("no safety track; clipping can't be repaired")
    report["flags"] = flags
    return report
