"""`simplify draft-plan <take-id>`: a first plan.json drafted from the transcript.

The draft does the mechanical part of a plan so Claude reviews instead of writing
from scratch:
- restarts: Geo restarts the whole sentence on a stumble, so a line whose first
  words repeat a recent line marks the earlier attempt (and everything between) as cut
- keep spans around what's left, padded so joins leave about the pause target
- captions: 3 to 5 word chunks, broken at punctuation and pauses where possible,
  measured with the caption font to fit 2 lines
- framing: the face, found in a few frames, sets the zoom center and the room left
  for an upper-third card
- a hit on the hook, the music bed if there's exactly one, flags from the audio report

Judgment stays with Claude: highlights, overlays, the rest of the sound cues,
fact-check flags, spelling fixes in captions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simplify.config import Config
from simplify.media import MediaError

LEAD, TAIL = 0.12, 0.22  # s padding before a kept run's first word and after its last
LINE_GAP = 0.4  # s; a pause this long between words starts a new line
RESTART_WINDOW = 20.0  # s; how far back a restart can repeat a line
RESTART_WORDS = 3  # first words that must match
CAPTION_MIN, CAPTION_MAX, CAPTION_IDEAL = 3, 5, 4
BREAK_PAUSE = 0.25  # s; a gap this long is a natural caption break
FACE_SAMPLES = 5
CARD_TOP, CARD_X, CARD_W, CARD_H, CARD_MIN_H = 170, 90, 860, 260, 180
FACE_MARGIN = 20  # px between a card and the face


def norm(word: str) -> str:
    w = re.sub(r"[^a-z0-9']", "", word.lower())
    return w[:-1] if len(w) > 3 and w.endswith("s") else w  # agent/agents count as the same


@dataclass
class Line:
    words: list[dict]

    @property
    def start(self) -> float:
        return self.words[0]["start"]

    @property
    def end(self) -> float:
        return self.words[-1]["end"]

    @property
    def text(self) -> str:
        return " ".join(w["word"] for w in self.words)

    def key(self) -> tuple[str, ...]:
        return tuple(norm(w["word"]) for w in self.words[:RESTART_WORDS])


def flat_words(transcript: dict) -> list[dict]:
    return [w for seg in transcript["segments"] for w in seg["words"]]


def split_lines(words: list[dict]) -> list[Line]:
    """Lines end at sentence punctuation or at a pause of LINE_GAP or more."""
    lines, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        ends_sentence = w["word"].rstrip("\"')").endswith((".", "?", "!"))
        paused = nxt is not None and nxt["start"] - w["end"] >= LINE_GAP
        if nxt is None or ends_sentence or paused:
            lines.append(Line(cur))
            cur = []
    return lines


def find_restarts(lines: list[Line]) -> list[dict]:
    """Each restart: the earlier attempt's first line through the line before the retake.

    After a retake, earlier lines are forgotten, so a line that legitimately repeats an
    opening ("First, it checks...") inside the retake isn't mistaken for another restart.
    """
    restarts, history = [], []
    for i, line in enumerate(lines):
        key = line.key()
        if len(line.words) >= RESTART_WORDS:
            for j in reversed(history):
                if lines[j].key() == key and line.start - lines[j].start <= RESTART_WINDOW:
                    restarts.append({"from": j, "to": i, "cut_start": lines[j].start, "cut_end": line.start,
                                     "dropped": " / ".join(lines[k].text for k in range(j, i)), "kept": line.text})
                    history = []
                    break
        history.append(i)
    return restarts


def keep_spans(words: list[dict], removed: set[int], duration: float) -> list[dict]:
    runs, cur = [], []
    for i, _ in enumerate(words):
        if i in removed:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(i)
    if cur:
        runs.append(cur)
    spans = []
    for run in runs:
        first, last = words[run[0]], words[run[-1]]
        lo = words[run[0] - 1]["end"] + 0.02 if run[0] > 0 else 0.0
        hi = words[run[-1] + 1]["start"] - 0.02 if run[-1] + 1 < len(words) else duration
        spans.append({"in": round(max(lo, first["start"] - LEAD), 2), "out": round(min(hi, last["end"] + TAIL), 2),
                      "word_range": (run[0], run[-1])})
    return spans


# A caption shouldn't end on a word that needs the next one ("an / intern", "a / goal").
WEAK_END = {"a", "an", "the", "to", "of", "and", "or", "but", "your", "my", "our", "their", "his", "her",
            "its", "with", "for", "in", "on", "at", "into", "from", "that", "this", "so", "if", "as", "than"}


def _weak_end(word: str) -> bool:
    return re.sub(r"[^a-z']", "", word.lower()) in WEAK_END and not word.rstrip("\"')").endswith((",", ".", "?", "!"))


def _break_ok(words: list[dict], i: int) -> bool:
    """A natural place to end a caption after words[i]."""
    w = words[i]
    if w["word"].rstrip("\"')").endswith((",", ".", "?", "!", ";", ":")):
        return True
    return i + 1 < len(words) and words[i + 1]["start"] - w["end"] >= BREAK_PAUSE


def chunk_phrase(words: list[dict], fits) -> list[list[dict]]:
    """Split one phrase (>= 3 words) into 3-5 word chunks: prefer natural breaks and
    4-word chunks, never more than 2 measured lines."""
    n = len(words)
    best: list[tuple[float, list[int]] | None] = [None] * (n + 1)
    best[0] = (0.0, [])
    for j in range(1, n + 1):
        for size in range(CAPTION_MIN, CAPTION_MAX + 1):
            i = j - size
            if i < 0 or best[i] is None:
                continue
            text = " ".join(w["word"] for w in words[i:j])
            if not fits(text):
                continue
            cost = (best[i][0] + abs(size - CAPTION_IDEAL) * 0.5
                    + (0 if j == n or _break_ok(words, j - 1) else 2)
                    + (3 if j < n and _weak_end(words[j - 1]["word"]) else 0))
            if best[j] is None or cost < best[j][0]:
                best[j] = (cost, best[i][1] + [j])
    if best[n] is None:  # nothing fits 2 lines: fall back to 3-word chunks (plan-check will flag)
        cuts = list(range(3, n, 3))
        if n - (cuts[-1] if cuts else 0) < CAPTION_MIN and cuts:
            cuts.pop()
        ends = cuts + [n]
    else:
        ends = best[n][1]
    out, start = [], 0
    for e in ends:
        out.append(words[start:e])
        start = e
    return out


def draft_captions(words: list[dict], runs: list[tuple[int, int]], fits) -> list[dict]:
    """Captions per kept run: phrases end at sentence punctuation; short phrases join the next."""
    captions = []
    for a, b in runs:
        phrases, cur = [], []
        for i in range(a, b + 1):
            cur.append(words[i])
            if words[i]["word"].rstrip("\"')").endswith((".", "?", "!")) and len(cur) >= CAPTION_MIN:
                phrases.append(cur)
                cur = []
        if cur:
            if len(cur) < CAPTION_MIN and phrases:
                phrases[-1] += cur
            else:
                phrases.append(cur)
        for ph in phrases:
            if len(ph) < CAPTION_MIN:  # a whole run under 3 words: keep it as one caption
                chunks = [ph]
            else:
                chunks = chunk_phrase(ph, fits)
            for ch in chunks:
                captions.append({"start": ch[0]["start"], "end": ch[-1]["end"],
                                 "text": " ".join(w["word"] for w in ch)})
    return captions


# ---- framing -----------------------------------------------------------------

def detect_face(config: Config, source: Path, times: list[float]) -> dict | None:
    """Median face box over a few frames, in 1080x1920 output pixels, or None."""
    import cv2

    from simplify.color import grab_frame

    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    found: list[list[tuple[int, int, int, int]]] = []
    for t in times:
        try:
            frame = (grab_frame(config, source, t, (540, 960)) * 255).astype(np.uint8)
        except MediaError:
            continue
        faces = casc.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), 1.1, 6, minSize=(60, 60))
        found.append([(int(x) * 2, int(y) * 2, int(w) * 2, int(h) * 2) for x, y, w, h in faces])
    box = consistent_face(found)
    if box is None:
        return None
    x, y, w, h, frames = box
    return {"x": x, "y": y, "w": w, "h": h, "frames": frames}


def consistent_face(found: list[list[tuple[int, int, int, int]]]) -> tuple[int, int, int, int, int] | None:
    """The face that shows up in the most frames, as a median box.

    The detector sometimes adds a bigger, looser box around the head (or a face in a
    poster), so "largest" is wrong; the real face is the one that keeps reappearing.
    Ties go to the smaller box (the face itself, not the head around it).
    """
    boxes = [b for frame in found for b in frame]
    if not boxes:
        return None

    def center(b):
        return b[0] + b[2] / 2, b[1] + b[3] / 2

    clusters: list[list[tuple[int, int, int, int]]] = []
    for b in boxes:
        cx, cy = center(b)
        for cl in clusters:
            ref = cl[0]
            rx, ry = center(ref)
            if abs(cx - rx) < ref[2] * 0.2 and abs(cy - ry) < ref[3] * 0.2 and 0.75 < b[2] / ref[2] < 1.33:
                cl.append(b)
                break
        else:
            clusters.append([b])
    best = max(clusters, key=lambda cl: (len(cl), -np.median([b[2] for b in cl])))
    x, y, w, h = (round(float(np.median([b[k] for b in best]))) for k in range(4))
    return x, y, w, h, len(best)


def card_box(face: dict | None) -> tuple[dict, str]:
    """The upper-third card box that clears the face, and a note on how it was chosen."""
    if face is None:
        return {"x": CARD_X, "y": CARD_TOP, "w": CARD_W, "h": CARD_H}, "no face found; default box"
    room = face["y"] - FACE_MARGIN - CARD_TOP
    if room >= CARD_H:
        return {"x": CARD_X, "y": CARD_TOP, "w": CARD_W, "h": CARD_H}, "clears the face"
    if room >= CARD_MIN_H:
        return {"x": CARD_X, "y": CARD_TOP, "w": CARD_W, "h": int(room)}, f"shortened to {int(room)} px to clear the face"
    return ({"x": CARD_X, "y": CARD_TOP, "w": CARD_W, "h": CARD_MIN_H},
            f"only {max(0, int(room))} px above the face: the card will cover part of it; use fewer cards or reframe")


# ---- the draft ---------------------------------------------------------------

def draft_plan(config: Config, take_id: str, force: bool = False, detect: bool = True) -> dict:
    from simplify.captions import layout, measurer_for
    from simplify.plan_check import DEFAULT_PAUSE, load_and_check
    from simplify.timeline import cut_duration

    work = config.work / take_id
    plan_path = work / "plan.json"
    if plan_path.exists() and not force:
        raise MediaError(f"{plan_path} exists; pass --force to replace it")
    for need in ("transcript.json", "silences.json", "probe.json"):
        if not (work / need).is_file():
            raise MediaError(f"{need} missing in {work}; run ingest and transcribe first")
    transcript = json.loads((work / "transcript.json").read_text())
    silences = json.loads((work / "silences.json").read_text())["silences"]
    probe = json.loads((work / "probe.json").read_text())
    report = json.loads((work / "audio_report.json").read_text()) if (work / "audio_report.json").is_file() else {}
    duration = probe["duration"]

    words = flat_words(transcript)
    if not words:
        raise MediaError("the transcript has no words")
    lines = split_lines(words)
    restarts = find_restarts(lines)
    index = {id(w): i for i, w in enumerate(words)}
    removed: set[int] = set()
    for r in restarts:
        for k in range(r["from"], r["to"]):
            removed |= {index[id(w)] for w in lines[k].words}
    spans = keep_spans(words, removed, duration)

    measure = measurer_for(config)
    fits = (lambda text: len(layout(text, measure)) <= 2) if measure else (lambda text: len(text) <= 44)
    captions = draft_captions(words, [s["word_range"] for s in spans], fits)

    face, framing_note = None, "face detection skipped"
    if detect:
        from simplify.render import source_for

        kept_mid = [((s["in"] + s["out"]) / 2) for s in spans]
        times = (kept_mid * FACE_SAMPLES)[:FACE_SAMPLES] if len(kept_mid) < FACE_SAMPLES else kept_mid[:FACE_SAMPLES]
        try:
            face = detect_face(config, source_for(config, probe, take_id), sorted(set(round(t, 2) for t in times)))
        except MediaError:
            face = None
    box, box_note = card_box(face)
    center = [0.5, 0.35]
    if face:
        center = [round((face["x"] + face["w"] / 2) / 1080, 3), round((face["y"] + face["h"] / 2) / 1920, 3)]
        framing_note = f"face found in {face['frames']} frame(s) at {center}"

    music_files = sorted(p.name for p in config.music.glob("*") if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".aif", ".aiff"})
    first_sentence = lines[0].text if lines else take_id
    flags = [{"type": "other", "at": r["cut_start"], "note": f"Restart cut: dropped \"{r['dropped']}\"; kept the retake \"{r['kept']}\"."}
             for r in restarts]
    for d in report.get("dropouts", []):
        flags.append({"type": "dropout", "at": d["start"], "note": f"Dropout {d['start']:.2f}-{d['end']:.2f} s: audio was lost here."})
    for c in report.get("clipped", []):
        if c.get("ch2_clean") is False:
            flags.append({"type": "audio", "at": c["start"], "note": "Both channels clip here; the safety track can't fix it."})

    plan = {
        "version": 1,
        "take_id": take_id,
        "title": first_sentence,
        "pause_target": DEFAULT_PAUSE,
        "zoom": {"amount": 1.12, "center": center},
        "keep": [{"in": s["in"], "out": s["out"]} for s in spans],
        "captions": captions,
        "overlays": [],
        "sfx": [{"at": captions[0]["start"], "sound": "hit", "gain_db": -12}] if captions else [],
        "music": {"youtube": True, "track": music_files[0] if len(music_files) == 1 else None, "gain_db": -24},
        "color": {"exposure": 0, "contrast": 1, "saturation": 1, "temperature": 0, "tint": 0, "white_card": None, "lut": None},
        "flags": flags,
    }
    length = cut_duration(plan["keep"], silences, DEFAULT_PAUSE)
    if length < 45 or length > 75:
        plan["flags"].insert(0, {"type": "length", "note": f"The draft cut is about {length:.0f} s; the target is 45 to 75 s."})
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")

    issues, summary = load_and_check(work, sfx_dir=config.sfx, measure=measure)
    md = draft_markdown(take_id, plan, restarts, lines, length, framing_note, box, box_note, music_files)
    (work / "plan.md").write_text(md)
    return {"plan": plan, "restarts": restarts, "issues": issues, "summary": summary, "length": length,
            "face": face, "card_box": box, "card_note": box_note, "framing_note": framing_note, "work": work}


def draft_markdown(take_id, plan, restarts, lines, length, framing_note, box, box_note, music_files) -> str:
    out = [
        f"# {take_id}: {plan['title']}",
        "",
        f"**Draft.** Cut about {length:.0f} s, {len(plan['keep'])} piece(s) kept, {len(restarts)} restart(s) removed, "
        f"pauses trimmed to {plan['pause_target']} s. Times below are positions in the original take.",
        "",
        "## Cuts",
        "",
        "| Removed | Why |",
        "|---|---|",
    ]
    out += [f"| {r['cut_start']:.1f} to {r['cut_end']:.1f} | Restart: dropped \"{r['dropped']}\"; kept the retake. |" for r in restarts] \
        or ["| (none) | No restarts found. |"]
    out += [
        "",
        "## Framing",
        "",
        f"- Zoom: punch-in {plan['zoom']['amount']} toward {plan['zoom']['center']} ({framing_note}).",
        f"- Upper-third card box: `{json.dumps(box)}` ({box_note}).",
        "",
        "## Still to do (Claude)",
        "",
        "- Check the cuts against the transcript; restarts the draft can't see (a reworded retake) need cutting by hand.",
        "- Fix caption spelling (its/it's, misheard words); add 1 or 2 highlights per chunk.",
        "- Add the card, the full-screen blueprint with reveals on Geo's words, and the sign-off (`hide_captions`).",
        "- Add the remaining sound cues: pop per card, whoosh in/out of full-screen, tick per step, ding on the takeaway.",
        f"- Music: {'`' + plan['music']['track'] + '`' if plan['music']['track'] else 'pick a track (' + str(len(music_files)) + ' in Tools/Music)'}.",
        "- Run `simplify color-match` for the session; add fact-check flags; rewrite this file as the summary for Geo.",
        "",
        "## Transcript lines",
        "",
    ]
    out += [f"- {l.start:6.2f}  {l.text}" for l in lines]
    return "\n".join(out) + "\n"
