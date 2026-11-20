"""`simplify plan-check <take-id>`: validate plan.json against the schema and the house rules."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator

from simplify.timeline import EPS, cut_duration, in_kept, trimmed_pauses

FRAME_W, FRAME_H = 1080, 1920
SAFE_RIGHT = FRAME_W * 0.9  # platform buttons sit in the right-edge 10%
SAFE_BOTTOM = FRAME_H * 0.8  # captions/username sit in the bottom 20%
CAPTION_WORDS = (3, 5)
CAPTION_MAX_LINES = 2
# Fallback only, when the caption font isn't available to measure real widths.
CAPTION_LINE_CHARS = 22
HOOK_MAX_LEAD = 0.25  # s of silence allowed before the first word
TARGET_LENGTH = (45.0, 75.0)
WORD_SNAP = 0.15  # s; how far a caption edge may sit from a word edge
DEFAULT_PAUSE = 0.35


@dataclass(frozen=True)
class Issue:
    level: str  # "error" or "warn"
    where: str
    message: str

    def line(self) -> str:
        return f"  {self.level:<5} {self.where:<16} {self.message}"


def schema_path() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent / "schemas" / "plan.schema.json",
                      here.parents[2] / "schemas" / "plan.schema.json"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("plan.schema.json not found")


def _where(path) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or "plan"


def schema_issues(plan: dict) -> list[Issue]:
    validator = Draft202012Validator(json.loads(schema_path().read_text()))
    issues = []
    for e in sorted(validator.iter_errors(plan), key=lambda e: list(map(str, e.absolute_path))):
        msg = e.message
        if e.validator == "required" and "'box'" in msg:
            msg += " (or set \"fullscreen\": true)"
        issues.append(Issue("error", _where(e.absolute_path), msg))
    return issues


def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower())


def wrap(text: str, width: int = CAPTION_LINE_CHARS) -> list[str]:
    """Character-count estimate; plan-check uses captions.layout when the font is available."""
    lines: list[str] = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def check_plan(
    plan: dict,
    transcript: dict | None = None,
    silences: list[dict] | None = None,
    duration: float | None = None,
    sfx_dir: Path | None = None,
    measure=None,
) -> tuple[list[Issue], dict]:
    """Returns (issues, summary). Schema errors stop the other checks.

    `measure` is a captions.Measurer; with it, caption line counts are exactly what
    render burns in. Without it they're a character-count estimate (and a warning).
    """
    issues = schema_issues(plan)
    if issues:
        return issues, {}
    words = [w for s in transcript["segments"] for w in s["words"]] if transcript else []
    if duration is None and transcript:
        duration = transcript.get("duration")
    keeps = plan["keep"]
    E = lambda where, msg: issues.append(Issue("error", where, msg))  # noqa: E731
    W = lambda where, msg: issues.append(Issue("warn", where, msg))  # noqa: E731

    # Keep segments
    prev_out = None
    for i, k in enumerate(keeps):
        where = f"keep[{i}]"
        if k["out"] <= k["in"]:
            E(where, f"out {k['out']} is not after in {k['in']}")
        if prev_out is not None and k["in"] < prev_out - EPS:
            E(where, f"starts at {k['in']}, before the previous keep ends ({prev_out}); keep spans must be in order")
        if duration is not None and k["out"] > duration + EPS:
            E(where, f"out {k['out']} is past the end of the take ({duration})")
        for edge in ("in", "out"):
            t = k[edge]
            for w in words:
                if w["start"] + 0.03 < t < w["end"] - 0.03:
                    W(f"{where}.{edge}", f"{t} cuts into '{w['word']}' ({w['start']}-{w['end']})")
        prev_out = k["out"]

    # Hook: the cut starts on the first word
    if words:
        k0 = keeps[0]
        first = next((w for w in words if w["end"] > k0["in"] + EPS), None)
        if first and first["start"] - k0["in"] > HOOK_MAX_LEAD:
            E("keep[0].in", f"cut opens on {first['start'] - k0['in']:.2f} s of silence before "
                            f"'{first['word']}'; start within {HOOK_MAX_LEAD} s of the first word")

    def near_word(t: float, edge: str) -> dict | None:
        best = min(words, key=lambda w: abs(w[edge] - t), default=None)
        return best if best and abs(best[edge] - t) <= WORD_SNAP else None

    # Captions
    lo, hi = CAPTION_WORDS
    prev_end = None
    if measure is not None:
        from simplify.captions import layout

        lines_of = lambda text: layout(text, measure)  # noqa: E731
    else:
        lines_of = wrap
        if plan["captions"]:
            W("captions", "caption font not available, so line counts are estimated from character counts")
    for i, c in enumerate(plan["captions"]):
        where = f"captions[{i}]"
        n = len(c["text"].split())
        if not lo <= n <= hi:
            E(where, f"{n} words ({lo} to {hi}): \"{c['text']}\"")
        lines = lines_of(c["text"])
        if len(lines) > CAPTION_MAX_LINES:
            E(where, f"wraps to {len(lines)} lines (max {CAPTION_MAX_LINES}): {' / '.join(lines)}")
        if c["end"] <= c["start"]:
            E(where, f"end {c['end']} is not after start {c['start']}")
        if prev_end is not None and c["start"] < prev_end - EPS:
            E(where, f"starts at {c['start']} while the previous caption runs until {prev_end}")
        for edge in ("start", "end"):
            if not in_kept(c[edge], keeps):
                E(f"{where}.{edge}", f"{c[edge]} is in cut material")
            elif words and not near_word(c[edge], edge):
                W(f"{where}.{edge}", f"{c[edge]} isn't on a word {edge}")
        text_words = {_norm(t) for t in c["text"].split()}
        for h in c.get("highlight", []):
            if _norm(h) not in text_words:
                E(f"{where}.highlight", f"'{h}' isn't in \"{c['text']}\"")
        prev_end = c["end"]

    # Overlays
    for i, o in enumerate(plan.get("overlays", [])):
        where = f"overlays[{i}]"
        if o["end"] <= o["start"]:
            E(where, f"end {o['end']} is not after start {o['start']}")
        for edge in ("start", "end"):
            if not in_kept(o[edge], keeps):
                E(f"{where}.{edge}", f"{o[edge]} is in cut material")
        if not o.get("fullscreen") and "box" in o:
            b = o["box"]
            if b["x"] + b["w"] > SAFE_RIGHT or b["y"] + b["h"] > SAFE_BOTTOM:
                E(f"{where}.box", f"reaches x={b['x'] + b['w']:.0f}, y={b['y'] + b['h']:.0f}; keep inside "
                                  f"x<={SAFE_RIGHT:.0f}, y<={SAFE_BOTTOM:.0f} (platform UI)")
        prev_at = None
        for j, r in enumerate(o.get("reveals", [])):
            rw = f"{where}.reveals[{j}]"
            if not o["start"] - EPS <= r["at"] <= o["end"] + EPS:
                E(rw, f"at {r['at']} is outside the overlay ({o['start']}-{o['end']})")
            if prev_at is not None and r["at"] < prev_at:
                E(rw, f"at {r['at']} is before the previous reveal ({prev_at})")
            if "word" in r and words:
                spoken = near_word(r["at"], "start")
                if not spoken or _norm(spoken["word"]) != _norm(r["word"]):
                    got = f"'{spoken['word']}'" if spoken else "no word"
                    W(rw, f"meant to land on '{r['word']}' but {r['at']} is on {got}")
            prev_at = r["at"]

    # Sound effects
    missing: dict[str, list[int]] = {}
    for i, s in enumerate(plan.get("sfx", [])):
        if not in_kept(s["at"], keeps):
            E(f"sfx[{i}]", f"at {s['at']} is in cut material")
        if sfx_dir is not None:
            name = s.get("file")
            found = (sfx_dir / name).is_file() if name else any(sfx_dir.glob(f"{s['sound']}*"))
            if not found:
                missing.setdefault(name or f"{s['sound']}*", []).append(i)
    for name, idx in missing.items():
        W("sfx", f"no {name} in Tools/SFX yet (used by {len(idx)} cue{'s' if len(idx) > 1 else ''})")

    # Cue points that fall in the removed middle of a long pause have no exact spot on the cut.
    pause = plan.get("pause_target", DEFAULT_PAUSE)
    if silences is not None:
        removed = trimmed_pauses(keeps, silences, pause)
        points = [(f"sfx[{i}]", s["at"]) for i, s in enumerate(plan.get("sfx", []))]
        points += [(f"overlays[{i}].reveals[{j}]", r["at"])
                   for i, o in enumerate(plan.get("overlays", [])) for j, r in enumerate(o.get("reveals", []))]
        for where, t in points:
            for a, b in removed:
                if a + EPS < t < b - EPS:
                    W(where, f"{t} is in a pause render shortens ({a:.2f}-{b:.2f} is removed); "
                             f"it will land at the join")

    # Color
    color = plan.get("color") or {}
    card = color.get("white_card")
    if card:
        if in_kept(card["at"], keeps):
            E("color.white_card.at", f"{card['at']} is in kept material; the white card must be cut")
        b = card["box"]
        if b["x"] + b["w"] > FRAME_W or b["y"] + b["h"] > FRAME_H:
            E("color.white_card.box", "is outside the 1080x1920 frame")
    if color.get("lut") and sfx_dir is not None and not (sfx_dir.parent / color["lut"]).is_file():
        W("color.lut", f"{color['lut']} not found in Tools/")

    # Length
    summary = {"keeps": len(keeps), "captions": len(plan["captions"]),
               "overlays": len(plan.get("overlays", [])), "sfx": len(plan.get("sfx", []))}
    if silences is not None:
        length = cut_duration(keeps, silences, pause)
        summary["cut_seconds"] = round(length, 1)
        if not TARGET_LENGTH[0] <= length <= TARGET_LENGTH[1]:
            W("length", f"cut is about {length:.1f} s; target is {TARGET_LENGTH[0]:.0f} to {TARGET_LENGTH[1]:.0f} s")
    else:
        W("length", "no silences.json, so the cut length after pause trimming is unknown")
    return issues, summary


def load_and_check(work: Path, sfx_dir: Path | None = None, measure=None) -> tuple[list[Issue], dict]:
    plan_file = work / "plan.json"
    if not plan_file.is_file():
        return [Issue("error", "plan", f"{plan_file} not found")], {}
    try:
        plan = json.loads(plan_file.read_text())
    except json.JSONDecodeError as e:
        return [Issue("error", "plan", f"not valid JSON: line {e.lineno}, column {e.colno}: {e.msg}")], {}

    def opt(name: str):
        f = work / name
        return json.loads(f.read_text()) if f.is_file() else None

    transcript, silences, probe = opt("transcript.json"), opt("silences.json"), opt("probe.json")
    issues, summary = check_plan(
        plan,
        transcript=transcript,
        silences=silences["silences"] if silences else None,
        duration=probe["duration"] if probe else None,
        sfx_dir=sfx_dir,
        measure=measure,
    )
    if summary:  # empty when the schema failed: props may not even be shaped right
        issues += clip_file_issues(plan, work)
    return issues, summary


def clip_file_issues(plan: dict, work: Path) -> list[Issue]:
    """Clip overlays point at files in the take's folder (usually clips/<name>.mp4)."""
    out = []
    for i, o in enumerate(plan.get("overlays", [])):
        if o.get("template") != "clip":
            continue
        rel = (o.get("props") or {}).get("file", "")
        path = (work / rel).resolve()
        if work.resolve() not in path.parents:
            out.append(Issue("error", f"overlays[{i}].props.file", f"{rel} must be inside the take's folder"))
        elif not path.is_file():
            out.append(Issue("error", f"overlays[{i}].props.file", f"{rel} not found in {work}"))
    return out
