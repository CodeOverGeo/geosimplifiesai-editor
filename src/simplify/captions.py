"""Branded captions: line layout and the ASS file render burns in.

Fraunces ships as a variable font whose default instance is Black weight at a 9 pt
optical size with the "wonky" glyphs on; libass would render exactly that. So the
caption face is a fixed instance generated from it (SemiBold, display optical size,
wonky off), cached in Work/.fonts. Line breaks are measured with that same file and
written into the ASS explicitly, so plan-check's line count is what gets rendered.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from simplify.timeline import to_cut

FRAME_W, FRAME_H = 1080, 1920
FAMILY = "Fraunces Caption"
AXES = {"wght": 600, "opsz": 72, "SOFT": 0, "WONK": 0}
# Glyph em size in px at 1080 wide. libass sizes a font by its Windows line height
# (usWinAscent + usWinDescent), not its em, so the ASS Fontsize is derived from this.
EM_PX = 76
# Text area: clear of the right-edge 10% (x > 972) with a little air, centred in what's left.
MARGIN_L, MARGIN_R = 90, FRAME_W - 942
MAX_WIDTH = FRAME_W - MARGIN_L - MARGIN_R
BOTTOM_Y = 1400  # baseline of the last line: chest level, above the bottom 20% (y > 1536)
MAX_LINES = 2
HOLD = 0.12  # s a caption may linger after its last word
BRIDGE = 0.35  # s; shorter gaps between chunks are closed so captions don't flicker
WHITE, ORANGE, NAVY = "&H00FFFFFF", "&H000C58EA", "&H002A170F"  # ASS is &HAABBGGRR
SOURCE_GLOB = "Fraunces[[]*.ttf"  # the upright variable font, not the italic


def caption_font(fonts_dir: Path, cache_dir: Path) -> Path:
    """Return the static caption font, building it from the variable Fraunces if needed."""
    from simplify.doctor import SYSTEM_FONT_DIRS

    sources = sorted(
        p for d in (fonts_dir, *SYSTEM_FONT_DIRS) if d.is_dir()
        for p in d.glob(SOURCE_GLOB) if "Italic" not in p.name
    )
    if not sources:
        raise FileNotFoundError(f"Fraunces variable font not found in {fonts_dir}; run `simplify doctor`")
    src = sources[0]
    out = cache_dir / "FrauncesCaption.ttf"
    if out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    font = instantiateVariableFont(TTFont(str(src)), AXES)
    name = font["name"]
    for nid in (16, 17, 21, 22, 25):
        name.removeNames(nameID=nid)
    for nid, value in {1: FAMILY, 2: "Regular", 4: f"{FAMILY} Regular", 6: "FrauncesCaption-Regular"}.items():
        name.setName(value, nid, 3, 1, 0x409)
        name.setName(value, nid, 1, 0, 0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    font.save(str(out))
    return out


@dataclass
class Measurer:
    font_path: Path
    em_px: float = EM_PX

    def __post_init__(self) -> None:
        from fontTools.ttLib import TTFont

        font = TTFont(str(self.font_path))
        upem = font["head"].unitsPerEm
        os2 = font["OS/2"]
        self._cmap = font.getBestCmap()
        self._hmtx = font["hmtx"]
        self._scale = self.em_px / upem
        self.ass_size = round(self.em_px * (os2.usWinAscent + os2.usWinDescent) / upem, 1)
        self._fallback = self._hmtx["space"][0] if "space" in self._hmtx.metrics else 500
        self._cache: dict[str, float] = {}

    def width(self, text: str) -> float:
        """Advance width in px. Kerning is ignored, which slightly overestimates (the safe side)."""
        if text not in self._cache:
            units = 0
            for ch in text:
                glyph = self._cmap.get(ord(ch))
                units += self._hmtx[glyph][0] if glyph else self._fallback
            self._cache[text] = units * self._scale
        return self._cache[text]


FONT_CACHE = ".fonts"  # in Work/


def measurer_for(config) -> Measurer | None:
    """The caption measurer for this machine, or None if Fraunces isn't installed."""
    try:
        return Measurer(caption_font(config.fonts, config.work / FONT_CACHE))
    except FileNotFoundError:
        return None


def layout(text: str, measure: Measurer, max_width: float = MAX_WIDTH) -> list[str]:
    """One line if it fits; otherwise the most balanced two-line split; else greedy (may exceed 2)."""
    words = text.split()
    if measure.width(text) <= max_width:
        return [text]
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        wa, wb = measure.width(a), measure.width(b)
        if wa <= max_width and wb <= max_width and (best is None or max(wa, wb) < best[0]):
            best = (max(wa, wb), [a, b])
    if best:
        return best[1]
    lines: list[str] = []
    for w in words:
        if lines and measure.width(lines[-1] + " " + w) <= max_width:
            lines[-1] += " " + w
        else:
            lines.append(w)
    return lines


def _norm(word: str) -> str:
    return "".join(ch for ch in word.lower() if ch.isalnum() or ch == "'")


def cue_times(captions: list[dict], pieces: list[dict]) -> list[tuple[float, float]]:
    """Cut-timeline (start, end) per caption: on at the first word, off after a short hold."""
    times = [(to_cut(c["start"], pieces), to_cut(c["end"], pieces)) for c in captions]
    out = []
    for i, (s, e) in enumerate(times):
        nxt = times[i + 1][0] if i + 1 < len(times) else None
        end = e + HOLD
        if nxt is not None:
            end = nxt if nxt - e <= BRIDGE else min(end, nxt)
        out.append((s, max(end, s + 0.1)))
    return out


def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _ass_line(line: str, highlight: set[str]) -> str:
    out = []
    for word in line.split(" "):
        w = _escape(word)
        out.append(f"{{\\1c{ORANGE}&}}{w}{{\\1c{WHITE}&}}" if _norm(word) in highlight else w)
    return " ".join(out)


def build_ass(captions: list[dict], pieces: list[dict], measure: Measurer) -> str:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {FRAME_W}
PlayResY: {FRAME_H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{FAMILY},{measure.ass_size},{WHITE},{WHITE},{NAVY},&H802A170F,0,0,0,0,100,100,0,0,1,5,3,2,{MARGIN_L},{MARGIN_R},{FRAME_H - BOTTOM_Y},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for c, (s, e) in zip(captions, cue_times(captions, pieces)):
        hl = {_norm(h) for h in c.get("highlight", [])}
        text = "\\N".join(_ass_line(line, hl) for line in layout(c["text"], measure))
        events.append(f"Dialogue: 0,{_ass_time(s)},{_ass_time(e)},Caption,,0,0,0,,{text}")
    return header + "\n".join(events) + "\n"


