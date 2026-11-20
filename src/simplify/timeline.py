"""Source-time arithmetic shared by plan-check and render."""

from __future__ import annotations

EPS = 1e-6


def in_kept(t: float, keeps: list[dict]) -> bool:
    return any(k["in"] - EPS <= t <= k["out"] + EPS for k in keeps)


def trimmed_pauses(keeps: list[dict], silences: list[dict], pause_target: float) -> list[tuple[float, float]]:
    """Source spans that render removes: the part of each pause inside a keep beyond `pause_target`.

    The pause keeps half the target on each side, so speech never gets clipped.
    """
    out = []
    for k in keeps:
        for s in silences:
            a, b = max(s["start"], k["in"]), min(s["end"], k["out"])
            # A pause touching the keep's edge is lead-in or tail; the keep boundary already sets it.
            if b - a <= pause_target or a <= k["in"] + EPS or b >= k["out"] - EPS:
                continue
            half = pause_target / 2
            out.append((a + half, b - half))
    return sorted(out)


def cut_duration(keeps: list[dict], silences: list[dict], pause_target: float) -> float:
    total = sum(k["out"] - k["in"] for k in keeps)
    return total - sum(b - a for a, b in trimmed_pauses(keeps, silences, pause_target))


def _snap(t: float, fps: float) -> float:
    return round(t * fps) / fps


def build_pieces(
    keeps: list[dict], silences: list[dict], pause_target: float, fps: float = 30.0
) -> list[dict]:
    """Source spans that make up the cut, in order, with where each lands on the cut.

    Each keep is split around the pause portions render removes. Edges snap to the
    frame grid so video and audio pieces have identical lengths and never drift.
    """
    removed = trimmed_pauses(keeps, silences, pause_target)
    pieces: list[dict] = []
    cut = 0.0
    for k in keeps:
        spans, a = [], k["in"]
        for r0, r1 in removed:
            if k["in"] < r0 and r1 < k["out"]:
                spans.append((a, r0))
                a = r1
        spans.append((a, k["out"]))
        for s0, s1 in spans:
            s0, s1 = _snap(s0, fps), _snap(s1, fps)
            if s1 - s0 < 1 / fps:
                continue
            d = s1 - s0
            pieces.append({
                "src_in": round(s0, 4), "src_out": round(s1, 4),
                "cut_in": round(cut, 4), "cut_out": round(cut + d, 4),
            })
            cut += d
    return pieces


def to_cut(t: float, pieces: list[dict]) -> float:
    """Map a source time onto the cut. A time in removed material lands on the next join."""
    for p in pieces:
        if t < p["src_in"] - EPS:
            return p["cut_in"]
        if t <= p["src_out"] + EPS:
            return round(p["cut_in"] + min(max(t - p["src_in"], 0.0), p["src_out"] - p["src_in"]), 4)
    return pieces[-1]["cut_out"] if pieces else 0.0
