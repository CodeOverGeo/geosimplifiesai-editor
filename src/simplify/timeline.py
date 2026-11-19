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
