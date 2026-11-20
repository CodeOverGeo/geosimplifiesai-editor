"""Gentle color correction, driven by the plan's `color` block.

The footage is standard BT.709 (not Log), so corrections are small. Every setting is
baked into one 33-point 3D LUT per take (`Work/<take-id>/color.cube`), applied after
scaling with explicit BT.709 conversions on both sides, so an all-default plan changes
nothing and the LUT is easy to inspect.

Order, on BT.709 gamma-encoded RGB:
1. linearize (gamma 2.4, BT.1886)
2. white-card gains (if the plan points at one), then temperature/tint gains
3. exposure (stops)
4. back to gamma; contrast around mid-grey; saturation around BT.709 luma
An optional brand LUT from Tools/ is applied after this one.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from simplify.config import Config
from simplify.media import MediaError

LUT_SIZE = 33
GAMMA = 2.4
LUMA = np.array([0.2126, 0.7152, 0.0722])
TEMP_STEP = 0.12  # temperature 1.0 = red x1.12, blue x0.88
TINT_STEP = 0.10  # tint 1.0 = green x0.90 (magenta)
DEFAULTS = {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0, "temperature": 0.0, "tint": 0.0}
# Into RGB and back out to the delivery format, stating the BT.709 matrix both ways
# so ffmpeg never falls back to BT.601 for the conversion.
TO_RGB = "scale=in_color_matrix=bt709:in_range=tv,format=gbrpf32le"
FROM_RGB = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"


def settings(plan: dict) -> dict:
    c = plan.get("color") or {}
    return {k: float(c.get(k, v)) for k, v in DEFAULTS.items()}


def is_identity(s: dict, card_gains: np.ndarray | None = None) -> bool:
    return all(abs(s[k] - DEFAULTS[k]) < 1e-9 for k in DEFAULTS) and card_gains is None


def wb_gains(temperature: float, tint: float) -> np.ndarray:
    """Linear RGB gains, scaled so a neutral grey keeps its luminance."""
    g = np.array([1 + TEMP_STEP * temperature, 1 - TINT_STEP * tint, 1 - TEMP_STEP * temperature])
    return g / (g @ LUMA)


def transform(rgb: np.ndarray, s: dict, card_gains: np.ndarray | None = None) -> np.ndarray:
    """Apply the settings to gamma-encoded RGB in [0, 1] (shape (..., 3))."""
    lin = np.clip(rgb, 0, 1) ** GAMMA
    if card_gains is not None:
        lin = lin * card_gains
    lin = lin * wb_gains(s["temperature"], s["tint"]) * 2.0 ** s["exposure"]
    v = np.clip(lin, 0, 1) ** (1 / GAMMA)
    v = 0.5 + (v - 0.5) * s["contrast"]
    y = (v @ LUMA)[..., None]
    v = y + (v - y) * s["saturation"]
    return np.clip(v, 0, 1)


def cube_text(s: dict, card_gains: np.ndarray | None = None, size: int = LUT_SIZE) -> str:
    axis = np.linspace(0, 1, size)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")  # .cube: red varies fastest
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    out = transform(grid, s, card_gains)
    lines = [f"TITLE \"simplify color\"", f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in out]
    return "\n".join(lines) + "\n"


def grab_frame(config: Config, source: Path, at: float, size: tuple[int, int] = (1080, 1920)) -> np.ndarray:
    """One frame as gamma RGB floats, framed exactly like the render (rotate, scale, crop)."""
    w, h = size
    raw = subprocess.run(
        [config.ffmpeg, "-v", "error", "-ss", f"{at:.3f}", "-i", str(source), "-frames:v", "1",
         "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},{TO_RGB.replace('gbrpf32le', 'rgb24')}",
         "-f", "rawvideo", "-"],
        capture_output=True,
    ).stdout
    if len(raw) != w * h * 3:
        raise MediaError(f"couldn't read a frame at {at:.2f} s from {source.name}")
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3) / 255.0


def card_gains_from(frame: np.ndarray, box: dict) -> np.ndarray:
    """Linear gains that make the card's average neutral, keeping its luminance."""
    x, y, w, h = (int(round(box[k])) for k in ("x", "y", "w", "h"))
    patch = frame[y:y + h, x:x + w].reshape(-1, 3)
    if len(patch) == 0:
        raise MediaError("white_card box is outside the frame")
    lin = (patch ** GAMMA).mean(0)
    if lin.min() < 0.05:
        raise MediaError("white_card box is too dark to be a white card")
    gains = lin.mean() / lin
    return gains / (gains @ LUMA) * 1.0


def prepare(config: Config, work: Path, plan: dict, source: Path) -> tuple[list[str], dict]:
    """Write color.cube (if needed) and return (filter chain parts relative to Work/, report)."""
    s = settings(plan)
    c = plan.get("color") or {}
    card = None
    report: dict = {"settings": s}
    if c.get("white_card"):
        frame = grab_frame(config, source, c["white_card"]["at"])
        card = card_gains_from(frame, c["white_card"]["box"])
        report["white_card_gains"] = [round(float(x), 4) for x in card]
    chain: list[str] = []
    cube = work / "color.cube"
    cube.unlink(missing_ok=True)
    if not is_identity(s, card):
        cube.write_text(cube_text(s, card))
        chain.append(f"lut3d=file={work.name}/color.cube:interp=tetrahedral")
    if c.get("lut"):
        brand = config.tools / c["lut"]
        if not brand.is_file():
            raise MediaError(f"color.lut {c['lut']} not found in Tools/")
        chain.append(f"lut3d=file=../{config.tools.name}/{c['lut']}:interp=tetrahedral")
    report["applied"] = bool(chain)
    (work / "color.json").write_text(json.dumps(report, indent=2) + "\n")
    if not chain:
        return [], report
    return [TO_RGB, *chain, FROM_RGB], report


# ---- color-match -------------------------------------------------------------

NEUTRAL_SAT = 0.15
SAMPLES = 9
WB_STRENGTH = 0.5  # correct half of a measured cast: walls aren't always white


def stats(frames: list[np.ndarray]) -> dict:
    px = np.concatenate([f.reshape(-1, 3) for f in frames])
    lin = px ** GAMMA
    mx, mn = px.max(1), px.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    neutral = (sat < NEUTRAL_SAT) & (px.mean(1) > 0.2) & (px.mean(1) < 0.95)
    gw = lin[neutral].mean(0) if neutral.mean() > 0.02 else lin.mean(0)
    y = px @ LUMA
    return {
        "luma_median": float(np.median(lin @ LUMA)),
        "contrast_std": float(y.std()),
        "saturation_mean": float(sat.mean()),
        "neutral_rgb": (gw / gw[1]).tolist(),
        "neutral_share": float(neutral.mean()),
    }


def suggest(take: dict, reference: dict) -> dict:
    """Plan color settings that move `take` toward neutral white balance and the reference's
    exposure, contrast and saturation. Clamped to gentle ranges."""
    r, _, b = take["neutral_rgb"]
    want_r, want_b = 1 / r, 1 / b  # gains that would make neutral grey neutral
    q = (want_r / want_b) ** WB_STRENGTH
    temperature = (q - 1) / (TEMP_STEP * (q + 1))
    # After temperature, what's left on green vs magenta?
    gains = wb_gains(temperature, 0) * np.array(take["neutral_rgb"])
    p = (gains[1] / ((gains[0] + gains[2]) / 2)) ** WB_STRENGTH
    tint = (p - 1) / TINT_STEP
    exposure = np.log2(reference["luma_median"] / take["luma_median"])
    contrast = reference["contrast_std"] / take["contrast_std"]
    saturation = reference["saturation_mean"] / take["saturation_mean"]
    clamp = lambda v, lo, hi: round(float(min(hi, max(lo, v))), 2)  # noqa: E731
    return {
        "exposure": clamp(exposure, -1, 1),
        "contrast": clamp(contrast, 0.8, 1.2),
        "saturation": clamp(saturation, 0.8, 1.2),
        "temperature": clamp(temperature, -1, 1),
        "tint": clamp(tint, -1, 1),
    }


def sample_take(config: Config, source: Path, plan: dict | None, duration: float) -> list[np.ndarray]:
    spans = [(k["in"], k["out"]) for k in plan["keep"]] if plan else [(0.0, duration)]
    total = sum(b - a for a, b in spans)
    frames = []
    for i in range(SAMPLES):
        t, at = (i + 0.5) * total / SAMPLES, None
        for a, b in spans:
            if t <= b - a:
                at = a + t
                break
            t -= b - a
        frames.append(grab_frame(config, source, at if at is not None else spans[-1][1] - 0.1, (108, 192)))
    return frames


def color_match(config: Config, take_ids: list[str], write: bool = False) -> dict:
    measured = {}
    for tid in take_ids:
        work = config.work / tid
        probe_f = work / "probe.json"
        if not probe_f.is_file():
            raise MediaError(f"{tid}: not ingested (no probe.json)")
        probe = json.loads(probe_f.read_text())
        from simplify.render import source_for

        plan = json.loads((work / "plan.json").read_text()) if (work / "plan.json").is_file() else None
        measured[tid] = stats(sample_take(config, source_for(config, probe, tid), plan, probe["duration"]))
    keys = ("luma_median", "contrast_std", "saturation_mean")
    reference = {k: float(np.median([m[k] for m in measured.values()])) for k in keys}
    out = {"reference": reference, "takes": {}}
    for tid, m in measured.items():
        sug = suggest(m, reference)
        out["takes"][tid] = {"measured": m, "suggested": sug}
        plan_f = config.work / tid / "plan.json"
        if write and plan_f.is_file():
            plan = json.loads(plan_f.read_text())
            plan["color"] = {**(plan.get("color") or {}), **sug}
            plan_f.write_text(json.dumps(plan, indent=2) + "\n")
    (config.work / "color_match.json").write_text(json.dumps(out, indent=2) + "\n")
    return out
