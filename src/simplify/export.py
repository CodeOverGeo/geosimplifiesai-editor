"""`simplify export <take-id>`: full-res finals in Exports/ plus a QA report.

- <take-id>_nomusic.mp4  TikTok (Geo adds a sound in the app)
- <take-id>_yt.mp4       YouTube: same picture, the mix with the music bed
- <take-id>_qa.md        checks, loudness, flags, and a contact sheet
- <take-id>_contact.jpg  a frame every 3 s with the platform UI zones shaded
- <take-id>_assets.json  every sound and music file used, with source and license

The YouTube file reuses the rendered video stream (no second encode), so the two
finals have identical pictures.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from simplify import captions, mix
from simplify.config import Config
from simplify.media import MediaError, ffprobe
from simplify.plan_check import CAPTION_MAX_LINES, TARGET_LENGTH, load_and_check
from simplify.render import RATE, render, visible_captions

CONTACT_EVERY = 3  # s
CONTACT_W, CONTACT_H, CONTACT_COLS = 270, 480, 5
EXPECT = {
    "video": {"codec_name": "h264", "profile": "High", "width": 1080, "height": 1920, "r_frame_rate": "30/1",
              "pix_fmt": "yuv420p", "color_space": "bt709", "color_transfer": "bt709", "color_primaries": "bt709"},
    "audio": {"codec_name": "aac", "sample_rate": "48000"},
}


@dataclass
class Check:
    name: str
    status: str  # "pass", "warn", "FAIL"
    detail: str

    def line(self) -> str:
        return f"| {self.status} | {self.name} | {self.detail} |"


def top_level_atoms(path: Path) -> list[str]:
    """MP4 top-level box types in file order (to confirm moov is before mdat: faststart)."""
    atoms = []
    with path.open("rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                break
            size, kind = int.from_bytes(head[:4], "big"), head[4:8].decode("latin-1")
            atoms.append(kind)
            if size == 1:
                size = int.from_bytes(f.read(8), "big") - 8
            elif size == 0:
                break
            f.seek(size - 8, 1)
    return atoms


def check_file(config: Config, path: Path, label: str) -> tuple[list[Check], dict]:
    checks: list[Check] = []
    info = ffprobe(config, path)
    streams = {s["codec_type"]: s for s in info["streams"] if s["codec_type"] in ("video", "audio")}
    wrong = []
    for kind, expected in EXPECT.items():
        s = streams.get(kind)
        if s is None:
            wrong.append(f"no {kind} stream")
            continue
        wrong += [f"{kind} {k} {s.get(k)} (want {v})" for k, v in expected.items() if str(s.get(k)) != str(v)]
    checks.append(Check(f"{label}: format", "FAIL" if wrong else "pass",
                        "; ".join(wrong) or "H.264 High 1080x1920 30 fps yuv420p BT.709, AAC 48 kHz"))

    atoms = top_level_atoms(path)
    fast = "moov" in atoms and "mdat" in atoms and atoms.index("moov") < atoms.index("mdat")
    checks.append(Check(f"{label}: faststart", "pass" if fast else "FAIL",
                        "moov before mdat" if fast else f"atoms {atoms}"))

    v, a = float(streams["video"]["duration"]), float(streams["audio"]["duration"])
    sync = abs(v - a) <= 0.05
    checks.append(Check(f"{label}: audio/video length", "pass" if sync else "FAIL", f"video {v:.2f} s, audio {a:.2f} s"))

    m = mix.measure(config, path)
    lufs_ok = abs(m["lufs"] - mix.TARGET_LUFS) <= 1.0
    checks.append(Check(f"{label}: loudness", "pass" if lufs_ok else "FAIL",
                        f"{m['lufs']:.1f} LUFS (target {mix.TARGET_LUFS:.0f}, within 1 LU)"))
    tp_ok = m["true_peak"] <= mix.TARGET_TP
    checks.append(Check(f"{label}: true peak", "pass" if tp_ok else "FAIL",
                        f"{m['true_peak']:.1f} dBTP (max {mix.TARGET_TP:.0f})"))
    return checks, {"duration": v, **m}


def contact_sheet(config: Config, video: Path, out: Path, duration: float) -> None:
    """A frame every CONTACT_EVERY s with the bottom 20% and right 10% (platform UI) shaded red."""
    n = int(duration // CONTACT_EVERY) + 1
    rows = math.ceil(n / CONTACT_COLS)
    w, h = CONTACT_W, CONTACT_H
    vf = (
        # Every Nth frame, exactly at 0, 3, 6 s... (fps=1/3 picks the frame nearest each slot's middle)
        f"select='not(mod(n\\,{CONTACT_EVERY * 30}))',scale={w}:{h},"
        f"drawbox=x={round(w * 0.9)}:y=0:w={w - round(w * 0.9)}:h={h}:color=red@0.30:t=fill,"
        f"drawbox=x=0:y={round(h * 0.8)}:w={w}:h={h - round(h * 0.8)}:color=red@0.30:t=fill,"
        f"drawtext=fontfile={captions.FONT_CACHE}/FrauncesCaption.ttf:text='%{{pts\\:hms}}':x=8:y=8:"
        f"fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4,"
        f"tile={CONTACT_COLS}x{rows}:padding=6:margin=6:color=white"
    )
    try:
        subprocess.run(
            [config.ffmpeg, "-v", "error", "-y", "-i", str(video), "-vf", vf, "-fps_mode", "vfr",
             "-frames:v", "1", "-q:v", "3", str(out)],
            capture_output=True, text=True, check=True, cwd=config.work,
        )
    except subprocess.CalledProcessError as e:
        raise MediaError(f"contact sheet failed: {' / '.join(e.stderr.strip().splitlines()[-2:])}") from e


def export(config: Config, take_id: str) -> dict:
    work = config.work / take_id
    rendered = render(config, take_id, proxy=False)
    config.exports.mkdir(parents=True, exist_ok=True)
    nomusic = config.exports / f"{take_id}_nomusic.mp4"
    yt = config.exports / f"{take_id}_yt.mp4"
    shutil.copyfile(rendered["out"], nomusic)
    # Not -shortest: with the video stream copied it cuts at a packet boundary and loses
    # the last frames. The cut's own length is exact, so use that.
    length = rendered["timemap"]["duration"]
    try:
        subprocess.run(
            [config.ffmpeg, "-v", "error", "-y", "-i", str(rendered["out"]), "-i", str(work / "mix_yt.wav"),
             "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE),
             "-t", f"{length:.4f}", "-movflags", "+faststart", str(yt)],
            capture_output=True, text=True, check=True,
        )
    except subprocess.CalledProcessError as e:
        raise MediaError(f"YouTube remux failed: {e.stderr.strip().splitlines()[-1:]}") from e
    shutil.copyfile(work / "assets.json", config.exports / f"{take_id}_assets.json")

    plan = json.loads((work / "plan.json").read_text())
    checks: list[Check] = []
    stats = {}
    for label, path in (("nomusic", nomusic), ("yt", yt)):
        c, s = check_file(config, path, label)
        checks += c
        stats[label] = s

    length = stats["nomusic"]["duration"]
    lo, hi = TARGET_LENGTH
    checks.append(Check("length", "pass" if lo <= length <= hi else "warn", f"{length:.1f} s (target {lo:.0f} to {hi:.0f})"))

    measure = captions.measurer_for(config)
    issues, _ = load_and_check(work, sfx_dir=config.sfx, measure=measure)
    errors = [i for i in issues if i.level == "error"]
    checks.append(Check("plan-check", "FAIL" if errors else "pass",
                        f"{len(errors)} error(s), {len(issues) - len(errors)} warning(s)"
                        + (": " + "; ".join(f"{i.where} {i.message}" for i in errors) if errors else "")))
    if measure is not None:
        shown = visible_captions(plan)
        over = [c["text"] for c in shown if len(captions.layout(c["text"], measure)) > CAPTION_MAX_LINES]
        checks.append(Check("captions", "FAIL" if over else "pass",
                            f"{len(shown)} captions, all 1 to {CAPTION_MAX_LINES} lines" if not over
                            else f"over {CAPTION_MAX_LINES} lines: {over}"))
    else:
        checks.append(Check("captions", "warn", "Fraunces missing, line count not measured"))

    assets = json.loads((work / "assets.json").read_text())
    used = [*assets["sfx"], *([assets["music"]] if assets.get("music") else [])]
    unlicensed = [a["file"] for a in used if not a.get("source") or not a.get("license")]
    ai = [a["file"] for a in used if a.get("ai_generated")]
    checks.append(Check("asset licenses", "FAIL" if unlicensed else "pass",
                        f"no source/license recorded for {unlicensed}" if unlicensed
                        else f"{len(used)} files, all with source and license"
                        + (f" ({len(ai)} AI-generated: {', '.join(ai)})" if ai else "")))
    mix_warnings = json.loads((work / "audio_mix.json").read_text()).get("warnings", [])
    for w in mix_warnings:
        if "no source/license" not in w:  # already a FAIL above
            checks.append(Check("audio", "warn", w))

    sheet = config.exports / f"{take_id}_contact.jpg"
    contact_sheet(config, nomusic, sheet, length)
    report = config.exports / f"{take_id}_qa.md"
    report.write_text(qa_markdown(take_id, plan, checks, stats, sheet.name))
    fails = [c for c in checks if c.status == "FAIL"]
    warns = [c for c in checks if c.status == "warn"]
    return {"files": [nomusic, yt], "report": report, "sheet": sheet, "checks": checks,
            "fails": fails, "warns": warns, "stats": stats, "flags": plan.get("flags", [])}


def qa_markdown(take_id: str, plan: dict, checks: list[Check], stats: dict, sheet: str) -> str:
    fails = sum(c.status == "FAIL" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    s = stats["nomusic"]
    lines = [
        f"# QA: {take_id}" + (f" ({plan['title']})" if plan.get("title") else ""),
        "",
        f"**{'Ready' if not fails else 'Not ready'}:** {fails} failure(s), {warns} warning(s). "
        f"{s['duration']:.1f} s, {s['lufs']:.1f} LUFS, true peak {s['true_peak']:.1f} dBTP.",
        "",
        f"- `{take_id}_nomusic.mp4` for TikTok (add a sound in the app)",
        f"- `{take_id}_yt.mp4` for YouTube Shorts",
        "",
        "## Checks",
        "",
        "| Result | Check | Detail |",
        "|---|---|---|",
        *[c.line() for c in checks],
        "",
        "## Flags from the plan",
        "",
    ]
    flags = plan.get("flags", [])
    lines += [f"- **{f['type']}**" + (f" at {f['at']:.1f} s" if "at" in f else "") + f": {f['note']}" for f in flags] or ["None."]
    lines += [
        "",
        "## Contact sheet",
        "",
        f"A frame every {CONTACT_EVERY} s. Red: the bottom 20% and right 10% where TikTok and Shorts put their buttons and caption; "
        "nothing of ours should sit there. Check against the current apps too.",
        "",
        f"![contact sheet]({sheet})",
        "",
        "## Before posting",
        "",
        "- Play both files on the iPhone.",
        "- Upload one as a private draft and check nothing important sits under the app's buttons.",
    ]
    return "\n".join(lines) + "\n"


def summary_lines(result: dict, take_id: str) -> list[str]:
    s = result["stats"]["nomusic"]
    lines = [
        f"exported {take_id}: {s['duration']:.1f} s, {s['lufs']:.1f} LUFS, true peak {s['true_peak']:.1f} dBTP",
        f"  {result['files'][0].name} (TikTok), {result['files'][1].name} (YouTube) in {result['files'][0].parent}",
        f"  QA: {len(result['fails'])} failure(s), {len(result['warns'])} warning(s) -> {result['report'].name}",
    ]
    lines += [f"  FAIL  {c.name}: {c.detail}" for c in result["fails"]]
    lines += [f"  warn  {c.name}: {c.detail}" for c in result["warns"]]
    if result["flags"]:
        lines.append(f"  {len(result['flags'])} flag(s) for Geo in the plan; see the report")
    return lines
