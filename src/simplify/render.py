"""`simplify render <take-id> [--proxy]`: build the cut from plan.json.

Deterministic: the same plan and source give the same cut. Steps:
1. Split each keep around the pause portions to remove (timeline.build_pieces) and
   write timemap.json, which captions and overlays use to place themselves.
2. ffmpeg: each piece's video is input-seeked from the source (fast; only the
   needed frames are decoded), audio comes from ch1_48k.wav. Every piece gets an
   8 ms fade at both edges, so joins never click and lengths stay exact.
3. Concatenate, scale/crop to 1080x1920 (540x960 for --proxy), encode H.264/AAC.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from simplify.config import Config
from simplify.media import MediaError
from simplify.plan_check import DEFAULT_PAUSE, load_and_check
from simplify.timeline import build_pieces

FPS = 30
RATE = 48_000
FADE = 0.008  # s at each piece edge
SIZES = {"proxy": (540, 960), "full": (1080, 1920)}
ENCODE = {
    "proxy": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"],
    "full": ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high"],
}
COMMON_OUT = [
    "-pix_fmt", "yuv420p", "-r", str(FPS),
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), "-movflags", "+faststart",
]


def write_timemap(work: Path, plan: dict, silences: list[dict]) -> dict:
    pause = plan.get("pause_target", DEFAULT_PAUSE)
    pieces = build_pieces(plan["keep"], silences, pause, FPS)
    timemap = {
        "fps": FPS,
        "pause_target": pause,
        "duration": pieces[-1]["cut_out"] if pieces else 0.0,
        "pieces": pieces,
    }
    (work / "timemap.json").write_text(json.dumps(timemap, indent=2) + "\n")
    return timemap


def ffmpeg_command(
    config: Config, source: Path, audio: Path, pieces: list[dict], size: tuple[int, int],
    quality: str, out: Path,
) -> list[str]:
    w, h = size
    cmd = [config.ffmpeg, "-v", "error", "-y"]
    for p in pieces:
        d = p["src_out"] - p["src_in"]
        cmd += ["-ss", f"{p['src_in']:.4f}", "-t", f"{d + 0.2:.4f}", "-i", str(source)]
    cmd += ["-i", str(audio)]
    n = len(pieces)
    graph = [f"[{n}:a]asplit={n}" + "".join(f"[s{i}]" for i in range(n))]
    for i, p in enumerate(pieces):
        d = p["src_out"] - p["src_in"]
        a0, a1 = round(p["src_in"] * RATE), round(p["src_out"] * RATE)
        graph.append(f"[{i}:v]fps={FPS},trim=duration={d:.4f},setpts=PTS-STARTPTS[v{i}]")
        graph.append(
            f"[s{i}]atrim=start_sample={a0}:end_sample={a1},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={FADE},afade=t=out:st={max(0.0, d - FADE):.4f}:d={FADE}[a{i}]"
        )
    graph.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[vc][ac]")
    graph.append(
        f"[vc]scale={w}:{h}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={w}:{h},setsar=1,format=yuv420p[vout]"
    )
    cmd += ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[ac]"]
    cmd += ENCODE[quality] + COMMON_OUT + [str(out)]
    return cmd


def source_for(config: Config, probe: dict, take_id: str) -> Path:
    for candidate in (Path(probe.get("source", "")), config.raw / Path(probe.get("source", "")).name):
        if candidate.is_file():
            return candidate
    raise MediaError(f"source for {take_id} not found ({probe.get('source')}); re-run `simplify ingest`")


def render(config: Config, take_id: str, proxy: bool) -> dict:
    work = config.work / take_id
    needed = ["plan.json", "probe.json", "silences.json", "ch1_48k.wav"]
    missing = [n for n in needed if not (work / n).is_file()]
    if missing:
        raise MediaError(f"{', '.join(missing)} missing in {work}; run ingest, transcribe and write the plan first")

    issues, _ = load_and_check(work)
    errors = [i for i in issues if i.level == "error"]
    if errors:
        lines = "\n".join(i.line() for i in errors)
        raise MediaError(f"plan.json has {len(errors)} error(s); fix them first:\n{lines}")

    plan = json.loads((work / "plan.json").read_text())
    probe = json.loads((work / "probe.json").read_text())
    silences = json.loads((work / "silences.json").read_text())["silences"]
    source = source_for(config, probe, take_id)

    timemap = write_timemap(work, plan, silences)
    quality = "proxy" if proxy else "full"
    out = work / ("render_proxy.mp4" if proxy else "render.mp4")
    cmd = ffmpeg_command(config, source, work / "ch1_48k.wav", timemap["pieces"], SIZES[quality], quality, out)

    started = time.monotonic()
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        tail = " / ".join(e.stderr.strip().splitlines()[-3:])
        raise MediaError(f"ffmpeg render failed: {tail}") from e
    return {"out": out, "timemap": timemap, "seconds": time.monotonic() - started, "size": SIZES[quality]}
