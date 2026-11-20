"""`simplify render <take-id> [--proxy]`: build the cut from plan.json.

Deterministic: the same plan and source give the same cut. Steps:
1. Split each keep around the pause portions to remove (timeline.build_pieces) and
   write timemap.json, which captions and overlays use to place themselves.
2. Cut pass: each piece's video is input-seeked from the source (fast; only the
   needed frames are decoded), audio comes from ch1_48k.wav. Every piece gets an
   8 ms fade at both edges, so joins never click and lengths stay exact. Concatenate
   and scale/crop to 1080x1920 (540x960 for --proxy) into cut[_proxy].mov.
3. Overlay frames are rendered from templates/ (overlays.py), captions to captions.ass.
4. Finish pass: overlays, then captions on top of the cut; encode H.264/AAC.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from simplify import captions, color, mix, overlays
from simplify.config import Config
from simplify.media import MediaError
from simplify.plan_check import DEFAULT_PAUSE, load_and_check
from simplify.timeline import build_pieces, to_cut

FPS = 30
RATE = 48_000
FADE = 0.008  # s at each piece edge
SIZES = {"proxy": (540, 960), "full": (1080, 1920)}
ENCODE = {
    "proxy": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"],
    "full": ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high"],
}
# Stamp BT.709 on the frames themselves: in ffmpeg 9 frame colour properties win over
# the -color_* output options, so an untagged source would otherwise ship untagged.
BT709_FRAMES = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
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


# Pass 1 intermediate: visually lossless video, uncompressed audio, so the only lossy
# encode is the delivery one in pass 2.
CUT_ENCODE = {
    "proxy": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"],
    "full": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "10"],
}


DEFAULT_ZOOM_CENTER = (0.5, 0.35)


def punch_in(index: int, zoom: dict | None) -> str:
    """Crop for the punched-in framing on every other piece (odd indexes), so each cut
    alternates between wide and tight. Done on the full-res source before scaling, so
    a 4K take stays sharp at 1080 wide. Returns "" for wide pieces or no zoom."""
    if not zoom or index % 2 == 0:
        return ""
    amount = float(zoom.get("amount", 1.12))
    if amount <= 1.0:
        return ""
    cx, cy = zoom.get("center", DEFAULT_ZOOM_CENTER)
    return (
        f",crop=w=trunc(iw/{amount}/2)*2:h=trunc(ih/{amount}/2)*2"
        f":x=clip({cx}*iw-out_w/2\\,0\\,iw-out_w):y=clip({cy}*ih-out_h/2\\,0\\,ih-out_h)"
    )


def cut_command(
    config: Config, source: Path, audio: Path, pieces: list[dict], size: tuple[int, int],
    quality: str, out: Path, color: list[str] | None = None, zoom: dict | None = None,
) -> list[str]:
    """Pass 1: frame each piece (punch-in zoom), scale/crop, join, apply color.
    Overlays are NOT added here: with ~20 seeked source inputs in one graph, an overlay
    input reaching its end stalls ffmpeg. Color and zoom go here so overlays and
    captions, added in pass 2, keep their exact colors and positions."""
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
        graph.append(
            f"[{i}:v]fps={FPS},trim=duration={d:.4f},setpts=PTS-STARTPTS{punch_in(i, zoom)},"
            f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=bicubic,crop={w}:{h},setsar=1[v{i}]"
        )
        graph.append(
            f"[s{i}]atrim=start_sample={a0}:end_sample={a1},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={FADE},afade=t=out:st={max(0.0, d - FADE):.4f}:d={FADE}[a{i}]"
        )
    graph.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[vc][ac]")
    graph.append("[vc]" + "".join(f"{f}," for f in (color or [])) + f"format=yuv420p,{BT709_FRAMES}[vout]")
    cmd += ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[ac]"]
    cmd += CUT_ENCODE[quality] + ["-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "pcm_s24le"]
    cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(out)]
    return cmd


@dataclass(frozen=True)
class Clip:
    """A video file played full-screen from `start` (cut time) for exactly `duration` s."""
    path: Path
    start: float
    duration: float


def clip_for(plan_overlay: dict, work: Path, pieces: list[dict]) -> Clip:
    start = to_cut(plan_overlay["start"], pieces)
    frames = max(1, round((to_cut(plan_overlay["end"], pieces) - start) * FPS))
    path = work / plan_overlay["props"]["file"]
    if not path.is_file():
        raise MediaError(f"clip {plan_overlay['props']['file']} not found in {work}")
    return Clip(path, round(start, 4), frames / FPS)


def finish_command(
    config: Config, cut: Path, quality: str, out: Path,
    subtitles: tuple[str, str] | None = None, overlays: list | None = None,
    audio: Path | None = None,
) -> list[str]:
    """Pass 2: overlays, then captions on top, then the delivery encode.

    `overlays` is, in plan order, either (frames_dir, cut_start) for a rendered template
    or a Clip. A full-screen template's frames are opaque, and a clip fills the frame,
    so either replaces the camera picture while the audio carries on.
    `subtitles` is (ass_file, fonts_dir), both relative to Work/: ffmpeg runs there so
    the filter needs no escaping for spaces in the media folder's path.
    `audio` is the finished mix to use instead of the cut's own audio.
    """
    overlays = overlays or []
    w, h = SIZES[quality]
    cmd = [config.ffmpeg, "-v", "error", "-y", "-i", str(cut)]
    for ov in overlays:
        if isinstance(ov, Clip):
            cmd += ["-i", str(ov.path)]
        else:
            cmd += ["-framerate", str(FPS), "-i", str(ov[0] / "%05d.png")]
    audio_map = "0:a"
    if audio is not None:
        cmd += ["-i", str(audio)]
        audio_map = f"{len(overlays) + 1}:a"
    graph, last = [], "0:v"
    for k, ov in enumerate(overlays):
        if isinstance(ov, Clip):
            # Fill the frame, hold the last frame if the clip is short, cut it at the overlay's end.
            graph.append(
                f"[{k + 1}:v]fps={FPS},scale={w}:{h}:force_original_aspect_ratio=increase:flags=bicubic,"
                f"crop={w}:{h},setsar=1,format=yuv420p,"
                f"tpad=stop_mode=clone:stop_duration={ov.duration:.4f},trim=duration={ov.duration:.4f},"
                f"setpts=PTS-STARTPTS+{ov.start:.4f}/TB[ov{k}]"
            )
        else:
            graph.append(f"[{k + 1}:v]setpts=PTS-STARTPTS+{ov[1]:.4f}/TB[ov{k}]")
        graph.append(f"[{last}][ov{k}]overlay=eof_action=pass:format=auto[b{k}]")
        last = f"b{k}"
    graph.append(
        f"[{last}]null"
        + (f",subtitles=filename={subtitles[0]}:fontsdir={subtitles[1]}" if subtitles else "")
        + f",format=yuv420p,{BT709_FRAMES}[vout]"
    )
    cmd += ["-filter_complex", ";".join(graph), "-map", "[vout]", "-map", audio_map]
    cmd += ENCODE[quality] + COMMON_OUT + [str(out)]
    return cmd


def prepare_voice(config: Config, work: Path) -> tuple[Path, int]:
    """voice_48k.wav: channel 1 with clipped spans swapped for the safety track (audio_report.json)."""
    from simplify import audio
    from simplify.media import decode_audio, write_wav

    report = json.loads((work / "audio_report.json").read_text()) if (work / "audio_report.json").is_file() else {}
    ch1, rate = decode_audio(config, work / "ch1_48k.wav")
    ch2 = None
    if (work / "ch2_48k.wav").is_file():
        ch2 = decode_audio(config, work / "ch2_48k.wav")[0][:, 0]
    voice, swapped = audio.repair_voice(ch1[:, 0], ch2, rate, report.get("clipped", []), report.get("ch2_gain_db"))
    out = work / "voice_48k.wav"
    write_wav(config, voice, rate, out)
    return out, swapped


def write_captions(work: Path, plan: dict, pieces: list[dict], measure) -> tuple[str, str] | None:
    """Write captions.ass; return the subtitles filter inputs, or None.

    Captions are burned in only. No .srt sidecar: uploading one would put the
    platform's own captions on top of ours.
    """
    for stale in ("captions.ass", "captions.srt"):
        (work / stale).unlink(missing_ok=True)
    shown = visible_captions(plan)
    if not shown:
        return None
    (work / "captions.ass").write_text(captions.build_ass(shown, pieces, measure))
    return f"{work.name}/captions.ass", captions.FONT_CACHE


def visible_captions(plan: dict) -> list[dict]:
    """Captions minus those overlapping an overlay marked hide_captions (it shows the words itself)."""
    hidden = [(o["start"], o["end"]) for o in plan.get("overlays", []) if o.get("hide_captions")]
    return [c for c in plan["captions"] if not any(c["start"] < b and c["end"] > a for a, b in hidden)]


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

    measure = captions.measurer_for(config)
    issues, _ = load_and_check(work, measure=measure)
    errors = [i for i in issues if i.level == "error"]
    if errors:
        lines = "\n".join(i.line() for i in errors)
        raise MediaError(f"plan.json has {len(errors)} error(s); fix them first:\n{lines}")

    plan = json.loads((work / "plan.json").read_text())
    probe = json.loads((work / "probe.json").read_text())
    silences = json.loads((work / "silences.json").read_text())["silences"]
    source = source_for(config, probe, take_id)

    timemap = write_timemap(work, plan, silences)
    if plan["captions"] and measure is None:
        raise MediaError("Fraunces not found, so captions can't be rendered; run `simplify doctor`")
    subtitles = write_captions(work, plan, timemap["pieces"], measure)
    quality = "proxy" if proxy else "full"
    out = work / ("render_proxy.mp4" if proxy else "render.mp4")

    started = time.monotonic()
    jobs = overlays.jobs_for(plan, timemap["pieces"])
    rendered: dict[int, tuple[Path, float]] = {}
    if jobs:
        from simplify.doctor import SYSTEM_FONT_DIRS

        scale = SIZES[quality][0] / overlays.FRAME_W
        try:
            folders = overlays.render_frames(
                jobs, work / "overlays" / quality, scale, [config.fonts, *SYSTEM_FONT_DIRS]
            )
        except FileNotFoundError as e:
            raise MediaError(str(e)) from e
        rendered = {j.index: (f, j.cut_start) for f, j in zip(folders, jobs)}
    overlay_inputs = [  # plan order, so later overlays sit on top of earlier ones
        clip_for(o, work, timemap["pieces"]) if o["template"] == "clip" else rendered[i]
        for i, o in enumerate(plan.get("overlays", []))
    ]

    voice, swapped = prepare_voice(config, work)
    color_chain, color_report = color.prepare(config, work, plan, source)
    cut = work / ("cut_proxy.mov" if proxy else "cut.mov")
    _run(cut_command(config, source, voice, timemap["pieces"], SIZES[quality], quality, cut, color_chain,
                     plan.get("zoom")),
         config.work, "cut")
    mixes = mix.build_mixes(config, work, plan, timemap["pieces"], cut, timemap["duration"])
    _run(finish_command(config, cut, quality, out, subtitles, overlay_inputs, mixes.files["nomusic"]),
         config.work, "finish")
    delivered = mix.measure(config, out)
    return {
        "out": out, "timemap": timemap, "seconds": time.monotonic() - started, "size": SIZES[quality],
        "mix": mixes, "swapped": swapped, "color": color_report,
        "delivered": {"lufs": round(delivered["lufs"], 1), "true_peak": round(delivered["true_peak"], 1)},
    }


def _run(cmd: list[str], cwd: Path, stage: str, timeout: float = 1800) -> None:
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=cwd, timeout=timeout)
    except subprocess.CalledProcessError as e:
        tail = " / ".join(e.stderr.strip().splitlines()[-3:])
        raise MediaError(f"ffmpeg {stage} pass failed: {tail}") from e
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"ffmpeg {stage} pass made no progress for {timeout:.0f} s and was stopped") from e
