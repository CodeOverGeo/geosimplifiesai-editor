"""`simplify ingest <file>`: probe a take and prepare its audio. Never touches the source file."""

from __future__ import annotations

import json
import re
from pathlib import Path

from simplify import audio, probe
from simplify.config import Config
from simplify.media import MediaError, decode_audio, extract_channel, ffprobe

TRANSCRIBE_RATE = 16_000
RENDER_RATE = 48_000


def take_id_for(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("_") or "take"


def resolve_source(config: Config, arg: str) -> Path:
    p = Path(arg).expanduser()
    if p.is_file():
        return p.resolve()
    in_raw = config.raw / arg
    if in_raw.is_file():
        return in_raw
    raise MediaError(f"{arg} not found (looked as given and in {config.raw})")


def ingest(config: Config, arg: str) -> dict:
    src = resolve_source(config, arg)
    take_id = take_id_for(src)
    work = config.work / take_id
    work.mkdir(parents=True, exist_ok=True)

    info = probe.summarize(ffprobe(config, src), source=str(src), take_id=take_id)
    if info["audio"] is None:
        raise MediaError(f"{src.name} has no audio; nothing to edit against")

    samples, rate = decode_audio(config, src)
    report = audio.analyze(samples, rate)

    _write_json(work / "probe.json", info)
    _write_json(work / "audio_report.json", report)
    extract_channel(config, src, work / "audio16k.wav", channel=0, rate=TRANSCRIBE_RATE)
    extract_channel(config, src, work / "ch1_48k.wav", channel=0, rate=RENDER_RATE, codec="pcm_s24le")
    if report["safety_channel"]:
        extract_channel(config, src, work / "ch2_48k.wav", channel=1, rate=RENDER_RATE, codec="pcm_s24le")

    return {"work": work, "probe": info, "audio": report}


def summary_lines(result: dict) -> list[str]:
    p, a = result["probe"], result["audio"]
    v = p["video"]
    lines = [f"ingested {p['take_id']} -> {result['work']}"]
    if v:
        lines.append(
            f"  video  {v['display_width']}x{v['display_height']} {v['orientation']}, "
            f"{v['fps']} fps, {v['codec']}, {'BT.709' if v['bt709'] else 'not BT.709'}, "
            f"rotation {v['rotation']}, {p['duration']:.1f} s"
        )
    gain = f", ch2 is {a['ch2_gain_db']} dB quieter" if a["ch2_gain_db"] is not None else ""
    lines.append(
        f"  audio  peak ch1 {a['peak_dbfs'].get('ch1')} dBFS{gain}; "
        f"{len(a['clipped'])} clipped span(s), {len(a['dropouts'])} dropout(s)"
    )
    for w in p["warnings"]:
        lines.append(f"  warn   {w}")
    for f in a["flags"]:
        lines.append(f"  flag   {f}")
    return lines


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")
