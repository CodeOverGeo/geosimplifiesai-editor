"""Turn raw ffprobe output into the `probe.json` downstream steps rely on."""

from __future__ import annotations

from fractions import Fraction


def _rate(s: str | None) -> float | None:
    if not s or s.startswith("0/"):
        return None
    return round(float(Fraction(s)), 3)


def _rotation(stream: dict) -> int:
    for sd in stream.get("side_data_list", []):
        if "rotation" in sd:
            return int(sd["rotation"])
    return int(stream.get("tags", {}).get("rotate", 0))


def summarize(info: dict, source: str, take_id: str) -> dict:
    streams = info["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    warnings: list[str] = []
    out: dict = {
        "take_id": take_id,
        "source": source,
        "duration": round(float(info["format"]["duration"]), 3),
        "container": info["format"].get("format_name"),
    }

    if video is None:
        warnings.append("no video stream")
        out["video"] = None
    else:
        w, h = int(video["width"]), int(video["height"])
        rot = _rotation(video)
        dw, dh = (h, w) if abs(rot) % 180 == 90 else (w, h)
        fps, avg = _rate(video.get("r_frame_rate")), _rate(video.get("avg_frame_rate"))
        color = {
            "space": video.get("color_space"),
            "transfer": video.get("color_transfer"),
            "primaries": video.get("color_primaries"),
            "range": video.get("color_range"),
        }
        out["video"] = {
            "codec": video.get("codec_name"),
            "profile": video.get("profile"),
            "width": w,
            "height": h,
            "rotation": rot,
            "display_width": dw,
            "display_height": dh,
            "orientation": "vertical" if dh > dw else "horizontal" if dw > dh else "square",
            "fps": fps,
            "avg_fps": avg,
            "variable_frame_rate": bool(fps and avg and abs(fps - avg) > 0.01),
            "pix_fmt": video.get("pix_fmt"),
            "color": color,
            "bt709": all(v == "bt709" for k, v in color.items() if k != "range"),
        }
        if dh <= dw:
            warnings.append(f"not vertical after rotation ({dw}x{dh})")
        if not out["video"]["bt709"]:
            warnings.append(f"not BT.709 color ({color['space']}/{color['transfer']}); could be HDR or Log")
        if fps and abs(fps - 30) > 0.01:
            warnings.append(f"frame rate is {fps}, not 30")

    if audio is None:
        warnings.append("no audio stream")
        out["audio"] = None
    else:
        ch = int(audio.get("channels", 0))
        out["audio"] = {
            "codec": audio.get("codec_name"),
            "channels": ch,
            "layout": audio.get("channel_layout"),
            "sample_rate": int(audio["sample_rate"]),
        }
        if ch < 2:
            warnings.append("mono audio: no DJI safety track to fall back on")

    out["warnings"] = warnings
    return out
