"""Audio for the cut: voice cleanup, sound effects, music bed, loudness.

Two mixes per render, both measured to about -14 LUFS with true peak under -1 dBTP:
- nomusic: voice + sfx (TikTok; Geo adds a sound in the app)
- yt: voice + sfx + an optional music bed ducked under speech (YouTube)

Voice chain: high-pass at 80 Hz, light FFT noise reduction (8 dB, tracking the noise
floor, so the voice doesn't sound processed), a gentle 3:1 compressor. Loudness: the
premix is measured (EBU R128), gained to target, limited, and measured again; one
correction pass if the limiter moved it off target.

Every SFX and music file used is listed in assets.json with its source and license,
read from sources.json in Tools/SFX and Tools/Music.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from simplify.config import Config
from simplify.media import MediaError
from simplify.timeline import to_cut

RATE = 48_000
TARGET_LUFS = -14.0
TARGET_TP = -1.0
LIMIT_DB = -2.0  # sample-peak ceiling; leaves room for inter-sample peaks and the AAC encode
TOLERANCE_LU = 0.3
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".aif", ".aiff"}
VOICE_CHAIN = (
    "highpass=f=80,"
    "afftdn=nr=8:nf=-50:tn=1,"
    "acompressor=threshold=-26dB:ratio=3:attack=10:release=180:makeup=1"
)
STEREO = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
MUSIC_DUCK = "sidechaincompress=threshold=0.02:ratio=10:attack=20:release=400"
MUSIC_FADE_IN, MUSIC_FADE_OUT = 1.0, 2.0
# The loudest moment (400 ms momentary loudness) of sfx + music together must sit at
# least this far under the voice's integrated loudness. Integrated loudness of the bed
# alone is misleading: gating ignores the silence between short sfx, so they read loud.
BED_HEADROOM_LU = 6.0


@dataclass
class Cue:
    file: Path
    sound: str
    at: float  # cut time
    gain_db: float  # the effect's loudest moment relative to the voice's integrated loudness (LU)
    lead: float = 0.0  # s the sound starts before `at` so its peak lands on the cue (whooshes)
    volume_db: float | None = None  # the actual gain to apply to the file, set by level_cues()


@dataclass
class MixResult:
    files: dict[str, Path]
    loudness: dict[str, dict]
    warnings: list[str] = field(default_factory=list)


def _sources(folder: Path) -> dict:
    f = folder / "sources.json"
    if not f.is_file():
        return {}
    try:
        return json.loads(f.read_text())
    except json.JSONDecodeError:
        return {}


def resolve_sfx(plan: dict, pieces: list[dict], sfx_dir: Path) -> tuple[list[Cue], list[str]]:
    cues, missing = [], {}
    for s in plan.get("sfx", []):
        if s.get("file"):
            path = sfx_dir / s["file"]
            found = path if path.is_file() else None
        else:
            matches = sorted(p for p in sfx_dir.glob(f"{s['sound']}*") if p.suffix.lower() in AUDIO_EXTS)
            found = matches[0] if matches else None
        if found is None:
            name = s.get("file") or f"{s['sound']}*"
            missing[name] = missing.get(name, 0) + 1
            continue
        lead = peak_offset(found) if s["sound"] in PEAK_ALIGNED else 0.0
        cues.append(Cue(found, s["sound"], to_cut(s["at"], pieces), s.get("gain_db", -16.0), lead))
    warnings = [f"no {n} in Tools/SFX; skipped {c} cue{'s' if c > 1 else ''}" for n, c in missing.items()]
    return cues, warnings


# Sounds whose loudest moment should land on the cue (a whoosh swells into the cut);
# every other sound starts on the cue, with any leading silence trimmed off.
PEAK_ALIGNED = {"whoosh"}
ONSET_DB = -50.0


def peak_offset(path: Path) -> float:
    """Seconds from the first audible sample to the loudest 10 ms, for peak-aligned cues."""
    import numpy as np

    from simplify.audio import window_rms_db
    from simplify.media import decode_audio

    try:
        x, rate = decode_audio(_config_for_decode(), path)
    except MediaError:
        return 0.0
    mono = np.abs(x).max(axis=1)
    audible = np.flatnonzero(mono > 10 ** (ONSET_DB / 20))
    if not len(audible):
        return 0.0
    rms = window_rms_db(mono[audible[0]:], rate, 0.01)
    return round(float(np.argmax(rms)) * 0.01, 3)


def _config_for_decode() -> Config:
    from simplify.config import load_config

    return load_config()


def resolve_music(plan: dict, music_dir: Path) -> tuple[Path | None, float, list[str]]:
    m = plan.get("music") or {}
    if not m.get("youtube", True):
        return None, 0.0, []
    track = m.get("track")
    if not track:
        return None, 0.0, ["no music track in the plan, so the YouTube mix has no bed"]
    path = music_dir / track
    if not path.is_file():
        return None, 0.0, [f"music track {track} not found in Tools/Music; the YouTube mix has no bed"]
    return path, m.get("gain_db", -24.0), []


def premix_command(
    config: Config, cut: Path, duration: float, cues: list[Cue], music: Path | None, music_gain: float,
    out: Path, bed_out: Path | None,
) -> list[str]:
    """Voice + sfx (+ ducked music) into `out`; sfx + music alone into `bed_out` for the headroom check."""
    cmd = [config.ffmpeg, "-v", "error", "-y", "-i", str(cut)]
    for c in cues:
        cmd += ["-i", str(c.file)]
    if music is not None:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
    graph = [f"[0:a]{VOICE_CHAIN},{STEREO},asplit=2[voice][vsc]"]
    beds = []
    for k, c in enumerate(cues, start=1):
        ms = max(0, round((c.at - c.lead) * 1000))
        vol = c.volume_db if c.volume_db is not None else c.gain_db
        graph.append(
            f"[{k}:a]{STEREO},silenceremove=start_periods=1:start_threshold={ONSET_DB}dB,"
            f"volume={vol:.2f}dB,adelay={ms}:all=1[s{k}]"
        )
        beds.append(f"[s{k}]")
    if music is not None:
        m = len(cues) + 1
        out_at = max(0.0, duration - MUSIC_FADE_OUT)
        graph.append(
            f"[{m}:a]{STEREO},atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,volume={music_gain}dB,"
            f"afade=t=in:d={MUSIC_FADE_IN},afade=t=out:st={out_at:.3f}:d={MUSIC_FADE_OUT}[mraw]"
        )
        graph.append(f"[mraw][vsc]{MUSIC_DUCK}[music]")
        beds.append("[music]")
    else:
        graph.append("[vsc]anullsink")
    maps = []
    if beds:
        n = len(beds)
        graph.append("".join(beds) + f"amix=inputs={n}:normalize=0:duration=longest,asplit=2[bedmix][bedout]")
        graph.append(f"[voice][bedmix]amix=inputs=2:normalize=0:duration=first[mix]")
        maps = [("[mix]", out), ("[bedout]", bed_out)]
    else:
        graph.append("[voice]anull[mix]")
        maps = [("[mix]", out)]
    cmd += ["-filter_complex", ";".join(graph)]
    for label, path in maps:
        if path is None:
            continue
        cmd += ["-map", label, "-t", f"{duration:.3f}", "-c:a", "pcm_f32le", "-ar", str(RATE), str(path)]
    return cmd


_EBU = re.compile(r"I:\s+(-?[\d.]+|-inf) LUFS.*?Peak:\s+(-?[\d.]+|-inf) dBFS", re.S)


def measure(config: Config, path: Path, pad: float = 0.0) -> dict:
    """Integrated loudness (LUFS), true peak (dBTP) and loudest 400 ms momentary loudness.

    `pad` adds that much silence after the audio. Momentary loudness needs a full 400 ms
    window, so a 50 ms tick measures as silence (-inf) unless it's padded.
    """
    af = (f"apad=pad_dur={pad}," if pad else "") + "ebur128=peak=true"
    proc = subprocess.run(
        [config.ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0",
         "-af", af, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    body, _, summary = proc.stderr.rpartition("Summary:")
    m = _EBU.search(summary)
    if not m:
        raise MediaError(f"couldn't measure loudness of {path.name}")
    to_f = lambda s: float("-inf") if s == "-inf" else float(s)  # noqa: E731
    momentary = [float(x) for x in re.findall(r"\bM:\s*(-?[\d.]+)", body)]
    return {
        "lufs": to_f(m.group(1)),
        "true_peak": to_f(m.group(2)),
        "max_momentary": max(momentary) if momentary else float("-inf"),
    }


def _normalize(config: Config, src: Path, dst: Path, gain_db: float) -> None:
    limit = 10 ** (LIMIT_DB / 20)
    subprocess.run(
        [config.ffmpeg, "-v", "error", "-y", "-i", str(src),
         "-af", f"volume={gain_db:.2f}dB,alimiter=limit={limit:.4f}:attack=5:release=60:level=0",
         "-c:a", "pcm_s24le", "-ar", str(RATE), str(dst)],
        capture_output=True, check=True,
    )


MAX_PASSES = 5


def to_target(config: Config, src: Path, dst: Path) -> dict:
    """Gain + limit to TARGET_LUFS. The limiter takes some loudness back on peaky audio,
    so re-measure and correct until within TOLERANCE_LU (at most MAX_PASSES)."""
    before = measure(config, src)
    if before["lufs"] == float("-inf"):
        raise MediaError(f"{src.name} is silent")
    gain = TARGET_LUFS - before["lufs"]
    for _ in range(MAX_PASSES):
        _normalize(config, src, dst, gain)
        after = measure(config, dst)
        miss = TARGET_LUFS - after["lufs"]
        if abs(miss) <= TOLERANCE_LU:
            break
        gain += miss
    return {"premix_lufs": round(before["lufs"], 1), "gain_db": round(gain, 1),
            "lufs": round(after["lufs"], 1), "true_peak": round(after["true_peak"], 1)}


def level_cues(config: Config, work: Path, cut: Path, duration: float, cues: list[Cue]) -> float:
    """Set each cue's file gain so its loudest moment sits `gain_db` from the voice's
    integrated loudness, whatever level the file itself was mastered at. Returns the voice LUFS."""
    voice = work / "voice_only.wav"
    subprocess.run(premix_command(config, cut, duration, [], None, 0, voice, None), capture_output=True, check=True)
    voice_lufs = measure(config, voice)["lufs"]
    voice.unlink(missing_ok=True)
    peaks: dict[Path, float] = {}
    for c in cues:
        if c.file not in peaks:
            peaks[c.file] = measure(config, c.file, pad=SFX_PAD)["max_momentary"]
        if peaks[c.file] > -70:
            gain = voice_lufs + c.gain_db - peaks[c.file]
            c.volume_db = round(min(MAX_SFX_BOOST, gain), 2)  # cutting is always safe; cap boosts
    return voice_lufs


def level_music(config: Config, music: Path, gain_db: float, voice_lufs: float) -> float:
    """The file gain that puts the music's integrated loudness `gain_db` LU from the voice's
    (before ducking), whatever level the track was mastered at."""
    music_lufs = measure(config, music)["lufs"]
    if music_lufs < -70:
        return gain_db
    return round(min(MAX_SFX_BOOST, voice_lufs + gain_db - music_lufs), 2)


SFX_PAD = 1.0  # s of silence added when measuring an effect, so short ones fill the 400 ms window
MAX_SFX_BOOST = 30.0  # dB; never boost an effect more than this, whatever the meter says


def build_mixes(config: Config, work: Path, plan: dict, pieces: list[dict], cut: Path, duration: float) -> MixResult:
    cues, warnings = resolve_sfx(plan, pieces, config.sfx)
    music, music_gain, mw = resolve_music(plan, config.music)
    warnings += mw
    if cues or music is not None:
        voice_lufs = level_cues(config, work, cut, duration, cues)
        if music is not None:
            music_gain = level_music(config, music, music_gain, voice_lufs)
    files, loudness = {}, {}
    variants = {"nomusic": None, "yt": music}
    for name, track in variants.items():
        premix, bed = work / f"premix_{name}.wav", work / f"bed_{name}.wav"
        bed.unlink(missing_ok=True)
        try:
            subprocess.run(
                premix_command(config, cut, duration, cues, track, music_gain, premix, bed),
                capture_output=True, text=True, check=True,
            )
        except subprocess.CalledProcessError as e:
            raise MediaError(f"audio premix ({name}) failed: {e.stderr.strip().splitlines()[-1:]}") from e
        out = work / f"mix_{name}.wav"
        stats = to_target(config, premix, out)
        if bed.is_file():
            bed_peak = measure(config, bed)["max_momentary"]
            stats["bed_under_voice_lu"] = round(stats["premix_lufs"] - bed_peak, 1)
            bed.unlink()
            if stats["bed_under_voice_lu"] < BED_HEADROOM_LU:
                warnings.append(f"{name}: sfx and music are only {stats['bed_under_voice_lu']} LU under the voice")
        if abs(stats["lufs"] - TARGET_LUFS) > 1.0:
            warnings.append(f"{name}: {stats['lufs']} LUFS, more than 1 LU off {TARGET_LUFS} (very peaky audio)")
        if stats["true_peak"] > TARGET_TP:
            warnings.append(f"{name}: true peak {stats['true_peak']} dBTP is over {TARGET_TP}")
        files[name], loudness[name] = out, stats
        premix.unlink(missing_ok=True)
    write_assets(work, cues, music, config, warnings)
    (work / "audio_mix.json").write_text(json.dumps({"loudness": loudness, "warnings": warnings}, indent=2) + "\n")
    return MixResult(files, loudness, warnings)


def write_assets(work: Path, cues: list[Cue], music: Path | None, config: Config, warnings: list[str]) -> None:
    sfx_sources, music_sources = _sources(config.sfx), _sources(config.music)
    used: dict[str, dict] = {}
    for c in cues:
        entry = used.setdefault(c.file.name, {"file": c.file.name, "sound": c.sound, "cues": [], **_license(sfx_sources, c.file.name)})
        entry["cues"].append(round(c.at, 3))
    music_entry = None
    if music is not None:
        music_entry = {"file": music.name, **_license(music_sources, music.name)}
    for e in [*used.values(), *([music_entry] if music_entry else [])]:
        if e["source"] is None or e["license"] is None:
            warnings.append(f"{e['file']}: no source/license in sources.json; check it allows commercial use")
    (work / "assets.json").write_text(json.dumps({"sfx": list(used.values()), "music": music_entry}, indent=2) + "\n")


def _license(sources: dict, name: str) -> dict:
    s = sources.get(name, {})
    return {"source": s.get("source"), "license": s.get("license"), "ai_generated": s.get("ai_generated")}
