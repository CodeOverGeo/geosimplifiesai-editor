import json
import subprocess

import numpy as np
import pytest
from conftest import CONFIG, needs_ffmpeg

from simplify import audio, cli, mix
from simplify.config import load_config
from simplify.media import decode_audio, write_wav
from simplify.render import prepare_voice

RATE = 48_000
PIECES = [{"src_in": 0.0, "src_out": 10.0, "cut_in": 0.0, "cut_out": 10.0}]


# Safety-track swap

def test_repair_swaps_clipped_span_at_ch1_level():
    ch1 = np.full(RATE, 0.5, np.float32)
    ch2 = np.full(RATE, 0.25, np.float32)
    ch1[RATE // 4:RATE // 2] = 1.0  # "clipped"
    voice, n = audio.repair_voice(ch1, ch2, RATE, [{"start": 0.25, "end": 0.5}], 6.0206)
    assert n == 1
    mid = voice[int(0.3 * RATE):int(0.45 * RATE)]
    assert np.allclose(mid, 0.5, atol=1e-3)  # ch2 raised 6 dB matches ch1's level
    assert voice[0] == 0.5 and voice[-1] == 0.5  # outside the span untouched
    edge = voice[RATE // 4:RATE // 4 + int(audio.SWAP_FADE * RATE)]
    assert edge.max() > 0.5  # crossfade from clipped ch1 into ch2, not a jump


def test_repair_is_identity_without_clipping_or_safety_track():
    ch1 = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    assert np.array_equal(audio.repair_voice(ch1, None, RATE, [{"start": 0, "end": 0.01}], 6)[0], ch1)
    assert np.array_equal(audio.repair_voice(ch1, ch1, RATE, [], 6)[0], ch1)


@needs_ffmpeg
def test_prepare_voice_uses_audio_report(tmp_path):
    cfg = load_config({"SIMPLIFY_ROOT": str(tmp_path)})
    work = tmp_path / "Work" / "T"
    work.mkdir(parents=True)
    ch1 = np.full(RATE, 0.4, np.float32)
    ch1[RATE // 2:RATE // 2 + 4800] = 0.99
    write_wav(cfg, ch1, RATE, work / "ch1_48k.wav")
    write_wav(cfg, np.full(RATE, 0.2, np.float32), RATE, work / "ch2_48k.wav")
    (work / "audio_report.json").write_text(json.dumps({"clipped": [{"start": 0.49, "end": 0.61}], "ch2_gain_db": 6.0206}))
    out, swapped = prepare_voice(cfg, work)
    voice = decode_audio(cfg, out)[0][:, 0]
    assert swapped == 1
    assert np.allclose(voice[int(0.52 * RATE):int(0.58 * RATE)], 0.4, atol=1e-3)


# Mix inputs

def test_resolve_sfx_globs_explicit_files_and_counts_missing(tmp_path):
    (tmp_path / "pop-01.wav").touch()
    (tmp_path / "tick.wav").touch()
    (tmp_path / "pop-notes.txt").touch()
    plan = {"sfx": [{"at": 1.0, "sound": "pop"}, {"at": 2.0, "sound": "tick", "file": "tick.wav", "gain_db": -24},
                    {"at": 3.0, "sound": "ding"}, {"at": 4.0, "sound": "ding"}]}
    cues, warnings = mix.resolve_sfx(plan, PIECES, tmp_path)
    assert [(c.file.name, c.at, c.gain_db) for c in cues] == [("pop-01.wav", 1.0, -16.0), ("tick.wav", 2.0, -24)]
    assert warnings == ["no ding* in Tools/SFX; skipped 2 cues"]


def test_resolve_music(tmp_path):
    (tmp_path / "bed.mp3").touch()
    assert mix.resolve_music({"music": {"youtube": False, "track": "bed.mp3"}}, tmp_path) == (None, 0.0, [])
    assert mix.resolve_music({"music": {"track": "bed.mp3", "gain_db": -26}}, tmp_path)[:2] == (tmp_path / "bed.mp3", -26)
    assert "no music track" in mix.resolve_music({}, tmp_path)[2][0]
    assert "not found" in mix.resolve_music({"music": {"track": "x.wav"}}, tmp_path)[2][0]


def test_premix_ducks_music_under_voice_only_when_there_is_music(tmp_path):
    cue = mix.Cue(tmp_path / "pop.wav", "pop", 1.5, -22)
    with_music = mix.premix_command(CONFIG, tmp_path / "cut.mov", 10, [cue], tmp_path / "bed.wav", -24, tmp_path / "o.wav", tmp_path / "b.wav")
    graph = with_music[with_music.index("-filter_complex") + 1]
    assert "sidechaincompress" in graph and "[mraw][vsc]" in graph
    assert "adelay=1500:all=1" in graph and "volume=-22.00dB" in graph
    assert "afftdn" in graph and "highpass=f=80" in graph
    assert with_music.count("-map") == 2  # the mix and the bed alone
    voice_only = mix.premix_command(CONFIG, tmp_path / "cut.mov", 10, [], None, 0, tmp_path / "o.wav", tmp_path / "b.wav")
    assert "sidechaincompress" not in voice_only[voice_only.index("-filter_complex") + 1]
    assert voice_only.count("-map") == 1


def test_sfx_start_trims_leading_silence_and_whoosh_leads_by_its_peak(tmp_path):
    cues = [mix.Cue(tmp_path / "pop.wav", "pop", 2.0, -22), mix.Cue(tmp_path / "w.wav", "whoosh", 5.0, -20, lead=0.39)]
    cmd = mix.premix_command(CONFIG, tmp_path / "cut.mov", 10, cues, None, 0, tmp_path / "o.wav", tmp_path / "b.wav")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.count("silenceremove=start_periods=1") == 2
    assert "adelay=2000:all=1" in graph and "adelay=4610:all=1" in graph


@needs_ffmpeg
def test_peak_offset_finds_a_whoosh_swell(tmp_path):
    t = np.arange(int(0.9 * RATE)) / RATE
    swell = np.sin(np.pi * t / 0.9) ** 4 * np.sin(2 * np.pi * 700 * t) * 0.5  # peaks at 0.45 s
    x = np.concatenate([np.zeros(int(0.05 * RATE)), swell]).astype(np.float32)  # 50 ms of silence first
    write_wav(CONFIG, x, RATE, tmp_path / "whoosh.wav")
    # Measured from the first audible sample (what silenceremove trims to): the sin^4 swell
    # only passes -50 dBFS ~0.08 s in, so its peak is ~0.37 s after that.
    assert mix.peak_offset(tmp_path / "whoosh.wav") == pytest.approx(0.37, abs=0.03)
    (tmp_path / "whoosh.wav").rename(tmp_path / "whoosh-a.wav")
    cues, _ = mix.resolve_sfx({"sfx": [{"at": 3.0, "sound": "whoosh"}, {"at": 4.0, "sound": "pop"}]}, PIECES, tmp_path)
    assert cues[0].lead == pytest.approx(0.37, abs=0.03)


@needs_ffmpeg
def test_short_effects_measure_when_padded(tmp_path):
    tick = (0.5 * np.sin(2 * np.pi * 2400 * np.arange(int(0.05 * RATE)) / RATE)).astype(np.float32)
    write_wav(CONFIG, tick, RATE, tmp_path / "tick.wav")
    assert mix.measure(CONFIG, tmp_path / "tick.wav")["max_momentary"] < -70  # a 50 ms file can't fill 400 ms
    padded = mix.measure(CONFIG, tmp_path / "tick.wav", pad=mix.SFX_PAD)["max_momentary"]
    assert -40 < padded < -10


@needs_ffmpeg
def test_level_cues_sets_effects_relative_to_the_voice(tmp_path):
    t = np.arange(4 * RATE) / RATE
    voice = (0.05 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    write_wav(CONFIG, voice, RATE, tmp_path / "v.wav")
    cut = tmp_path / "cut.mov"
    subprocess.run([CONFIG.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=4", "-i", str(tmp_path / "v.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "pcm_s24le", "-shortest", str(cut)], check=True)
    loud = (0.9 * np.sin(2 * np.pi * 900 * np.arange(int(0.1 * RATE)) / RATE)).astype(np.float32)
    write_wav(CONFIG, loud, RATE, tmp_path / "pop.wav")
    cues = [mix.Cue(tmp_path / "pop.wav", "pop", 1.0, -14), mix.Cue(tmp_path / "pop.wav", "pop", 2.0, -6)]
    voice_lufs = mix.level_cues(CONFIG, tmp_path, cut, 4.0, cues)
    file_peak = mix.measure(CONFIG, tmp_path / "pop.wav", pad=mix.SFX_PAD)["max_momentary"]
    assert cues[0].volume_db == pytest.approx(voice_lufs - 14 - file_peak, abs=0.01)
    assert cues[1].volume_db - cues[0].volume_db == pytest.approx(8, abs=0.01)
    assert cues[0].volume_db < -30  # big cuts are allowed; only boosts are capped
    quiet = (0.002 * np.sin(2 * np.pi * 900 * np.arange(int(0.1 * RATE)) / RATE)).astype(np.float32)
    write_wav(CONFIG, quiet, RATE, tmp_path / "faint.wav")
    faint = [mix.Cue(tmp_path / "faint.wav", "pop", 1.0, 0)]
    mix.level_cues(CONFIG, tmp_path, cut, 4.0, faint)
    assert faint[0].volume_db <= mix.MAX_SFX_BOOST


# Loudness

@needs_ffmpeg
def test_to_target_hits_minus_14_with_peaks_under_minus_1(tmp_path):
    # Speech-like: a harmonic tone in syllable-rate bursts with pauses, quiet like a raw take
    # (peaks ~25 dB under full scale, ~13 dB between loudness and peaks).
    t = np.arange(8 * RATE) / RATE
    tone = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((180, 360, 540, 900), start=1))
    env = np.sin(2 * np.pi * 4 * t) ** 2 * (np.sin(2 * np.pi * 0.6 * t) > -0.3)
    x = (0.03 * tone * env).astype(np.float32)
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    write_wav(CONFIG, x, RATE, src)
    stats = mix.to_target(CONFIG, src, dst)
    assert abs(stats["lufs"] - mix.TARGET_LUFS) <= 1.0
    assert stats["true_peak"] <= mix.TARGET_TP


@needs_ffmpeg
def test_measure_reports_momentary_peak(tmp_path):
    x = np.zeros(4 * RATE, np.float32)
    x[RATE:RATE + RATE // 2] = 0.3 * np.sin(2 * np.pi * 440 * np.arange(RATE // 2) / RATE)
    write_wav(CONFIG, x, RATE, tmp_path / "blip.wav")
    m = mix.measure(CONFIG, tmp_path / "blip.wav")
    assert m["max_momentary"] > m["lufs"] - 1  # a short blip: its loudest moment isn't diluted


# End to end

@needs_ffmpeg
def test_render_mixes_sfx_and_music_and_records_assets(clip, tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    for d in ("SFX", "Music"):
        (root / "Tools" / d).mkdir(parents=True)
    ff = CONFIG.ffmpeg
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=f=900:d=0.1", str(root / "Tools/SFX/pop.wav")], check=True)
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=f=220:d=1", str(root / "Tools/Music/bed.wav")], check=True)
    (root / "Tools/SFX/sources.json").write_text(json.dumps({"pop.wav": {"source": "test", "license": "CC0"}}))
    monkeypatch.setenv("SIMPLIFY_ROOT", str(root))
    assert cli.main(["ingest", str(clip)]) == 0
    work = root / "Work" / "IMG_0001"
    (work / "silences.json").write_text(json.dumps({"silences": []}))
    plan = {"version": 1, "take_id": "IMG_0001", "keep": [{"in": 0.0, "out": 1.9}], "captions": [],
            "sfx": [{"at": 0.5, "sound": "pop", "gain_db": -20}],
            "music": {"youtube": True, "track": "bed.wav", "gain_db": -24}}
    (work / "plan.json").write_text(json.dumps(plan))

    assert cli.main(["render", "IMG_0001", "--proxy"]) == 0
    out = capsys.readouterr().out
    assets = json.loads((work / "assets.json").read_text())
    assert assets["sfx"] == [{"file": "pop.wav", "sound": "pop", "cues": [0.5], "source": "test", "license": "CC0",
                              "ai_generated": None}]
    assert assets["music"] == {"file": "bed.wav", "source": None, "license": None, "ai_generated": None}
    assert "bed.wav: no source/license" in out  # the music bed's license isn't recorded
    loud = json.loads((work / "audio_mix.json").read_text())["loudness"]
    for name in ("nomusic", "yt"):
        assert abs(loud[name]["lufs"] - mix.TARGET_LUFS) <= 1.0
        assert loud[name]["true_peak"] <= mix.TARGET_TP
        assert (work / f"mix_{name}.wav").is_file()
    delivered = mix.measure(CONFIG, work / "render_proxy.mp4")
    assert abs(delivered["lufs"] - mix.TARGET_LUFS) <= 1.0


@needs_ffmpeg
def test_level_music_sets_the_bed_relative_to_the_voice(tmp_path):
    t = np.arange(3 * RATE) / RATE
    loud_bed = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)  # mastered loud
    write_wav(CONFIG, loud_bed, RATE, tmp_path / "bed.wav")
    bed_lufs = mix.measure(CONFIG, tmp_path / "bed.wav")["lufs"]
    gain = mix.level_music(CONFIG, tmp_path / "bed.wav", -24, voice_lufs=-35.0)
    assert bed_lufs + gain == pytest.approx(-59.0, abs=0.05)  # 24 LU under a -35 LUFS voice
