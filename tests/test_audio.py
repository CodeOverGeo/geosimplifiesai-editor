import numpy as np
import pytest

from simplify import audio

RATE = 48_000


def tone(seconds, amp, freq=220.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def room(seconds, amp=3e-4, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * amp).astype(np.float32)


def stereo(ch1, gain_db=-6.0):
    return np.stack([ch1, ch1 * 10 ** (gain_db / 20)], axis=1)


def test_clean_take_has_nothing_flagged():
    ch1 = np.concatenate([tone(1, 0.3), room(0.5), tone(1, 0.3)])
    r = audio.analyze(stereo(ch1), RATE)
    assert r["clipped"] == [] and r["dropouts"] == [] and r["flags"] == []
    assert r["ch2_gain_db"] == pytest.approx(6.0, abs=0.05)
    assert r["main_channel"] == 1 and r["safety_channel"] == 2


def test_clipping_on_ch1_found_and_ch2_is_clean():
    ch1 = np.concatenate([tone(1, 0.3), np.clip(tone(0.2, 2.0), -1, 1), tone(1, 0.3)])
    r = audio.analyze(stereo(ch1, gain_db=-12), RATE)
    [span] = r["clipped"]
    assert span["start"] == pytest.approx(1.0, abs=0.03)
    assert span["end"] == pytest.approx(1.2, abs=0.03)
    assert span["ch2_clean"] is True
    assert r["flags"] == []


def test_clipping_on_both_channels_is_flagged():
    clipped = np.clip(tone(0.2, 2.0), -1, 1)
    x = np.stack([np.concatenate([tone(1, 0.3), clipped]), np.concatenate([tone(1, 0.15), clipped])], axis=1)
    r = audio.analyze(x, RATE)
    assert r["clipped"][0]["ch2_clean"] is False
    assert any("both clip" in f for f in r["flags"])


def test_dropout_mid_speech_is_flagged():
    ch1 = np.concatenate([tone(1, 0.3), np.zeros(int(0.1 * RATE), np.float32), tone(1, 0.3)])
    r = audio.analyze(stereo(ch1), RATE)
    [d] = r["dropouts"]
    assert d["start"] == pytest.approx(1.0, abs=0.02) and d["end"] == pytest.approx(1.1, abs=0.02)
    assert d["ch2_has_audio"] is False
    assert any("dropout" in f for f in r["flags"])


def test_pause_with_room_tone_is_not_a_dropout():
    ch1 = np.concatenate([tone(1, 0.3), room(0.6), tone(1, 0.3)])
    assert audio.find_dropouts(ch1, RATE) == []


def test_silence_at_start_is_not_mid_speech():
    ch1 = np.concatenate([np.zeros(RATE // 2, np.float32), tone(1, 0.3)])
    assert audio.find_dropouts(ch1, RATE) == []


def test_mono_take_flags_missing_safety_track():
    r = audio.analyze(tone(1, 0.3)[:, None], RATE)
    assert r["safety_channel"] is None and r["ch2_gain_db"] is None
    assert any("no safety track" in f for f in r["flags"])
