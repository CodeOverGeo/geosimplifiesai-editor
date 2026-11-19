import pytest

from simplify import doctor
from simplify.config import FIXTURE_NAME, load_config
from simplify.doctor import Status


@pytest.fixture
def config(tmp_path):
    c = load_config({"SIMPLIFY_ROOT": str(tmp_path)})
    c.ensure_dirs()
    return c


def test_ffmpeg_missing_has_fix(config):
    r = doctor.check_ffmpeg(config, which=lambda name: None)
    assert r.status is Status.FAIL
    assert "brew install ffmpeg-full" in r.line()


def test_ffmpeg_without_libass_fails(config, monkeypatch):
    monkeypatch.setattr(doctor, "_run", lambda cmd: " .. null  V->V  Pass the source.\n")
    r = doctor.check_ffmpeg(config, which=lambda name: f"/bin/{name}")
    assert r.status is Status.FAIL and "libass" in r.detail


def test_ffmpeg_with_libass_ok(config, monkeypatch):
    out = "ffmpeg version 9.0.2 Copyright (c)\n .. subtitles  V->V  Render text subtitles.\n"
    monkeypatch.setattr(doctor, "_run", lambda cmd: out)
    r = doctor.check_ffmpeg(config, which=lambda name: f"/bin/{name}")
    assert r.status is Status.OK and r.detail.startswith("9.0.2")


def test_whisper_found_under_either_name():
    r = doctor.check_whisper(which=lambda n: "/bin/whisper-cpp" if n == "whisper-cpp" else None)
    assert r.status is Status.OK


def test_whisper_missing():
    assert doctor.check_whisper(which=lambda n: None).status is Status.FAIL


def test_whisper_model(config):
    assert doctor.check_whisper_model(config).status is Status.FAIL
    config.whisper_model_path.write_bytes(b"\0" * 2_000_000)
    assert doctor.check_whisper_model(config).status is Status.OK


def test_fonts_found_in_tools_fonts(config):
    for name in ["Fraunces-VariableFont.ttf", "InterVariable.ttf", "JetBrainsMono-Regular.ttf"]:
        (config.fonts / name).touch()
    results = doctor.check_fonts(config, system_dirs=[])
    assert [r.status for r in results] == [Status.OK] * 3


def test_fonts_missing_one_line_each(config):
    results = doctor.check_fonts(config, system_dirs=[])
    assert len(results) == 3
    assert all(r.status is Status.FAIL and "\n" not in r.line() for r in results)


def test_sfx_needs_audio(config):
    (config.sfx / "notes.txt").touch()
    assert doctor.check_sfx(config).status is Status.FAIL
    (config.sfx / "pop.wav").touch()
    assert doctor.check_sfx(config).status is Status.OK


def test_fixture_warns_not_fails(config):
    assert doctor.check_fixture(config).status is Status.WARN
    (config.root / FIXTURE_NAME).touch()
    r = doctor.check_fixture(config)
    assert r.status is Status.WARN and "move it into" in r.fix
    (config.raw / FIXTURE_NAME).touch()
    assert doctor.check_fixture(config).status is Status.OK


def test_exit_code_ignores_warnings(config, monkeypatch, capsys):
    ok = doctor.Result("x", Status.OK, "fine")
    warn = doctor.Result("y", Status.WARN, "meh", "do a thing")
    monkeypatch.setattr(doctor, "collect", lambda c: [ok, warn])
    assert doctor.run_doctor(config) == 0
    fail = doctor.Result("z", Status.FAIL, "broken", "fix it")
    monkeypatch.setattr(doctor, "collect", lambda c: [ok, fail])
    assert doctor.run_doctor(config) == 1
    assert "Fix: fix it" in capsys.readouterr().out
