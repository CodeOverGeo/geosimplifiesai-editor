from pathlib import Path

from simplify.config import DEFAULT_ROOT, DEFAULT_WHISPER_MODEL, load_config


def test_defaults():
    c = load_config({})
    assert c.root == DEFAULT_ROOT
    assert c.whisper_model == DEFAULT_WHISPER_MODEL


def test_env_overrides(tmp_path):
    c = load_config({"SIMPLIFY_ROOT": str(tmp_path), "SIMPLIFY_WHISPER_MODEL": "ggml-small.en.bin"})
    assert c.root == tmp_path
    assert c.whisper_model_path == tmp_path / "Tools" / "ggml-small.en.bin"


def test_ffmpeg_prefers_ffmpeg_full(tmp_path):
    assert load_config({}, ffmpeg_full_dirs=[tmp_path]).ffmpeg == "ffmpeg"
    (tmp_path / "ffmpeg").touch()
    c = load_config({}, ffmpeg_full_dirs=[tmp_path])
    assert c.ffmpeg == str(tmp_path / "ffmpeg") and c.ffprobe == str(tmp_path / "ffprobe")


def test_ffmpeg_dir_env_wins(tmp_path):
    (tmp_path / "ffmpeg").touch()
    c = load_config({"SIMPLIFY_FFMPEG_DIR": "/opt/x"}, ffmpeg_full_dirs=[tmp_path])
    assert c.ffmpeg == "/opt/x/ffmpeg"


def test_tilde_expands():
    assert load_config({"SIMPLIFY_ROOT": "~/x"}).root == Path.home() / "x"


def test_ensure_dirs_creates_missing_once(tmp_path):
    c = load_config({"SIMPLIFY_ROOT": str(tmp_path)})
    created = c.ensure_dirs()
    rel = {str(p.relative_to(tmp_path)) for p in created}
    assert rel == {"Raw", "Tools/SFX", "Tools/Music", "Tools/Fonts", "Exports", "Work"}
    assert c.ensure_dirs() == []
