import shutil
import subprocess

import pytest

from simplify.config import load_config

CONFIG = load_config()
needs_ffmpeg = pytest.mark.skipif(shutil.which(CONFIG.ffmpeg) is None, reason="ffmpeg not installed")


@pytest.fixture
def clip(tmp_path):
    """A tiny iPhone-like take: landscape pixels with a -90 rotation flag (so it plays
    vertical), stereo with ch2 6 dB under ch1, 2 s at 30 fps."""
    flat, out = tmp_path / "flat.mov", tmp_path / "IMG_0001.MOV"
    subprocess.run([
        CONFIG.ffmpeg, "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=2",
        "-f", "lavfi", "-i", "sine=f=220:d=2:sample_rate=48000",
        "-filter_complex",
        "[1]asplit[a][b];[a]volume=0.5[l];[b]volume=0.25[r];[l][r]join=inputs=2:channel_layout=stereo[aout]",
        "-map", "0:v", "-map", "[aout]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(flat),
    ], check=True)
    rotate = subprocess.run([
        CONFIG.ffmpeg, "-v", "error", "-y", "-display_rotation:v:0", "-90", "-i", str(flat), "-c", "copy", str(out),
    ])
    if rotate.returncode != 0:  # ffmpeg before 6.0: the older rotate tag gives the same display matrix
        subprocess.run([
            CONFIG.ffmpeg, "-v", "error", "-y", "-i", str(flat), "-c", "copy", "-metadata:s:v:0", "rotate=-90", str(out),
        ], check=True)
    return out
