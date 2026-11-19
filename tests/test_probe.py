import copy

from simplify.probe import summarize

# Trimmed ffprobe output of the fixture IMG_6157.MOV.
IPHONE = {
    "format": {"duration": "72.235000", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
    "streams": [
        {
            "codec_type": "video", "codec_name": "hevc", "profile": "Main",
            "width": 3840, "height": 2160, "r_frame_rate": "30/1", "avg_frame_rate": "433400/14447",
            "pix_fmt": "yuv420p", "color_space": "bt709", "color_transfer": "bt709",
            "color_primaries": "bt709", "color_range": "tv",
            "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}],
        },
        {"codec_type": "audio", "codec_name": "aac", "channels": 2, "channel_layout": "stereo", "sample_rate": "48000"},
        {"codec_type": "data"},
    ],
}


def test_iphone_take_is_vertical_bt709_with_no_warnings():
    p = summarize(IPHONE, "IMG_6157.MOV", "IMG_6157")
    v = p["video"]
    assert (v["display_width"], v["display_height"], v["orientation"]) == (2160, 3840, "vertical")
    assert v["rotation"] == -90 and v["bt709"] and v["fps"] == 30.0
    assert v["variable_frame_rate"] is False  # 29.9986 avg is within tolerance
    assert p["duration"] == 72.235
    assert p["audio"]["channels"] == 2
    assert p["warnings"] == []


def test_unrotated_landscape_warns():
    info = copy.deepcopy(IPHONE)
    info["streams"][0]["side_data_list"] = []
    p = summarize(info, "x", "x")
    assert p["video"]["orientation"] == "horizontal"
    assert any("not vertical" in w for w in p["warnings"])


def test_hdr_and_wrong_fps_warn():
    info = copy.deepcopy(IPHONE)
    info["streams"][0].update(color_transfer="arib-std-b67", color_primaries="bt2020", r_frame_rate="60/1")
    p = summarize(info, "x", "x")
    assert not p["video"]["bt709"]
    assert any("BT.709" in w for w in p["warnings"])
    assert any("not 30" in w for w in p["warnings"])


def test_mono_audio_warns_no_safety_track():
    info = copy.deepcopy(IPHONE)
    info["streams"][1]["channels"] = 1
    assert any("safety track" in w for w in summarize(info, "x", "x")["warnings"])
