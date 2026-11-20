import copy
import json
from pathlib import Path

import pytest

from simplify import cli
from simplify.plan_check import check_plan, load_and_check, wrap
from simplify.timeline import cut_duration, trimmed_pauses

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "IMG_6157"
PLAN = json.loads((FIXTURE / "plan.json").read_text())
TRANSCRIPT = json.loads((FIXTURE / "transcript.json").read_text())
SILENCES = json.loads((FIXTURE / "silences.json").read_text())["silences"]


def run(plan, **kw):
    kw.setdefault("transcript", TRANSCRIPT)
    kw.setdefault("silences", SILENCES)
    issues, _ = check_plan(plan, **kw)
    return [i for i in issues if i.level == "error"], [i for i in issues if i.level == "warn"]


def broken(mutate):
    plan = copy.deepcopy(PLAN)
    mutate(plan)
    return run(plan)


def test_fixture_plan_has_no_errors():
    errors, warns = run(PLAN)
    assert errors == []
    # No font passed: line counts are estimated (and say so). Length is about 40 s, flagged.
    assert [w.where for w in warns] == ["captions", "length"]


def test_fixture_plan_cuts_both_restarts():
    keeps = PLAN["keep"]
    kept = lambda t: any(k["in"] <= t <= k["out"] for k in keeps)  # noqa: E731
    assert not kept(27.30) and not kept(35.0)  # first try at the meeting example
    assert not kept(53.72)  # "Agent can misread a step" false start
    assert kept(39.81) and kept(57.04)  # the retakes
    assert keeps[0]["in"] <= 1.98 < keeps[0]["in"] + 0.25  # starts on "What's"


def test_cli_validates_fixture_folder(capsys):
    assert cli.main(["plan-check", str(FIXTURE)]) == 0
    assert "0 error(s)" in capsys.readouterr().out


def test_schema_errors_name_the_field():
    errors, _ = broken(lambda p: p["captions"][2].pop("start"))
    assert [(e.where, e.message) for e in errors] == [("captions[2]", "'start' is a required property")]


def test_unknown_field_rejected():
    errors, _ = broken(lambda p: p["keep"][0].update(begin=1.0))
    assert errors[0].where == "keep[0]" and "begin" in errors[0].message


def test_overlay_needs_box_unless_fullscreen():
    errors, _ = broken(lambda p: p["overlays"][0].pop("box"))
    assert "fullscreen" in errors[0].message


def test_caption_word_count():
    errors, _ = broken(lambda p: p["captions"][0].update(text="What's an AI agent anyway, really?"))
    assert any(e.where == "captions[0]" and "6 words" in e.message for e in errors)


def test_caption_more_than_two_lines():
    errors, _ = broken(lambda p: p["captions"][0].update(text="Extraordinarily unbelievable superintelligent agents"))
    assert any("wraps to 4 lines" in e.message for e in errors)


def test_highlight_must_be_in_text():
    errors, _ = broken(lambda p: p["captions"][0].update(highlight=["robot"]))
    assert any(e.where == "captions[0].highlight" for e in errors)


def test_caption_in_cut_material():
    errors, _ = broken(lambda p: p["captions"].insert(15, {"start": 30.71, "end": 31.79, "text": "First, it checks your calendar,"}))
    assert any(e.where == "captions[15].start" and "cut material" in e.message for e in errors)


def test_overlapping_captions():
    errors, _ = broken(lambda p: p["captions"][1].update(start=2.5))
    assert any("previous caption" in e.message for e in errors)


def test_overlay_outside_safe_zone():
    errors, _ = broken(lambda p: p["overlays"][0]["box"].update(x=200, y=1400))
    assert any(e.where == "overlays[0].box" and "platform UI" in e.message for e in errors)


def test_keeps_out_of_order():
    errors, _ = broken(lambda p: p["keep"].reverse())
    assert any("in order" in e.message for e in errors)


def test_hook_must_start_on_first_word():
    errors, _ = broken(lambda p: p["keep"][0].update({"in": 0.5}))
    assert any(e.where == "keep[0].in" and "silence" in e.message for e in errors)


def test_keep_cutting_into_a_word_warns():
    _, warns = broken(lambda p: p["keep"][1].update({"in": 39.87}))
    assert any(w.where == "keep[1].in" and "'Say'" in w.message for w in warns)


def test_reveal_off_its_word_warns():
    _, warns = broken(lambda p: p["overlays"][1]["reveals"][2].update(at=45.0))
    assert any("meant to land on 'emails'" in w.message for w in warns)


def test_reveal_outside_overlay_is_error():
    errors, _ = broken(lambda p: p["overlays"][1]["reveals"][0].update(at=39.0))
    assert any("outside the overlay" in e.message for e in errors)


def test_cue_in_trimmed_pause_warns():
    _, warns = broken(lambda p: p["sfx"].append({"at": 47.8, "sound": "pop"}))
    assert any("pause render shortens" in w.message for w in warns)


def test_missing_sfx_files_warn_once_per_sound(tmp_path):
    issues, _ = check_plan(PLAN, transcript=TRANSCRIPT, silences=SILENCES, sfx_dir=tmp_path)
    sfx = [i for i in issues if i.where == "sfx"]
    assert len(sfx) == 5 and all(i.level == "warn" for i in sfx)
    (tmp_path / "tick-01.wav").touch()
    issues, _ = check_plan(PLAN, transcript=TRANSCRIPT, silences=SILENCES, sfx_dir=tmp_path)
    assert not any("tick" in i.message for i in issues)


def test_runs_without_transcript_or_silences():
    errors, warns = run(PLAN, transcript=None, silences=None)
    assert errors == [] and any("silences.json" in w.message for w in warns)


def test_invalid_json_is_readable(tmp_path):
    (tmp_path / "plan.json").write_text('{"version": 1,,}')
    issues, _ = load_and_check(tmp_path)
    assert "not valid JSON: line 1" in issues[0].message


def test_cli_fails_on_errors(tmp_path, capsys):
    plan = copy.deepcopy(PLAN)
    plan["captions"][0]["text"] = "Hi"
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    assert cli.main(["plan-check", str(tmp_path)]) == 1
    assert "1 words" in capsys.readouterr().out


def test_wrap():
    assert wrap("First, it checks your calendar,") == ["First, it checks your", "calendar,"]


def test_pause_trimming_keeps_half_target_each_side():
    keeps = [{"in": 0.0, "out": 10.0}]
    silences = [{"start": 4.0, "end": 6.0}, {"start": 8.0, "end": 8.2}]
    assert trimmed_pauses(keeps, silences, 0.25) == [(4.125, 5.875)]
    assert cut_duration(keeps, silences, 0.25) == pytest.approx(10 - 1.75)
