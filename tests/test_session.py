import json

import pytest

from simplify import cli, session
from simplify.config import load_config
from simplify.media import MediaError


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    c = load_config({"SIMPLIFY_ROOT": str(tmp_path)})
    c.ensure_dirs()
    return c


def fake_steps(cfg, calls, fail=()):
    """Stand-ins that write the files the real steps write, and log what ran."""
    def ingest(config, arg):
        tid = arg.rsplit("/", 1)[-1].split(".")[0]
        calls.append(("ingest", tid))
        if tid in fail:
            raise MediaError(f"{tid} is broken")
        work = config.work / tid
        work.mkdir(parents=True, exist_ok=True)
        (work / "probe.json").write_text("{}")
        (work / "audio16k.wav").write_text("")
        return {"audio": {"flags": ["dropout at 3.00-3.10s"]} if tid == "B" else {}}

    def transcribe(config, tid):
        calls.append(("transcribe", tid))
        (config.work / tid / "transcript.json").write_text("{}")

    def draft(config, tid, force=False):
        calls.append(("draft", tid))
        (config.work / tid / "plan.json").write_text(json.dumps({"color": {}}))
        return {"length": 47.5, "restarts": [{}], "issues": []}

    return {"ingest": ingest, "transcribe": transcribe, "draft": draft}


def test_prep_runs_every_step_and_reports_each_take(cfg, tmp_path):
    for name in ("A.MOV", "B.MOV", "notes.txt"):
        (cfg.raw / name).write_text("")
    calls = []
    results, _ = session.prep(cfg, [], match_color=False, steps=fake_steps(cfg, calls))
    assert [r.take_id for r in results] == ["A", "B"]  # only videos from Raw/
    assert calls == [("ingest", "A"), ("transcribe", "A"), ("draft", "A"),
                     ("ingest", "B"), ("transcribe", "B"), ("draft", "B")]
    assert results[1].notes == ["dropout at 3.00-3.10s", "1 restart(s) cut"]
    lines = session.prep_lines(results, None)
    assert "47.5 s" in lines[2] and lines[-1].startswith("2 take(s), 0 failed")


def test_prep_skips_done_steps_and_never_redrafts_without_asking(cfg):
    (cfg.raw / "A.MOV").write_text("")
    calls = []
    steps = fake_steps(cfg, calls)
    session.prep(cfg, [], match_color=False, steps=steps)
    reviewed = cfg.work / "A" / "plan.json"
    reviewed.write_text('{"reviewed": true}')
    calls.clear()
    results, _ = session.prep(cfg, [], match_color=False, steps=steps)
    assert calls == [] and results[0].steps == ["ingest (done)", "transcribe (done)", "draft (plan exists)"]
    session.prep(cfg, [], force=True, match_color=False, steps=steps)
    assert ("ingest", "A") in calls and ("draft", "A") not in calls  # --force redoes media steps only
    assert json.loads(reviewed.read_text()) == {"reviewed": True}
    session.prep(cfg, [], redraft=True, match_color=False, steps=steps)
    assert ("draft", "A") in calls


def test_prep_keeps_going_after_a_failed_take(cfg):
    for name in ("A.MOV", "B.MOV"):
        (cfg.raw / name).write_text("")
    calls = []
    results, _ = session.prep(cfg, [], match_color=False, steps=fake_steps(cfg, calls, fail={"A"}))
    assert results[0].error == "A is broken" and results[1].error is None
    assert ("draft", "B") in calls
    assert "FAILED" in "\n".join(session.prep_lines(results, None))


def test_color_match_writes_only_into_new_drafts(cfg, monkeypatch):
    for tid in ("A", "B"):
        (cfg.work / tid).mkdir(parents=True)
        (cfg.work / tid / "plan.json").write_text(json.dumps({"color": {"exposure": 0}}))
    fake = {"reference": {"luma_median": 0.1}, "takes": {t: {"suggested": {"temperature": -0.4}} for t in ("A", "B")}}
    import simplify.color
    monkeypatch.setattr(simplify.color, "color_match", lambda config, ids, write=False: fake)
    result = session.match_session_color(cfg, ["A", "B"], drafted=["B"])
    assert json.loads((cfg.work / "A" / "plan.json").read_text())["color"] == {"exposure": 0}
    assert json.loads((cfg.work / "B" / "plan.json").read_text())["color"] == {"exposure": 0, "temperature": -0.4}
    assert result["written_to"] == ["B"]


def test_export_many_summarizes_and_survives_failures(cfg):
    class Res(dict):
        pass

    from pathlib import Path

    from simplify.export import Check

    def fake_export(config, tid):
        if tid == "bad":
            raise MediaError("plan.json has 2 error(s)")
        return {"stats": {"nomusic": {"duration": 48.2, "lufs": -14.1, "true_peak": -1.9}},
                "fails": [Check("yt: loudness", "FAIL", "x")] if tid == "loud" else [],
                "warns": [], "report": Path(f"{tid}_qa.md")}
    rows = session.export_many(cfg, ["A", "loud", "bad"], export_fn=fake_export)
    text = "\n".join(session.export_lines(rows))
    row_a = next(l for l in text.splitlines() if l.startswith("A "))
    assert row_a.split()[:3] == ["A", "ready", "48.2"]
    assert "NOT READY" in text and "yt: loudness" in text
    assert "FAILED" in text and "plan.json has 2 error(s)" in text
    assert text.endswith("1 of 3 ready in Exports/.")


def test_takes_with_plans(cfg):
    for tid, has_plan in (("A", True), ("B", False), ("C", True)):
        (cfg.work / tid).mkdir(parents=True)
        if has_plan:
            (cfg.work / tid / "plan.json").write_text("{}")
    assert session.takes_with_plans(cfg) == ["A", "C"]


def test_cli_errors_are_clear(cfg, capsys):
    assert cli.main(["export"]) == 1
    assert "--all" in capsys.readouterr().err
    assert cli.main(["export", "--all"]) == 1
    assert "no plans in Work/" in capsys.readouterr().err
    assert cli.main(["prep"]) == 1
    assert "none in" in capsys.readouterr().err
