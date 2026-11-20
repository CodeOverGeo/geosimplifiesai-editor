import pytest

from simplify import cli


def test_every_command_is_wired_up():
    sub = next(a for a in cli.build_parser()._actions if a.dest == "command")
    assert set(sub.choices) == {
        "ingest", "transcribe", "draft-plan", "plan-check", "render", "color-match", "style-test", "export", "prep", "doctor",
    }


def test_no_command_is_an_error():
    with pytest.raises(SystemExit):
        cli.main([])


def test_export_before_ingest_is_a_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    assert cli.main(["export", "IMG_0001"]) == 1
    assert "missing" in capsys.readouterr().err
