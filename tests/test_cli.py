import pytest

from simplify import cli


@pytest.mark.parametrize(
    "argv",
    [
        ["ingest", "IMG_6157.MOV"],
        ["transcribe", "IMG_6157"],
        ["plan-check", "IMG_6157"],
        ["render", "IMG_6157", "--proxy"],
        ["color-match", "A", "B"],
        ["export", "IMG_6157"],
    ],
)
def test_stubs_point_at_their_issue(argv, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SIMPLIFY_ROOT", str(tmp_path))
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert f"issue #{cli.STUBS[argv[0]]}" in err
    assert (tmp_path / "Work").is_dir()


def test_no_command_is_an_error():
    with pytest.raises(SystemExit):
        cli.main([])
