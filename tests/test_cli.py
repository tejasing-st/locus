import json

from locus.cli import main


def test_end_to_end(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    assert main(["index", "--model", "hash"]) == 0
    assert main(["index"]) == 0  # reuses the index's model; nothing changed
    assert "3 unchanged" in capsys.readouterr().err

    assert main(["status"]) == 0
    assert "Symbols: 18" in capsys.readouterr().out

    assert main(["search", "reattempt_charge", "--json", "--graph", "-n", "1"]) == 0
    (hit,) = json.loads(capsys.readouterr().out)
    assert hit["qualname"] == "DunningScheduler.reattempt_charge"
    assert hit["start_line"] == 16
    assert {c["qualname"] for c in hit["callees"]} >= {"backoff_seconds"}

    assert main(["search", "invoice", "--code", "--explain", "--graph"]) == 0
    assert main(["calls", "backoff_seconds"]) == 0
    assert "DunningScheduler.reattempt_charge" in capsys.readouterr().out
    assert main(["calls", "does_not_exist"]) == 1


def test_search_without_index_explains_what_to_do(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["search", "anything"]) == 1
    assert "locus index" in capsys.readouterr().err


def test_symbols_command(repo, capsys):
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / ".venv" / "lib" / "vendored.py").write_text("def vendored(): pass\n")
    assert main(["symbols", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "DunningScheduler.reattempt_charge" in out
    assert "vendored" not in out
    assert main(["symbols", str(repo / "gateway.py")]) == 0
    assert "StripeGateway.charge" in capsys.readouterr().out
    assert main(["symbols", str(repo / "missing")]) == 2


def test_output_is_not_treated_as_rich_markup(tmp_path, monkeypatch, capsys):
    """Type hints and docstrings contain [brackets]; they must print verbatim."""
    repo = tmp_path / "markup"
    (repo / "[weird]dir").mkdir(parents=True)
    (repo / "[weird]dir" / "m.py").write_text(
        "def typed(x: list[int]) -> dict[str, int]:\n"
        "    '''Return counts as dict[str, int]; close [/bold] and [/] tags.'''\n"
        "    return helper(x)\n\n"
        "def helper(x):\n"
        "    return typed(x)\n"
    )
    monkeypatch.chdir(repo)
    assert main(["index", "--model", "hash"]) == 0
    capsys.readouterr()

    assert main(["search", "typed", "-n", "1", "--graph", "--explain"]) == 0
    out = capsys.readouterr().out
    assert "def typed(x: list[int]) -> dict[str, int]" in out
    assert "close [/bold] and [/] tags" in out
    assert "[weird]dir/m.py:1" in out

    assert main(["symbols", "."]) == 0
    assert "dict[str, int]; close [/bold]" in capsys.readouterr().out
    assert main(["calls", "typed"]) == 0
    assert "[weird]dir/m.py" in capsys.readouterr().out
    assert main(["status"]) == 0


def test_corrupt_index_gives_advice_and_rebuild_recovers(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    assert main(["index", "--model", "hash"]) == 0
    (repo / ".locus" / "index.db").write_bytes(b"this is not a sqlite database" * 100)
    capsys.readouterr()

    assert main(["search", "charge"]) == 1
    err = capsys.readouterr().err
    assert "locus index --rebuild" in err and "Traceback" not in err

    assert main(["index", "--model", "hash", "--rebuild"]) == 0
    assert main(["search", "charge", "-n", "1"]) == 0


def test_unknown_model_is_a_clear_error(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    assert main(["index", "--model", "nope/not-a-model"]) == 1
    err = capsys.readouterr().err
    assert "Unknown embedding model 'nope/not-a-model'" in err


def test_unexpected_errors_are_summarised(repo, monkeypatch, capsys):
    import locus.cli as cli

    def boom(*_a, **_k):
        raise ValueError("kaboom")

    monkeypatch.chdir(repo)
    monkeypatch.setattr(cli, "index_repo", boom)
    assert main(["index", "--model", "hash"]) == 1
    err = capsys.readouterr().err
    assert "ValueError: kaboom" in err and "LOCUS_DEBUG=1" in err

    monkeypatch.setenv("LOCUS_DEBUG", "1")
    import pytest

    with pytest.raises(ValueError):
        main(["index", "--model", "hash"])
