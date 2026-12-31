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
