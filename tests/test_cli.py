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
    assert main(["symbols", str(repo)]) == 0
    assert "DunningScheduler.reattempt_charge" in capsys.readouterr().out
