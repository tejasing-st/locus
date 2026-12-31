import subprocess

from locus.embed import HashingEmbedder
from locus.indexer import discover_files, index_repo
from locus.store import Store, find_index, index_path


class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


def test_first_index_stores_everything(repo):
    store = Store(index_path(repo))
    stats = index_repo(repo, store, HashingEmbedder())
    assert stats.added == 3 and stats.updated == 0 and stats.removed == 0
    counts = store.counts()
    assert counts["files"] == 3
    assert counts["symbols"] == 18
    assert counts["calls"] > 0
    assert (repo / ".locus" / ".gitignore").read_text() == "*\n"


def test_reindex_only_touches_changed_files(repo):
    store = Store(index_path(repo))
    emb = CountingEmbedder()
    index_repo(repo, store, emb)
    emb.embedded = 0

    stats = index_repo(repo, store, emb)
    assert (stats.added, stats.updated, stats.removed, stats.unchanged) == (0, 0, 0, 3)
    assert emb.embedded == 0

    (repo / "gateway.py").write_text("def only_one():\n    pass\n")
    (repo / "users.py").unlink()
    (repo / "new.py").write_text("def brand_new():\n    '''Hi.'''\n")
    stats = index_repo(repo, store, emb)
    assert (stats.added, stats.updated, stats.removed, stats.unchanged) == (1, 1, 1, 1)
    assert emb.embedded == 2  # only_one + brand_new

    names = {r[0] for r in store.conn.execute("SELECT name FROM symbols")}
    assert "only_one" in names and "brand_new" in names
    assert "StripeGateway" not in names and "hash_password" not in names
    # The full-text index must not keep rows for deleted symbols.
    fts_rows = store.conn.execute("SELECT COUNT(*) FROM symbols_fts").fetchone()[0]
    assert fts_rows == store.counts()["symbols"]


def test_model_change_forces_rebuild(repo):
    store = Store(index_path(repo))
    index_repo(repo, store, HashingEmbedder())
    other = CountingEmbedder()
    other.name = "other-model"
    index_repo(repo, store, other)
    assert other.embedded == 18
    assert store.get_meta("model") == "other-model"


def test_discovery_respects_gitignore_and_skip_dirs(repo):
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / ".venv" / "lib" / "x.py").write_text("def vendored(): pass\n")
    (repo / "generated").mkdir()
    (repo / "generated" / "g.py").write_text("def gen(): pass\n")
    assert "generated/g.py" in discover_files(repo)
    assert not any(p.startswith(".venv") for p in discover_files(repo))

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("generated/\n")
    files = discover_files(repo)
    assert "generated/g.py" not in files
    assert "billing.py" in files  # untracked but not ignored


def test_find_index_walks_up(repo, store):
    sub = repo / "pkg" / "deep"
    sub.mkdir(parents=True)
    assert find_index(sub) == repo.resolve()


def test_call_graph(store):
    (sid,) = store.conn.execute(
        "SELECT id FROM symbols WHERE qualname = 'DunningScheduler.reattempt_charge'"
    ).fetchone()
    resolved, external = store.callees(sid)
    assert {s.qualname for s in resolved} == {
        "StripeGateway.charge", "backoff_seconds", "mark_invoice_uncollectible",
    }
    assert "sleep" in external

    (bid,) = store.conn.execute("SELECT id FROM symbols WHERE name = 'backoff_seconds'").fetchone()
    assert [s.qualname for s in store.callers(bid)] == ["DunningScheduler.reattempt_charge"]
