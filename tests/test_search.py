import os
import shutil

import pytest

from locus.embed import DEFAULT_MODEL, get_embedder
from locus.indexer import index_repo
from locus.search import exact_targets, search
from locus.store import Store, index_path
from locus.text import query_terms, split_identifier


def _names(hits):
    return [h.symbol.qualname for h in hits]


def test_split_identifier_and_query_terms():
    assert split_identifier("retryFailedPayment_v2") == ["retry", "failed", "payment", "v2"]
    assert split_identifier("HTTPServer") == ["http", "server"]
    assert query_terms("where do we retry failed payments?") == ["retry", "failed", "payments"]


def test_exact_targets():
    assert exact_targets("reattempt_charge") == ({"reattempt_charge"}, set())
    assert exact_targets("where is DunningScheduler used") == ({"dunningscheduler"}, set())
    assert exact_targets("progress bar remaining") == (set(), set())
    assert exact_targets("Console.print") == (set(), {"console.print"})
    assert exact_targets("what does `charge` do") == ({"charge"}, set())


def test_qual_matches_respects_dot_boundary():
    from locus.search import _qual_matches

    assert _qual_matches("Console.print", "console.print")
    assert _qual_matches("Outer.Console.print", "console.print")
    assert not _qual_matches("MyConsole.print", "console.print")


def test_exact_name_wins(store, embedder):
    hits = search(store, embedder, "mark_invoice_uncollectible")
    assert hits[0].symbol.qualname == "mark_invoice_uncollectible"
    assert "exact name" in hits[0].reasons


def test_dotted_query_matches_qualified_name_only(store, embedder):
    hits = search(store, embedder, "StripeGateway.charge")
    assert hits[0].symbol.qualname == "StripeGateway.charge"
    assert all("exact name" not in h.reasons for h in hits[1:])


def test_keyword_retrieval_uses_identifier_subwords(store, embedder):
    # "uncollectible" only appears inside an identifier, never as a plain word.
    hits = search(store, embedder, "invoices that are uncollectible", k=3)
    assert "mark_invoice_uncollectible" in _names(hits)


def test_filters(store, embedder):
    hits = search(store, embedder, "charge", kinds={"class"})
    assert hits and all(h.symbol.kind == "class" for h in hits)
    hits = search(store, embedder, "charge", path_glob="gateway.py")
    assert hits and all(h.symbol.path == "gateway.py" for h in hits)


def test_no_tests_filter(repo, embedder):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_billing.py").write_text(
        "def test_reattempt_charge_retries():\n    '''Charge retries.'''\n"
    )
    store = Store(index_path(repo))
    index_repo(repo, store, embedder)
    assert any(h.symbol.path.startswith("tests/") for h in search(store, embedder, "charge"))
    hits = search(store, embedder, "charge", include_tests=False)
    assert hits and not any(h.symbol.path.startswith("tests/") for h in hits)


def test_empty_query(store, embedder):
    assert search(store, embedder, "   ") == []


@pytest.mark.skipif(not os.environ.get("LOCUS_MODEL_TESTS"), reason="set LOCUS_MODEL_TESTS=1")
def test_real_model_finds_code_grep_cannot(tmp_path):
    """The headline use case: no symbol or comment says 'retry' or 'payment'."""
    from pathlib import Path

    src = Path(__file__).parent / "fixtures" / "payments_app"
    repo = tmp_path / "r"
    shutil.copytree(src, repo)
    store = Store(index_path(repo))
    emb = get_embedder(DEFAULT_MODEL)
    index_repo(repo, store, emb)
    hits = search(store, emb, "where do we retry failed payments?", k=3)
    assert hits[0].symbol.qualname == "DunningScheduler.reattempt_charge"


def test_filters_do_not_starve_keyword_retrieval(tmp_path, embedder):
    """A narrow --path must still get keyword matches, even when hundreds of
    stronger matches elsewhere would fill a global top-N."""
    repo = tmp_path / "big"
    repo.mkdir()
    noisy = "".join(
        f"def refund_charge_{i}():\n    '''Refund the charge; refund charge refund.'''\n\n"
        for i in range(500)
    )
    (repo / "noisy.py").write_text(noisy)
    (repo / "quiet.py").write_text("def settle():\n    '''Settle a refund once.'''\n")
    store = Store(index_path(repo))
    index_repo(repo, store, embedder)

    hits = search(store, embedder, "refund", path_glob="quiet.py")
    assert [h.symbol.qualname for h in hits] == ["settle"]
    assert hits[0].lexical_rank == 0
