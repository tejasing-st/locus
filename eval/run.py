"""Ranking regression check: run labelled queries against a pinned codebase.

    python eval/run.py                      # compare with eval/baseline.json
    python eval/run.py --update-baseline    # after an intended ranking change
    python eval/run.py -v                   # per-query ranks

Metrics over the query set (higher is better):
  MRR@10  mean of 1/rank of the first relevant hit (0 if none in the top 10)
  Hit@1   share of queries whose top result is relevant
  Hit@5   share of queries with a relevant result in the top 5

Exits 1 if any metric falls more than --tolerance below the baseline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from locus.embed import DEFAULT_MODEL, get_embedder, model_cache_dir
from locus.indexer import index_repo
from locus.search import search
from locus.store import Store, index_path

HERE = Path(__file__).resolve().parent
METRICS = ("mrr@10", "hit@1", "hit@5")


def fetch_corpus(package: str, version: str) -> Path:
    """Download the pinned wheel once and unpack its package directory."""
    dest = model_cache_dir().parent / "eval" / f"{package}-{version}"
    pkg = dest / package
    if pkg.is_dir():
        return pkg
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, "-m", "pip", "download", f"{package}=={version}", "--no-deps",
             "--only-binary=:all:", "-d", tmp, "-q"],
            check=True,
        )
        (wheel,) = Path(tmp).glob("*.whl")
        with zipfile.ZipFile(wheel) as zf:
            members = [m for m in zf.namelist() if m.startswith(f"{package}/")]
            zf.extractall(dest, members)
    return pkg


def evaluate(corpus: Path, model: str, queries: list[dict], verbose: bool) -> dict[str, float]:
    store = Store(index_path(corpus))
    try:
        embedder = get_embedder(model, notify=lambda m: print(m, file=sys.stderr))
        stats = index_repo(corpus, store, embedder)
        print(f"corpus: {corpus} ({stats.symbols} symbols), model: {model}", file=sys.stderr)
        rr = h1 = h5 = 0.0
        for item in queries:
            hits = search(store, embedder, item["q"], k=10)
            keys = [f"{h.symbol.path}::{h.symbol.qualname}" for h in hits]
            rank = next((i + 1 for i, k in enumerate(keys) if k in item["relevant"]), None)
            rr += 1.0 / rank if rank else 0.0
            h1 += rank == 1
            h5 += bool(rank and rank <= 5)
            if verbose:
                got = keys[0] if keys else "-"
                print(f"  {('#' + str(rank)) if rank else 'miss':>5}  {item['q']!r}  top: {got}")
        n = len(queries)
        return {"mrr@10": rr / n, "hit@1": h1 / n, "hit@5": h5 / n}
    finally:
        store.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=Path, default=HERE / "queries.json")
    ap.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    ap.add_argument("--corpus", type=Path, help="Use this directory instead of the pinned package.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tolerance", type=float, default=0.035,
                    help="Allowed drop per metric (default: one query of 30).")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    spec = json.loads(args.queries.read_text())
    corpus = args.corpus or fetch_corpus(spec["corpus"]["package"], spec["corpus"]["version"])
    scores = evaluate(corpus.resolve(), args.model, spec["queries"], args.verbose)
    print("  ".join(f"{m}={scores[m]:.3f}" for m in METRICS))

    if args.update_baseline:
        args.baseline.write_text(json.dumps(
            {"model": args.model, "queries": len(spec["queries"]),
             **{m: round(scores[m], 4) for m in METRICS}}, indent=2) + "\n")
        print(f"baseline written to {args.baseline}")
        return 0
    if not args.baseline.exists():
        print("no baseline yet; run with --update-baseline", file=sys.stderr)
        return 0
    base = json.loads(args.baseline.read_text())
    if base.get("model") != args.model:
        print(f"baseline is for {base.get('model')}; not comparing", file=sys.stderr)
        return 0
    worse = [m for m in METRICS if scores[m] < base[m] - args.tolerance]
    for m in METRICS:
        print(f"  {m}: {scores[m]:.3f} (baseline {base[m]:.3f})")
    if worse:
        print(f"RANKING REGRESSION in {', '.join(worse)} (tolerance {args.tolerance})", file=sys.stderr)
        return 1
    print("ranking OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
