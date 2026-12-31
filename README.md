# locus

**Semantic code search for Python repositories, from the command line.**

`locus` indexes every function, method and class in a repo with
[tree-sitter](https://tree-sitter.github.io/), embeds each one with a code
embedding model that runs locally, and ranks results with a hybrid of
semantic similarity, keyword matching and exact-name boosting. You can ask
*"where do we retry failed payments?"* and get the code even when the words
"retry" and "payment" appear nowhere in it.

```console
$ grep -rniE "retry|payment" --include='*.py' .
$                                   # nothing: the code says "reattempt" and "charge"

$ locus search "where do we retry failed payments?" -n 3 --graph
 1. DunningScheduler.reattempt_charge method  billing.py:16
    Try charging the invoice again after a decline, waiting longer each time.
    def reattempt_charge(self, invoice, attempt: int = 1)
    calls: backoff_seconds billing.py:27, StripeGateway.charge gateway.py:9, mark_invoice_uncollectible billing.py:32

 2. DunningScheduler class  billing.py:8
    Re-attempts declined card charges on a backoff schedule.
    class DunningScheduler
    no indexed callers or callees

 3. backoff_seconds function  billing.py:27
    Exponential backoff with a cap.
    def backoff_seconds(attempt: int) -> float
    called by: DunningScheduler.reattempt_charge billing.py:16
```

Everything runs on your machine. No API key, no account, and your code is never
sent anywhere. The only network access is a one-time model download.

---

## Install

You need **Python 3.10 or newer**. On macOS, `/usr/bin/python3` is 3.9 and is
too old; use Homebrew's or python.org's Python. Check with `python3 --version`.

Pick one of these:

```bash
# pipx (recommended: an isolated install that puts `locus` on your PATH)
pipx install git+https://github.com/tejasing-st/locus.git

# uv
uv tool install git+https://github.com/tejasing-st/locus.git

# plain pip in a virtualenv
python3 -m venv ~/.venvs/locus
~/.venvs/locus/bin/pip install git+https://github.com/tejasing-st/locus.git
ln -s ~/.venvs/locus/bin/locus /usr/local/bin/locus   # optional: put it on PATH
```

Check it works:

```bash
locus --version
```

## Quick start

```bash
cd path/to/your/repo

locus index                                     # first run downloads the model (~640 MB, once)
locus search "where do we retry failed payments?"
locus search "parse the config file" --code     # show the source of each hit
locus search DunningScheduler                   # identifiers jump straight to the top
locus calls reattempt_charge                    # who calls it, and what does it call?
```

Run `locus index` again after you change code. Only files whose contents changed
are re-parsed and re-embedded, so this takes seconds.

## Commands

### `locus index [PATH]`

Builds or updates the index for the git repository that contains `PATH`
(default: the current directory). Outside a git repo, it indexes `PATH` itself.

| Option | Meaning |
| --- | --- |
| `--rebuild` | Discard the index and build it from scratch. |
| `--model NAME` | Use a different embedding model (see [Models](#models)). Changing the model rebuilds the index. |

What gets indexed:

- `.py` files tracked by git, plus untracked files that are not ignored
  (your `.gitignore` is respected).
- Never `.venv/`, `venv/`, `node_modules/`, `build/`, `dist/`, `__pycache__/`,
  `site-packages/` and similar, and no files over 1 MB.

The index is a single SQLite file at `<repo>/.locus/index.db`. That directory
contains its own `.gitignore`, so you never commit it by accident.

### `locus search QUERY...`

Works from anywhere inside an indexed repo. Quotes around the query are optional.

| Option | Meaning |
| --- | --- |
| `-n, --limit N` | Number of results (default 10). |
| `-c, --code` | Show syntax-highlighted source for each hit (`--lines N` caps it, default 15). |
| `-g, --graph` | Show callers and callees of each hit. |
| `--kind KIND` | Only `function`, `method` or `class` (can be repeated). |
| `--path P` | Only files under a prefix or matching a glob, e.g. `--path src/billing/` or `--path '*_api.py'`. |
| `--no-tests` | Leave out test files (`tests/`, `test_*.py`, `*_test.py`, `conftest.py`). |
| `--explain` | Show the score and why each hit ranked: semantic rank, keyword rank, exact name. |
| `--json` | Machine-readable output for editors, scripts and agents. Includes absolute paths and line ranges; with `--graph`, it also includes `callers` and `callees`. |
| `--index DIR` | Look for the index starting from `DIR` instead of the current directory. |

Queries can be:

- **Natural language:** `"how do we hash passwords"`, `"send email when an invoice fails"`
- **Identifiers:** `reattempt_charge`, `DunningScheduler`, `` `charge` `` (backticks force an exact-name match)
- **Qualified names:** `StripeGateway.charge` matches that method, not every `charge`

### `locus calls SYMBOL`

Lists the callers and callees of a function, method or class, by name
(`charge`) or by qualified name (`StripeGateway.charge`). Add `--all` to also
list calls to names that are not in the index, such as library and builtin calls.

```console
$ locus calls backoff_seconds
backoff_seconds function  billing.py:27
  called by (1):
    DunningScheduler.reattempt_charge billing.py:16
  calls (0):
```

### `locus status`

Shows where the index is, which model built it, and how many files, symbols and
call edges it holds.

### `locus symbols [PATH]`

Prints every function, method and class the parser finds, with no index and no
model involved. Use it to check what locus "sees" in a file.

## How it works

```text
 .py files ──► tree-sitter ──► symbols ──┬──► code embedding (jina-embeddings-v2-base-code) ──► vectors ─┐
 (git-aware,    (functions,      + name,  │                                                              ├──► SQLite
  hashed)       methods,         docstring├──► identifier sub-words ──► FTS5 full-text index (BM25) ────┤   (.locus/index.db)
                classes)         signature└──► called names ──────────► call edges ────────────────────┘
```

1. **Parsing.** tree-sitter extracts each function, method and class with its
   qualified name (`Outer.method`), line span (decorators included), signature,
   docstring, source, and the names it calls. Syntax errors in one function
   don't stop the rest of the file from being indexed.
2. **Embedding.** Each symbol is embedded as `path :: qualname (kind)` followed by
   its source, truncated to about 400 tokens. The source starts with the signature
   and docstring, so those are always included. The default model,
   [`jinaai/jina-embeddings-v2-base-code`](https://huggingface.co/jinaai/jina-embeddings-v2-base-code),
   is an open model trained on code paired with natural language. It runs on
   [fastembed](https://github.com/qdrant/fastembed) (ONNX, no PyTorch).
3. **Keyword index.** Identifiers are split into sub-words
   (`mark_invoice_uncollectible` becomes `mark invoice uncollectible`) and stored
   in SQLite FTS5 with Porter stemming. BM25 weights names above docstrings,
   and docstrings above bodies.
4. **Ranking.** A query retrieves the top 200 symbols by cosine similarity and
   the top 200 by BM25. The two lists are merged with
   [reciprocal rank fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf),
   which avoids calibrating cosine scores against BM25 scores. When the query
   names a symbol outright (snake_case, CamelCase, a backticked name, a single
   word or a dotted path), that symbol gets a boost large enough to rank it first.
   Plain English words get no name boost: in testing, such a boost let a query
   like "progress bar time remaining" pull up every symbol called `bar`.
5. **Call graph.** Call edges are stored by callee name and resolved when you
   query. Because of this, incremental re-indexing never needs to fix up other
   files.
6. **Incremental indexing.** Each file's SHA-256 is stored. A re-index
   re-processes only added or changed files and drops deleted ones. Work is
   committed in chunks, so if you press Ctrl-C you keep everything finished so far.

## Performance

Measured on an 11-core Apple Silicon Mac, indexing the `rich` package
(100 files, 1,093 symbols):

| Operation | Time |
| --- | --- |
| First full index | ~45 s (plus a one-time ~640 MB model download) |
| Re-index after editing one file | ~7 s |
| Re-index with no changes | ~0.1 s |
| Search | ~1.3 s, almost all of it loading the model; ranking takes ~40 ms |

On macOS, bulk indexing uses Apple's CoreML through ONNX Runtime. It produces
the same vectors as CPU about 2.4× faster. Queries always run on CPU because
CoreML takes about 4 s to load. Linux and Windows use CPU.

Very large monorepos work, but the first index takes a while: expect about
20–25 symbols per second on a laptop. If you need a faster first index, see
[Models](#models).

After the first download, locus never needs the network: indexing and search
work offline.

## Ranking quality

[`eval/`](eval) holds 30 labelled queries over a pinned real codebase
(`rich` 15.0.0). Each query is scored by where its first correct answer lands
in the results:

| Ranking | MRR@10 | Hit@1 | Hit@5 |
| --- | --- | --- | --- |
| **Hybrid (what locus ships)** | **0.848** | **0.767** | **0.933** |
| Without exact-name boosting | 0.816 | 0.733 | 0.933 |
| Embeddings only | 0.785 | 0.700 | 0.933 |
| Keywords (BM25) only | 0.665 | 0.567 | 0.800 |

MRR@10 is the average of 1/rank of the first correct result (1.0 means always
first). Hit@k is the share of queries with a correct result in the top k. CI
reruns this whenever ranking code changes and fails if a metric drops (see
[Development](#development)).

## Models

The default is `jinaai/jina-embeddings-v2-base-code`. It is the strongest free
code model fastembed supports, and it is a 640 MB download. Any
[fastembed text model](https://qdrant.github.io/fastembed/examples/Supported_Models/)
also works:

```bash
locus index --model BAAI/bge-small-en-v1.5   # 67 MB, several times faster, weaker on code
```

The index records which model built it. Later `locus index` and `locus search`
calls use that model automatically, and passing a different `--model` rebuilds
the index.

## Configuration

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `LOCUS_CACHE_DIR` | `~/.cache/locus` | Where models are downloaded (`$XDG_CACHE_HOME/locus` if set). |
| `LOCUS_DEVICE` | auto | Set to `cpu` to turn off CoreML acceleration. |
| `LOCUS_DEBUG` | unset | Set to `1` to show full tracebacks instead of one-line errors. |
| `HTTPS_PROXY` | unset | Standard proxy setting, used for the one-time model download. |

## Troubleshooting

| What you see | What to do |
| --- | --- |
| `ERROR: Package 'locus-search' requires a different Python: 3.9.6 not in '>=3.10'` | Your `python3` is too old (common on macOS). Install Python 3.10+ (Homebrew, python.org or `uv python install`) and install with that interpreter, e.g. `pipx install --python python3.12 git+https://github.com/tejasing-st/locus.git`. |
| `locus: command not found` after installing | pipx puts commands in `~/.local/bin`. Run `pipx ensurepath` and open a new terminal. |
| `Could not download the embedding model ...` | The first `locus index` downloads the model from Hugging Face. Check your connection or set `HTTPS_PROXY`. Behind a firewall, copy `~/.cache/locus/models` from a machine that has it. |
| `Unknown embedding model '...'` | `--model` must be one of [fastembed's text models](https://qdrant.github.io/fastembed/examples/Supported_Models/). |
| `No locus index found at or above ...` | Run `locus index` in the repository first, or pass `--index /path/to/repo`. |
| `The index at ... is unreadable` | The index file is damaged (for example, the disk filled up mid-write). Run `locus index --rebuild`. |
| Results feel stale | Run `locus index`. It only re-processes files that changed. |
| Something else fails | Re-run with `LOCUS_DEBUG=1` and [open an issue](https://github.com/tejasing-st/locus/issues) with the output. |

## Limitations

- **Python only** for now. The parser is the only language-specific part, so
  more tree-sitter grammars can be added.
- **The call graph is name-based.** `x.charge()` links to every symbol named
  `charge`, because there is no type inference. This is usually right in
  application code; for common names like `get` or `run`, read the results with care.
- **Module-level code** (scripts, constants) outside a function or class is not indexed.
- **Search loads the model each time** (about 1 s). A long-running server
  would remove this cost.

## Development

```bash
git clone https://github.com/tejasing-st/locus.git
cd locus
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

pytest                          # fast: uses an offline hashing embedder, no download
LOCUS_MODEL_TESTS=1 pytest      # also runs end-to-end tests with the real model
python eval/run.py -v           # ranking quality on 30 labelled queries (downloads rich 15.0.0 once)
```

If you change ranking, parsing or embedding, run `python eval/run.py -v`. When a
change is meant to move the numbers, commit the new `eval/baseline.json` from
`python eval/run.py --update-baseline` and say why in the commit message. To
add a query, label it from what the code actually does, not from what locus
currently returns.

CI runs four jobs:

| Workflow | When | What |
| --- | --- | --- |
| `CI` | every push and PR | Tests on Linux and macOS with Python 3.10 and 3.13, plus a run against the minimum supported versions in `constraints-min.txt` |
| `Ranking quality` | changes to `src/`, `eval/` or dependencies; weekly | Real-model tests and the eval, which fails if any metric drops more than one query's worth below the baseline |
| `Latest dependencies` | weekly | The same checks against the newest releases, ignoring the version caps in `pyproject.toml`, so a breaking upstream release is caught before a cap is raised |

The project layout follows the pipeline:

```text
src/locus/
  parser.py    tree-sitter → Symbol (name, qualname, kind, lines, signature, docstring, code, calls)
  indexer.py   file discovery (git-aware), hashing, incremental updates, chunked commits
  embed.py     fastembed backend (CoreML-aware) + offline hashing embedder for tests
  store.py     SQLite schema: files, symbols (+vectors), calls, FTS5
  search.py    hybrid retrieval, rank fusion, exact-name boosting
  text.py      identifier splitting and query term extraction
  cli.py       the `locus` command
  errors.py    LocusError: failures with a user-facing explanation
tests/fixtures/payments_app/   a tiny repo where grep can't find "retry failed payments"
eval/          labelled queries, baseline metrics and the eval runner
```

`tests/fixtures/payments_app` is a quick playground:

```bash
cp -r tests/fixtures/payments_app /tmp/demo && cd /tmp/demo
locus index && locus search "where do we retry failed payments?" --explain
```

## Roadmap

- More languages (TypeScript, Go, Java) through additional tree-sitter grammars
- `locus index --watch`, or re-indexing from a git hook
- A persistent query server to remove model load time from each search
- A bigger, multi-repo eval set

## License

MIT
