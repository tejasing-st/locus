import shutil
from pathlib import Path

import pytest

from locus.embed import HashingEmbedder
from locus.indexer import index_repo
from locus.store import Store, index_path

FIXTURE = Path(__file__).parent / "fixtures" / "payments_app"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    dst = tmp_path / "repo"
    shutil.copytree(FIXTURE, dst)
    return dst


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def store(repo: Path, embedder):
    s = Store(index_path(repo))
    index_repo(repo, s, embedder)
    yield s
    s.close()
