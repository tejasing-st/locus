"""Embedding backends.

The default is a local, free code embedding model run through fastembed (ONNX,
no PyTorch). A deterministic hashing embedder exists for tests and for
environments that cannot download a model.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .errors import LocusError
from .parser import Symbol
from .text import searchable_terms

DEFAULT_MODEL = "jinaai/jina-embeddings-v2-base-code"
HASH_MODEL = "hash"

# Roughly 400 tokens of code. Long bodies add cost but little signal: the
# signature, docstring and first lines carry most of the meaning.
MAX_CHARS = 1500


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def symbol_text(sym: Symbol) -> str:
    """The text we embed for a symbol: where it lives, then its source.

    The source already starts with the signature and docstring, so truncation
    keeps the most descriptive part.
    """
    header = f"# {sym.path} :: {sym.qualname} ({sym.kind})\n"
    return (header + sym.code)[:MAX_CHARS]


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def model_cache_dir() -> Path:
    """Persistent model cache (fastembed's default lives in a temp dir the OS wipes)."""
    base = os.environ.get("LOCUS_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "locus"
    )
    return Path(base) / "models"


def _accelerated_providers() -> list[str] | None:
    """Apple's CoreML provider, if present and not disabled with LOCUS_DEVICE=cpu.

    Same vectors as CPU and ~2.4x faster to embed, but it takes ~4s to load, so
    it is only worth it for bulk indexing, never for a single query.
    """
    if os.environ.get("LOCUS_DEVICE", "").lower() == "cpu":
        return None
    try:
        import onnxruntime

        if "CoreMLExecutionProvider" in onnxruntime.get_available_providers():
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    except Exception:  # pragma: no cover - best effort
        pass
    return None


# Below this many texts the accelerator's load time costs more than it saves.
ACCELERATE_MIN_TEXTS = 64


SUPPORTED_MODELS_URL = "https://qdrant.github.io/fastembed/examples/Supported_Models/"


class FastEmbedEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL, batch_size: int = 16,
                 notify: Callable[[str], None] | None = None):
        self.name = model
        self.batch_size = batch_size
        self.notify = notify or (lambda _msg: None)
        self._model = None

    def _load(self, accelerate: bool = False):
        if self._model is not None:
            return self._model
        os.environ.setdefault("HF_HUB_VERBOSITY", "error")
        from fastembed import TextEmbedding

        try:  # fastembed logs model compilation at INFO; keep the CLI quiet
            from loguru import logger

            logger.disable("fastembed")
        except ImportError:  # pragma: no cover
            pass

        supported = {m["model"]: m for m in TextEmbedding.list_supported_models()}
        if self.name not in supported:
            raise LocusError(
                f"Unknown embedding model '{self.name}'. Use one of fastembed's text models "
                f"({SUPPORTED_MODELS_URL}), e.g. {DEFAULT_MODEL} or BAAI/bge-small-en-v1.5."
            )

        cache = model_cache_dir()
        kwargs = {"model_name": self.name, "cache_dir": str(cache)}
        providers = _accelerated_providers() if accelerate else None

        def build(**extra):
            if providers:
                try:
                    return TextEmbedding(**kwargs, **extra, providers=providers)
                except Exception:
                    pass  # accelerator unavailable: fall back to CPU
            return TextEmbedding(**kwargs, **extra)

        try:
            # Cached models load without touching the network (works offline).
            self._model = build(local_files_only=True)
        except Exception:
            size = supported[self.name].get("size_in_GB")
            self.notify(
                f"Downloading model {self.name}"
                + (f" (~{size * 1000:.0f} MB)" if size else "")
                + f" to {cache}. This happens once."
            )
            try:
                self._model = build()
            except Exception as exc:
                raise LocusError(
                    f"Could not download the embedding model {self.name}: {exc}\n"
                    "Check your internet connection (or proxy: HTTPS_PROXY), then retry. "
                    "Models are fetched from Hugging Face once and cached in "
                    f"{cache} (set LOCUS_CACHE_DIR to change it)."
                ) from exc
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._load(accelerate=len(texts) >= ACCELERATE_MIN_TEXTS)
        # Embed shortest-first so each batch pads to a similar length, then
        # restore the caller's order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = list(model.embed([texts[i] for i in order], batch_size=self.batch_size))
        out = np.empty((len(texts), len(vecs[0])), dtype=np.float32)
        for dst, vec in zip(order, vecs):
            out[dst] = vec
        return _normalize(out)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._load()
        if hasattr(model, "query_embed"):
            vec = next(iter(model.query_embed(text)))
        else:  # pragma: no cover - older fastembed
            vec = next(iter(model.embed([text])))
        return _normalize(vec[None, :])[0]


class HashingEmbedder:
    """Bag-of-subwords hashed into a fixed vector. Fast, offline, low quality."""

    def __init__(self, dim: int = 512):
        self.name = HASH_MODEL
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in searchable_terms(text).split():
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.vstack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


def get_embedder(model: str, notify: Callable[[str], None] | None = None) -> Embedder:
    if model == HASH_MODEL:
        return HashingEmbedder()
    return FastEmbedEmbedder(model, notify=notify)
