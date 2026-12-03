"""Dense retrieval: GTR embeddings + FAISS (or NumPy) inner-product index with metadata persistence.

Similarity: inner product over L2-normalised vectors (= cosine). RECONSTRUCTION CHOICE (metric not
verified against the paper). The ``numpy`` backend exists for offline tests/demos only; use FAISS
for real corpora. Models load lazily on first ``encode`` call.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .config import RetrievalConfig
from .corpus import Passage, read_passages, write_passages
from .utils import batched, ensure_dir, get_logger, load_json, progress, save_json

log = get_logger(__name__)

INDEX_FORMAT_VERSION = 1


@dataclass(frozen=True)
class Evidence:
    """One retrieved passage for a query."""

    passage_id: str
    doc_id: str
    title: str
    text: str
    score: float
    rank: int


class Embedder(Protocol):
    model_name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class GTREmbedder:
    """GTR (T5-based dense retriever) via sentence-transformers. Lazy-loaded."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 64,
                 normalize: bool = True, max_seq_length: int | None = 256, expected_dim: int | None = 768):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self.max_seq_length = max_seq_length
        self.expected_dim = expected_dim
        self._model: Any = None
        self.dim = expected_dim or 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("sentence-transformers is required for GTR embeddings: pip install -r requirements.txt") from exc
        log.info("Loading embedding model %s on %s", self.model_name, self.device)
        model = SentenceTransformer(self.model_name, device=self.device)
        if self.max_seq_length:
            model.max_seq_length = self.max_seq_length
        # sentence-transformers renamed this method; retain compatibility with
        # versions that still expose only the older name.
        get_dim = getattr(model, "get_embedding_dimension", None)
        if get_dim is None:  # sentence-transformers < 5
            get_dim = model.get_sentence_embedding_dimension
        dim = int(get_dim())
        if self.expected_dim and dim != self.expected_dim:
            raise ValueError(f"Embedding model {self.model_name} has dim {dim}, but retrieval.embedding_dim={self.expected_dim}")
        self._model, self.dim = model, dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_loaded()
        vecs = self._model.encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True,
                                  normalize_embeddings=self.normalize, show_progress_bar=False)
        return np.ascontiguousarray(vecs, dtype=np.float32)


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder for OFFLINE tests/demos (not semantic, no download)."""

    def __init__(self, dim: int = 256, model_name: str = "hashing-embedder"):
        self.dim = dim
        self.model_name = model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
                h = zlib.crc32(tok.encode("utf-8"))
                out[i, h % self.dim] += 1.0
        return _l2_normalize(out)


class NumpyFlatIndex:
    """Exact inner-product search in NumPy (small corpora / offline tests only)."""

    def __init__(self, dim: int):
        self.dim = dim
        self._vecs = np.zeros((0, dim), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self._vecs.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        self._vecs = np.vstack([self._vecs, vectors.astype(np.float32)])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.ntotal)
        sims = queries.astype(np.float32) @ self._vecs.T
        ids = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(sims, ids, axis=1), ids

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            np.save(fh, self._vecs)

    @classmethod
    def load(cls, path: Path) -> "NumpyFlatIndex":
        vecs = np.load(path)
        idx = cls(int(vecs.shape[1]))
        idx._vecs = vecs.astype(np.float32)
        return idx


class FaissFlatIndex:
    """Exact inner-product FAISS index (``IndexFlatIP``)."""

    def __init__(self, dim: int, _index: Any = None):
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("faiss is required for index_backend='faiss': pip install faiss-cpu "
                              "(or set retrieval.index_backend=numpy for tiny corpora)") from exc
        self._faiss = faiss
        self.dim = dim
        self._index = _index if _index is not None else faiss.IndexFlatIP(dim)

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self._index.search(np.ascontiguousarray(queries, dtype=np.float32), min(k, max(self.ntotal, 1)))

    def save(self, path: Path) -> None:
        self._faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: Path) -> "FaissFlatIndex":
        import faiss

        index = faiss.read_index(str(path))
        return cls(int(index.d), _index=index)


_INDEX_FILES = {"faiss": "index.faiss", "numpy": "index.npy"}


class PassageIndex:
    """Vector index + passages + metadata, saved/loaded as a self-contained directory."""

    def __init__(self, vector_index: Any, passages: list[Passage], meta: dict):
        if vector_index.ntotal != len(passages):
            raise ValueError(f"Index has {vector_index.ntotal} vectors but {len(passages)} passages")
        self.vector_index, self.passages, self.meta = vector_index, passages, meta

    @classmethod
    def build(cls, passages: list[Passage], embedder: Embedder, backend: str = "faiss",
              encode_chunk: int = 2048, normalize: bool = True) -> "PassageIndex":
        if not passages:
            raise ValueError("Cannot build an index from zero passages")
        vi: Any = None
        for chunk in progress(list(batched(passages, encode_chunk)), desc="embedding", total=-(-len(passages) // encode_chunk)):
            vecs = embedder.encode([p.text for p in chunk])
            if vecs.ndim != 2 or vecs.shape[0] != len(chunk):
                raise ValueError(f"Embedder returned shape {vecs.shape} for {len(chunk)} texts")
            if not np.isfinite(vecs).all():
                raise ValueError("Embedder produced NaN/inf values")
            if vi is None:
                vi = FaissFlatIndex(vecs.shape[1]) if backend == "faiss" else NumpyFlatIndex(vecs.shape[1])
            vi.add(vecs)
        meta = {"format_version": INDEX_FORMAT_VERSION, "backend": backend, "embedding_model": embedder.model_name,
                "dim": int(vi.dim), "metric": "inner_product", "normalized": bool(normalize), "n_passages": len(passages)}
        return cls(vi, list(passages), meta)

    def save(self, directory: str | Path) -> Path:
        d = ensure_dir(directory)
        self.vector_index.save(d / _INDEX_FILES[self.meta["backend"]])
        write_passages(d / "passages.jsonl", self.passages)
        save_json(self.meta, d / "meta.json")
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "PassageIndex":
        d = Path(directory)
        if not (d / "meta.json").is_file():
            raise FileNotFoundError(f"No index found in {d} (missing meta.json). Run scripts/build_index.py first.")
        meta = load_json(d / "meta.json")
        backend = meta.get("backend")
        if backend not in _INDEX_FILES:
            raise ValueError(f"Unknown index backend '{backend}' in {d / 'meta.json'}")
        path = d / _INDEX_FILES[backend]
        if not path.is_file():
            raise FileNotFoundError(f"Index file missing: {path}")
        vi = FaissFlatIndex.load(path) if backend == "faiss" else NumpyFlatIndex.load(path)
        return cls(vi, read_passages(d / "passages.jsonl"), meta)

    def search(self, query_vecs: np.ndarray, k: int) -> list[list[Evidence]]:
        scores, ids = self.vector_index.search(query_vecs, k)
        results: list[list[Evidence]] = []
        for row_s, row_i in zip(scores, ids):
            ev: list[Evidence] = []
            for s, i in zip(row_s, row_i):
                if i < 0 or not np.isfinite(s):
                    continue
                p = self.passages[int(i)]
                ev.append(Evidence(p.passage_id, p.doc_id, p.title, p.text, float(s), len(ev) + 1))
            results.append(ev)
        return results


class Retriever:
    """Embeds queries and returns top-K evidence passages. Index loads lazily from ``index_dir``."""

    def __init__(self, embedder: Embedder, index: PassageIndex | None = None,
                 index_dir: str | Path | None = None, top_k: int = 5):
        if index is None and index_dir is None:
            raise ValueError("Provide either an index or an index_dir")
        self.embedder, self._index, self.index_dir, self.top_k = embedder, index, index_dir, top_k

    @property
    def index(self) -> PassageIndex:
        if self._index is None:
            self._index = PassageIndex.load(self.index_dir)  # type: ignore[arg-type]
            m = self._index.meta
            if m.get("embedding_model") != self.embedder.model_name:
                log.warning("Index was built with '%s' but query embedder is '%s'", m.get("embedding_model"), self.embedder.model_name)
        return self._index

    def retrieve(self, queries: Sequence[str], top_k: int | None = None) -> list[list[Evidence]]:
        """Return one evidence list per query (empty list for blank queries)."""
        k = top_k or self.top_k
        results: list[list[Evidence]] = [[] for _ in queries]
        live = [i for i, q in enumerate(queries) if isinstance(q, str) and q.strip()]
        if not live:
            return results
        vecs = self.embedder.encode([queries[i] for i in live])
        if int(vecs.shape[1]) != int(self.index.meta["dim"]):
            raise ValueError(f"Query dim {vecs.shape[1]} != index dim {self.index.meta['dim']} (different embedding model?)")
        for i, ev in zip(live, self.index.search(vecs, k)):
            results[i] = ev
        return results


def make_embedder(cfg: RetrievalConfig, device: str) -> GTREmbedder:
    """Build the (lazy) GTR embedder from config."""
    return GTREmbedder(cfg.embedding_model, device=device, batch_size=cfg.batch_size, normalize=cfg.normalize,
                       max_seq_length=cfg.max_seq_length, expected_dim=cfg.embedding_dim)
