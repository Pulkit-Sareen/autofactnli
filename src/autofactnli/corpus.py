"""Evidence corpus preparation from LOCAL documents only (never downloads a Wikipedia dump).

Supported inputs:
  * a ``.jsonl`` file with rows ``{"text": ..., "id": ..., "title": ...}`` (``id``/``title`` optional)
  * a directory of ``.txt`` files (document id = relative path, title = file stem)

To use Wikipedia, extract it yourself (e.g. with WikiExtractor) into one of these formats, then run
``scripts/prepare_data.py corpus``. Chunking is fixed-size word windows (RECONSTRUCTION CHOICE).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

from .config import CorpusConfig
from .utils import get_logger, read_jsonl, write_jsonl

log = get_logger(__name__)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Passage:
    """A retrievable chunk. ``text`` is exactly what is embedded and used as the NLI premise."""

    passage_id: str
    doc_id: str
    title: str
    text: str
    chunk_index: int


def iter_documents(path: str | Path) -> Iterator[Document]:
    """Yield documents from a JSONL file or a directory of ``.txt`` files."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Corpus input not found: {p}. Provide a .jsonl file or a directory of .txt files "
            "(this project never downloads Wikipedia automatically)."
        )
    count = 0
    if p.is_file():
        if p.suffix.lower() != ".jsonl":
            raise ValueError(f"Unsupported corpus file type '{p.suffix}'; expected .jsonl or a directory of .txt")
        for n, row in enumerate(read_jsonl(p)):
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                log.warning("Skipping row %d of %s: missing/empty 'text'", n + 1, p)
                continue
            count += 1
            yield Document(str(row.get("id", f"doc{n}")), str(row.get("title", "") or ""), text)
    else:
        for f in sorted(p.rglob("*.txt")):
            text = f.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                continue
            count += 1
            yield Document(f.relative_to(p).as_posix(), f.stem.replace("_", " "), text)
    if count == 0:
        raise ValueError(f"No usable documents found in {p}")


def chunk_words(text: str, size: int, overlap: int = 0, min_words: int = 1) -> list[str]:
    """Split ``text`` into windows of ``size`` words with ``overlap`` shared words.

    A trailing window shorter than ``min_words`` is dropped unless it would be the only chunk.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("require size >= 1 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        if chunks and len(window) < min_words:
            break
        chunks.append(" ".join(window))
        if start + size >= len(words):
            break
    return chunks


def build_passages(docs: Iterable[Document], cfg: CorpusConfig) -> Iterator[Passage]:
    """Chunk documents into passages; optionally prefix each chunk with its title."""
    for doc in docs:
        for i, chunk in enumerate(chunk_words(doc.text, cfg.chunk_words, cfg.chunk_overlap_words, cfg.min_chunk_words)):
            text = f"{doc.title}. {chunk}" if (cfg.include_title and doc.title) else chunk
            yield Passage(f"{doc.doc_id}#{i}", doc.doc_id, doc.title, text, i)


def write_passages(path: str | Path, passages: Iterable[Passage]) -> int:
    """Write passages as JSONL; returns count."""
    return write_jsonl(path, (asdict(p) for p in passages))


def read_passages(path: str | Path) -> list[Passage]:
    """Read passages previously written by :func:`write_passages`."""
    out: list[Passage] = []
    for row in read_jsonl(path):
        try:
            out.append(Passage(str(row["passage_id"]), str(row["doc_id"]), str(row.get("title", "")),
                               str(row["text"]), int(row.get("chunk_index", 0))))
        except KeyError as exc:
            raise ValueError(f"Passage row missing field {exc} in {path}") from exc
    if not out:
        raise ValueError(f"No passages in {path}")
    return out


def prepare_corpus(cfg: CorpusConfig, input_path: str | Path | None = None, output_path: str | Path | None = None) -> int:
    """Chunk local documents into ``passages.jsonl``. Returns the number of passages written."""
    src = input_path or cfg.raw_path
    dst = output_path or cfg.passages_path
    n = write_passages(dst, build_passages(iter_documents(src), cfg))
    if n == 0:
        raise ValueError("Chunking produced zero passages; check chunk settings and input")
    log.info("Wrote %d passages to %s", n, dst)
    return n
