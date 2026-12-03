"""Run a small, real GTR-Base + FAISS retrieval smoke test.

This script deliberately validates retrieval only: it never creates a decomposer or
an NLI scorer, so it does not load Qwen or TRUE T5-XXL.

  python scripts/validate_retrieval.py

The default inputs are the checked-in local fixture under ``data/smoke_retrieval``.
The configured ``sentence-transformers/gtr-t5-base`` model is downloaded on first
use. This is an integration check, not an accuracy evaluation or paper reproduction.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import add_config_args, config_from_args, save_config  # noqa: E402
from autofactnli.corpus import prepare_corpus, read_passages  # noqa: E402
from autofactnli.retrieval import PassageIndex, Retriever, make_embedder  # noqa: E402
from autofactnli.utils import get_logger, resolve_device, set_seed  # noqa: E402


DEFAULT_DOCUMENTS = "data/smoke_retrieval/documents.jsonl"
DEFAULT_QUERIES = "data/smoke_retrieval/queries.json"
DEFAULT_PASSAGES = "artifacts/smoke_retrieval/passages.jsonl"
DEFAULT_INDEX = "artifacts/smoke_retrieval/index"


def load_queries(path: str | Path) -> list[dict[str, str]]:
    """Read and minimally validate the checked-in query fixture."""
    p = Path(path)
    try:
        rows: Any = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Query fixture not found: {p}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed query fixture {p}: {exc}") from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Query fixture {p} must be a non-empty JSON array")
    out: list[dict[str, str]] = []
    for i, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip()
                                                for k in ("query", "expected_doc_id", "known_answer")):
            raise ValueError(f"Query fixture row {i} must have non-empty string query, expected_doc_id, and known_answer")
        out.append({k: row[k] for k in ("query", "expected_doc_id", "known_answer")})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--documents", default=DEFAULT_DOCUMENTS, help="local .jsonl/.txt corpus input")
    parser.add_argument("--queries", default=DEFAULT_QUERIES, help="JSON query fixture")
    parser.add_argument("--passages", default=DEFAULT_PASSAGES, help="generated passage JSONL path")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX, help="saved FAISS index directory")
    parser.add_argument("--top-k", type=int, default=3, help="number of passages to print per query")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    cfg = config_from_args(args)
    set_seed(cfg.seed)
    log = get_logger("validate_retrieval")

    queries = load_queries(args.queries)
    n_passages = prepare_corpus(cfg.corpus, args.documents, args.passages)
    passages = read_passages(args.passages)
    device = resolve_device(cfg.device)
    log.info("Embedding %d local passages on %s with %s", n_passages, device, cfg.retrieval.embedding_model)
    embedder = make_embedder(cfg.retrieval, device)
    index = PassageIndex.build(passages, embedder, backend="faiss", normalize=cfg.retrieval.normalize)
    index.save(args.index_dir)
    save_config(cfg, Path(args.index_dir) / "config_used.json")

    loaded = PassageIndex.load(args.index_dir)
    required = {"format_version", "backend", "embedding_model", "dim", "metric", "normalized", "n_passages"}
    missing = required - set(loaded.meta)
    if missing:
        raise ValueError(f"Reloaded index metadata missing keys: {sorted(missing)}")
    if loaded.meta["backend"] != "faiss":
        raise ValueError(f"Expected FAISS index, got {loaded.meta['backend']!r}")
    if loaded.meta["embedding_model"] != cfg.retrieval.embedding_model:
        raise ValueError("Reloaded index embedding model does not match the configured model")
    if loaded.meta["dim"] != cfg.retrieval.embedding_dim or loaded.meta["n_passages"] != len(passages):
        raise ValueError(f"Reloaded metadata inconsistent: {loaded.meta}")

    hits = Retriever(embedder, index=loaded, top_k=args.top_k).retrieve([q["query"] for q in queries])
    if len(hits) != len(queries) or any(not row for row in hits):
        raise RuntimeError("Retrieval did not return a non-empty result list for every smoke query")
    print(f"OK: {len(passages)} passages; dim={loaded.meta['dim']}; backend=faiss; index={args.index_dir}")
    for item, row in zip(queries, hits):
        top = row[0]
        marker = "OK" if top.doc_id == item["expected_doc_id"] else "CHECK"
        print(f"\n[{marker}] {item['query']}")
        print(f"  expected document: {item['expected_doc_id']} (known answer: {item['known_answer']})")
        for evidence in row:
            print(f"  {evidence.rank}. {evidence.doc_id} score={evidence.score:.4f}  {evidence.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
