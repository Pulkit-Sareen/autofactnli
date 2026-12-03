"""Embed passages with GTR and build a saved dense index.

  python scripts/build_index.py --passages data/passages.jsonl --index-dir artifacts/index

Downloads the GTR model (~0.4 GB) on first run via sentence-transformers; nothing else is downloaded.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import add_config_args, config_from_args, save_config  # noqa: E402
from autofactnli.corpus import read_passages  # noqa: E402
from autofactnli.retrieval import PassageIndex, make_embedder  # noqa: E402
from autofactnli.utils import get_logger, resolve_device, set_seed  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--passages", help="override corpus.passages_path")
    parser.add_argument("--index-dir", help="override retrieval.index_dir")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = get_logger("build_index")
    set_seed(cfg.seed)

    passages = read_passages(args.passages or cfg.corpus.passages_path)
    out_dir = Path(args.index_dir or cfg.retrieval.index_dir)
    device = resolve_device(cfg.device)
    log.info("Embedding %d passages on %s with %s", len(passages), device, cfg.retrieval.embedding_model)
    embedder = make_embedder(cfg.retrieval, device)
    index = PassageIndex.build(passages, embedder, backend=cfg.retrieval.index_backend, normalize=cfg.retrieval.normalize)
    index.save(out_dir)
    save_config(cfg, out_dir / "config_used.json")
    print(f"OK: index with {index.meta['n_passages']} passages (dim {index.meta['dim']}, backend {index.meta['backend']}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
