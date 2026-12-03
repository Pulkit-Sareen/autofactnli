"""Prepare local data.

  python scripts/prepare_data.py corpus --input data/raw_documents --output data/passages.jsonl
  python scripts/prepare_data.py splits --dataset data/halueval/qa_data.json --output data/splits.json

Never downloads anything. For Wikipedia, extract it yourself to .jsonl/.txt first (see README).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import add_config_args, config_from_args  # noqa: E402
from autofactnli.corpus import prepare_corpus  # noqa: E402
from autofactnli.evaluation import load_halueval_qa, make_splits, save_splits  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    sub = parser.add_subparsers(dest="command", required=True)
    pc = sub.add_parser("corpus", help="chunk local documents into passages.jsonl")
    pc.add_argument("--input", help="override corpus.raw_path")
    pc.add_argument("--output", help="override corpus.passages_path")
    ps = sub.add_parser("splits", help="create reproducible disjoint tune/test splits for HaluEval QA")
    ps.add_argument("--dataset", help="override evaluation.dataset_path")
    ps.add_argument("--output", default="data/splits.json")
    ps.add_argument("--n-tune", type=int, help="override evaluation.n_tune")
    ps.add_argument("--n-test", type=int, help="override evaluation.n_test")
    ps.add_argument("--seed", type=int, help="override seed")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)

    if args.command == "corpus":
        n = prepare_corpus(cfg.corpus, args.input, args.output)
        print(f"OK: {n} passages written")
        return 0

    dataset = args.dataset or cfg.evaluation.dataset_path
    n_tune, n_test = args.n_tune or cfg.evaluation.n_tune, args.n_test or cfg.evaluation.n_test
    seed = cfg.seed if args.seed is None else args.seed
    samples = load_halueval_qa(dataset)
    tune, test = make_splits(samples, n_tune, n_test, seed)
    out = save_splits(args.output, dataset, tune, test, seed, n_tune, n_test)
    print(f"OK: {len(samples)} samples; tune={len(tune)} test={len(test)} (disjoint) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
