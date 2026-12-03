"""Evaluate AutoFactNLI on HaluEval QA (threshold tuned on one split, reported on a disjoint one).

  python scripts/evaluate.py --n-tune 200 --n-test 500
  python scripts/evaluate.py --mock --n-tune 20 --n-test 20     # harness smoke test, meaningless numbers

This is EXPENSIVE with real models (decomposition LLM + 11B NLI over many fact/passage pairs). Start small.
Requires the dataset file (download manually) and a built index (scripts/build_index.py).
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import add_config_args, config_from_args, save_config  # noqa: E402
from autofactnli.corpus import Document, build_passages  # noqa: E402
from autofactnli.decomposition import MockDecomposer  # noqa: E402
from autofactnli.evaluation import (dataset_fingerprint, load_halueval_qa, load_splits, make_splits,  # noqa: E402
                                    run_evaluation, save_splits)
from autofactnli.nli import MockNLIScorer  # noqa: E402
from autofactnli.pipeline import AutoFactNLI  # noqa: E402
from autofactnli.retrieval import HashingEmbedder, PassageIndex, Retriever  # noqa: E402
from autofactnli.utils import ensure_dir, get_logger, load_json, set_seed  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--dataset", help="override evaluation.dataset_path")
    parser.add_argument("--splits", help="reuse a splits.json from prepare_data.py (validated against the dataset)")
    parser.add_argument("--n-tune", type=int, help="override evaluation.n_tune")
    parser.add_argument("--n-test", type=int, help="override evaluation.n_test")
    parser.add_argument("--output-dir", help="override evaluation.output_dir")
    parser.add_argument("--mock", action="store_true", help="use mock components (smoke test only)")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    log = get_logger("evaluate")
    ev = cfg.evaluation
    if args.n_tune:
        ev.n_tune = args.n_tune
    if args.n_test:
        ev.n_test = args.n_test
    if args.output_dir:
        ev.output_dir = args.output_dir
    dataset = args.dataset or ev.dataset_path
    set_seed(cfg.seed)

    samples = load_halueval_qa(dataset)
    out_dir = ensure_dir(ev.output_dir)
    if args.splits:
        splits = load_splits(args.splits, dataset)
    else:
        splits = make_splits(samples, ev.n_tune, ev.n_test, cfg.seed)
    save_splits(out_dir / "splits.json", dataset, splits[0], splits[1], cfg.seed,
                len(splits[0]), len(splits[1]))
    log.info("Splits: tune=%d test=%d samples (disjoint)", len(splits[0]), len(splits[1]))
    save_config(cfg, out_dir / "config_used.json")

    if args.mock:
        print("MOCK MODE: mock decomposer/embedder/NLI; results are meaningless smoke-test output.")
        with tempfile.TemporaryDirectory() as tmp:
            docs = [Document(f"s{s.index}", "", f"{s.question} {s.right_answer}") for s in samples[:200]]
            emb = HashingEmbedder(256)
            idx = PassageIndex.build(list(build_passages(docs, cfg.corpus)), emb, backend="numpy")
            pipe = AutoFactNLI(MockDecomposer(), Retriever(emb, index=idx, top_k=3), MockNLIScorer(),
                               threshold=cfg.aggregation.threshold, nan_policy=cfg.aggregation.nan_policy,
                               no_evidence_policy=cfg.aggregation.no_evidence_policy,
                               empty_decomposition_policy=cfg.aggregation.empty_decomposition_policy,
                               evidence_mode=cfg.aggregation.evidence_mode, top_k=3)
            report = run_evaluation(pipe, samples, ev, cfg.seed, splits, mock=True)
    else:
        pipe = AutoFactNLI.from_config(cfg)
        index_meta_path = Path(cfg.retrieval.index_dir) / "meta.json"
        if not index_meta_path.is_file():
            raise FileNotFoundError(f"Retrieval index metadata not found: {index_meta_path}")
        index_meta = load_json(index_meta_path)
        report = run_evaluation(pipe, samples, ev, cfg.seed, splits, mock=False,
                                extra_meta={
                                    "dataset_sha1": dataset_fingerprint(dataset),
                                    "retrieval_settings": {
                                        "index_dir": str(Path(cfg.retrieval.index_dir)),
                                        "index_backend": cfg.retrieval.index_backend,
                                        "embedding_model": cfg.retrieval.embedding_model,
                                        "embedding_dim": cfg.retrieval.embedding_dim,
                                        "max_seq_length": cfg.retrieval.max_seq_length,
                                        "normalize": cfg.retrieval.normalize,
                                        "top_k": cfg.retrieval.top_k,
                                        "index_metadata": index_meta,
                                    },
                                })

    t, m = report["threshold_selection"], report["test_metrics"]
    print(f"\n{report['WARNING']}")
    print(f"Threshold (tuned on tune split, criterion={t['criterion']}): {t['threshold']:.4f}  (tune {t['criterion']}={t['tune_value']:.4f})")
    print(f"TEST  acc={m['accuracy']:.4f} prec={m['precision']:.4f} rec={m['recall']:.4f} f1={m['f1']:.4f}  "
          f"AUC={report['test_hallucination_auc']:.4f}  "
          f"confusion [[tn={m['tn']}, fp={m['fp']}], [fn={m['fn']}, tp={m['tp']}]]  "
          f"unscored={m['n_unscored']}/{m['n_total']}")
    print(f"Full report: {Path(ev.output_dir) / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
