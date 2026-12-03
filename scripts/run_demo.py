"""Run AutoFactNLI on text.

  python scripts/run_demo.py                       # OFFLINE synthetic demo (mock components, no downloads)
  python scripts/run_demo.py --mode real --text "The Eiffel Tower is in Berlin."   # needs a built index + models

The offline demo uses a toy lexical NLI and a hashing embedder: it demonstrates the data flow only and
says nothing about real accuracy.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import add_config_args, config_from_args  # noqa: E402
from autofactnli.corpus import Document, build_passages  # noqa: E402
from autofactnli.decomposition import MockDecomposer  # noqa: E402
from autofactnli.demo_data import DEMO_DOCUMENTS, DEMO_STATEMENTS  # noqa: E402
from autofactnli.nli import MockNLIScorer  # noqa: E402
from autofactnli.pipeline import AutoFactNLI, SentenceResult  # noqa: E402
from autofactnli.retrieval import HashingEmbedder, PassageIndex, Retriever  # noqa: E402
from autofactnli.utils import ensure_dir, save_json, set_seed  # noqa: E402


def build_offline_pipeline(cfg, workdir: Path) -> AutoFactNLI:
    """Mock decomposer + hashing embedder + NumPy index (saved and reloaded) + lexical NLI."""
    docs = [Document(d["id"], d["title"], d["text"]) for d in DEMO_DOCUMENTS]
    embedder = HashingEmbedder(256)
    index = PassageIndex.build(list(build_passages(docs, cfg.corpus)), embedder, backend="numpy")
    index.save(workdir)  # exercise persistence
    retriever = Retriever(embedder, index_dir=workdir, top_k=3)  # lazy reload from disk
    a = cfg.aggregation
    return AutoFactNLI(MockDecomposer(), retriever, MockNLIScorer(), threshold=0.8, nan_policy=a.nan_policy,
                       no_evidence_policy=a.no_evidence_policy, empty_decomposition_policy=a.empty_decomposition_policy,
                       evidence_mode=a.evidence_mode, top_k=3)


def print_result(res: SentenceResult) -> None:
    score = "n/a" if res.score is None else f"{res.score:.3f}"
    print(f"\n[{res.verdict.upper()}] score={score} (flag if <= {res.threshold})  {res.text}")
    for f in res.facts:
        fs = "n/a" if f.score is None else f"{f.score:.3f}"
        top = f.evidence[0].text[:70] + "..." if f.evidence else "(no evidence)"
        print(f"    fact: {f.fact!r} -> {fs} [{f.status}]  best evidence: {top}")
    for w in res.warnings:
        print(f"    warning: {w}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--mode", choices=["offline", "real"], default="offline")
    parser.add_argument("--text", help="text to check (real mode; also allowed offline)")
    parser.add_argument("--threshold", type=float, help="override the flagging threshold")
    parser.add_argument("--output", default="artifacts/demo_results.json")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    set_seed(cfg.seed)

    if args.mode == "offline":
        print("OFFLINE DEMO: mock components on a synthetic corpus. Scores are NOT meaningful accuracy.")
        with tempfile.TemporaryDirectory() as tmp:
            pipe = build_offline_pipeline(cfg, Path(tmp) / "index")
            texts = [args.text] if args.text else [s for s, _ in DEMO_STATEMENTS]
            results = [pipe.check_text(t, args.threshold) for t in texts]
    else:
        pipe = AutoFactNLI.from_config(cfg)
        texts = [args.text or DEMO_STATEMENTS[1][0]]
        results = [pipe.check_text(t, args.threshold) for t in texts]

    for tr in results:
        print(f"\n=== TEXT verdict={tr.verdict} score={tr.score}")
        for s in tr.sentences:
            print_result(s)
    ensure_dir(Path(args.output).parent)
    save_json({"mode": args.mode, "results": [r.to_dict() for r in results]}, args.output)
    print(f"\nSaved structured results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
