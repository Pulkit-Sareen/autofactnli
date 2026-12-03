"""Audit indexed-corpus overlap with HaluEval knowledge and saved retrieval results.

Exact token n-gram overlap is a corpus-coverage diagnostic, not semantic proof that
the corpus contains sufficient supporting or contradicting evidence.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.evaluation import dataset_fingerprint, load_halueval_qa, load_splits  # noqa: E402
from autofactnli.utils import load_json, save_json  # noqa: E402


_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def token_ngrams(text: str, size: int) -> set[tuple[str, ...]]:
    """Return unique, normalized token n-grams from text."""
    tokens = _TOKEN_PATTERN.findall(text.lower())
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def coverage_summary(values: Iterable[float]) -> dict[str, float | int]:
    """Summarize overlap ratios with explicit coverage thresholds."""
    scores = list(values)
    if not scores:
        raise ValueError("Cannot summarize an empty set of coverage scores")
    ordered = sorted(scores)
    p10 = ordered[max(0, int(0.1 * (len(ordered) - 1)))]
    return {
        "n": len(scores),
        "mean": mean(scores),
        "median": median(scores),
        "p10": p10,
        "fraction_at_least_0_1": sum(score >= 0.1 for score in scores) / len(scores),
        "fraction_at_least_0_25": sum(score >= 0.25 for score in scores) / len(scores),
        "fraction_at_least_0_5": sum(score >= 0.5 for score in scores) / len(scores),
    }


def corpus_coverage(passages_path: Path, knowledge_by_index: dict[int, str],
                    ngram_size: int) -> dict[int, float]:
    """Measure exact n-gram coverage of each knowledge field anywhere in the indexed passages."""
    grams_by_sample = {
        index: token_ngrams(knowledge, ngram_size)
        for index, knowledge in knowledge_by_index.items()
    }
    grams_by_sample = {index: grams for index, grams in grams_by_sample.items() if grams}
    owners: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, grams in grams_by_sample.items():
        for gram in grams:
            owners[gram].append(index)
    if not owners:
        raise ValueError("No knowledge text is long enough to form the requested n-grams")

    matched: dict[int, set[tuple[str, ...]]] = {index: set() for index in grams_by_sample}
    with passages_path.open("r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                passage = json.loads(line)
                text = passage["text"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Malformed passage record on line {line_number} of {passages_path}") from exc
            for gram in token_ngrams(str(text), ngram_size):
                for sample_index in owners.get(gram, ()):
                    matched[sample_index].add(gram)

    return {
        index: len(matched[index]) / len(grams)
        for index, grams in grams_by_sample.items()
    }


def retrieved_coverage(rows: list[dict[str, Any]], knowledge_by_index: dict[int, str],
                       ngram_size: int) -> list[float]:
    """Measure how much of each example's knowledge n-grams occur in its saved retrieved passages."""
    ratios: list[float] = []
    for row in rows:
        sample_index = int(row["example_id"].split(":", 1)[0])
        knowledge_grams = token_ngrams(knowledge_by_index[sample_index], ngram_size)
        if not knowledge_grams:
            continue
        evidence_grams: set[tuple[str, ...]] = set()
        for fact in row.get("result", {}).get("facts", []):
            for evidence in fact.get("evidence", []):
                evidence_grams.update(token_ngrams(str(evidence.get("text", "")), ngram_size))
        ratios.append(len(knowledge_grams & evidence_grams) / len(knowledge_grams))
    if not ratios:
        raise ValueError("No saved retrieved evidence found in the evaluation rows")
    return ratios


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="data/halueval/qa_data.json")
    parser.add_argument("--run-dir", required=True, help="evaluation run containing splits and test_results.jsonl")
    parser.add_argument("--index-dir", required=True, help="candidate index directory with passages.jsonl")
    parser.add_argument("--output", help="optional JSON report path")
    parser.add_argument("--ngram-size", type=int, default=5)
    args = parser.parse_args(argv)
    if args.ngram_size < 1:
        raise ValueError("--ngram-size must be at least 1")

    dataset_path = Path(args.dataset)
    run_dir = Path(args.run_dir)
    index_dir = Path(args.index_dir)
    samples = load_halueval_qa(dataset_path)
    _, test_indices = load_splits(run_dir / "splits.json", dataset_path)
    sample_by_index = {sample.index: sample for sample in samples}
    knowledge_by_index = {}
    for sample_index in test_indices:
        sample = sample_by_index[sample_index]
        if not sample.knowledge:
            raise ValueError(f"HaluEval sample {sample_index} has no non-empty 'knowledge' field")
        knowledge_by_index[sample_index] = sample.knowledge

    passages_path = index_dir / "passages.jsonl"
    meta = load_json(index_dir / "meta.json")
    corpus_scores = corpus_coverage(passages_path, knowledge_by_index, args.ngram_size)
    if set(corpus_scores) != set(knowledge_by_index):
        missing = sorted(set(knowledge_by_index) - set(corpus_scores))
        raise ValueError(f"Some knowledge fields were too short for n-gram coverage: {missing[:10]}")

    rows_path = run_dir / "test_results.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No evaluation examples found in {rows_path}")
    expected_examples = 2 * len(test_indices)
    if len(rows) != expected_examples:
        raise ValueError(f"Expected {expected_examples} test examples from splits, found {len(rows)} in {rows_path}")

    actual_index_dir = None
    config_path = run_dir / "config_used.json"
    if config_path.is_file():
        run_config = load_json(config_path)
        actual_index_dir = run_config.get("retrieval", {}).get("index_dir")

    per_example_retrieved = retrieved_coverage(rows, knowledge_by_index, args.ngram_size)
    per_sample_corpus = [corpus_scores[index] for index in test_indices]
    comparison = []
    for sample_index in test_indices:
        sample_rows = [row for row in rows if int(row["example_id"].split(":", 1)[0]) == sample_index]
        if len(sample_rows) != 2:
            raise ValueError(f"Expected factual and hallucinated records for HaluEval sample {sample_index}")
        sample_retrieved = retrieved_coverage(sample_rows, knowledge_by_index, args.ngram_size)
        comparison.append({
            "sample_index": sample_index,
            "corpus_knowledge_ngram_coverage": corpus_scores[sample_index],
            "retrieved_knowledge_ngram_coverage_mean": mean(sample_retrieved),
        })

    report = {
        "warning": (
            "Exact token n-gram overlap is a lexical coverage proxy. Low overlap can also reflect "
            "different wording, Wikipedia revisions, or passage boundaries; manually inspect examples "
            "before concluding evidence is absent."
        ),
        "dataset_sha1": dataset_fingerprint(dataset_path),
        "run_dir": str(run_dir),
        "run_index_dir": actual_index_dir,
        "audited_index_dir": str(index_dir),
        "index_meta": meta,
        "test_questions": len(test_indices),
        "test_examples": len(rows),
        "ngram_size": args.ngram_size,
        "corpus_knowledge_ngram_coverage": coverage_summary(per_sample_corpus),
        "saved_retrieval_knowledge_ngram_coverage": coverage_summary(per_example_retrieved),
        "examples_where_corpus_coverage_exceeds_saved_retrieval_by_10pct": sum(
            item["corpus_knowledge_ngram_coverage"] -
            item["retrieved_knowledge_ngram_coverage_mean"] >= 0.1
            for item in comparison
        ),
        "per_sample": comparison,
    }
    if args.output:
        save_json(report, args.output)

    print("HaluEval evidence coverage audit (lexical proxy; inspect examples before interpreting)")
    print(f"Questions={len(test_indices)} passages={meta.get('n_passages')} ngram_size={args.ngram_size}")
    print(f"Run index={actual_index_dir}; audited index={index_dir}")
    for label, summary in (
        ("Corpus vs supplied knowledge", report["corpus_knowledge_ngram_coverage"]),
        ("Saved retrieved passages vs knowledge", report["saved_retrieval_knowledge_ngram_coverage"]),
    ):
        print(f"{label}: mean={summary['mean']:.3f} median={summary['median']:.3f} "
              f"p10={summary['p10']:.3f} >=0.25={summary['fraction_at_least_0_25']:.1%}")
    print("Corpus exceeds saved retrieval by >=0.10 n-gram coverage on "
          f"{report['examples_where_corpus_coverage_exceeds_saved_retrieval_by_10pct']}/"
          f"{len(test_indices)} questions")
    if args.output:
        print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
