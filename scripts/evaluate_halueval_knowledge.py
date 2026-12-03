"""Evaluate decomposed HaluEval answer facts against each sample's supplied knowledge.

This diagnostic uses the configured decomposer and NLI scorer, but bypasses retrieval:
each fact is scored against its own HaluEval knowledge field.
"""
import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import add_config_args, config_from_args, save_config  # noqa: E402
from autofactnli.aggregation import is_valid_score, sentence_score  # noqa: E402
from autofactnli.decomposition import Decomposer, make_decomposer  # noqa: E402
from autofactnli.evaluation import (dataset_fingerprint, evaluate_scores, hallucination_auc,  # noqa: E402
                                    LabeledExample, load_halueval_qa, load_splits, make_examples, make_splits,
                                    save_splits, select_threshold)
from autofactnli.nli import NLIScorer, make_scorer  # noqa: E402
from autofactnli.utils import ensure_dir, get_logger, progress, resolve_device, save_json, write_jsonl  # noqa: E402

log = get_logger("evaluate_halueval_knowledge")


def decompose_examples(decomposer: Decomposer, examples: Sequence[LabeledExample],
                       batch_size: int) -> list[dict[str, Any]]:
    """Decompose each full question-answer claim; use the claim itself if no facts are returned."""
    rows: list[dict[str, Any]] = []
    for start in progress(range(0, len(examples), batch_size), desc="decomposition",
                          total=-(-len(examples) // batch_size)):
        batch = examples[start : start + batch_size]
        decomposed = decomposer.decompose([example.text for example in batch])
        if len(decomposed) != len(batch):
            raise ValueError(f"Decomposer returned {len(decomposed)} results for {len(batch)} examples")
        for example, facts in zip(batch, decomposed):
            clean_facts = [fact.strip() for fact in (facts or []) if isinstance(fact, str) and fact.strip()]
            status = "ok" if clean_facts else "empty_fallback"
            rows.append({
                "example_id": example.example_id,
                "sample_index": example.sample_index,
                "label": example.label,
                "claim": example.text,
                "decomposition_status": status,
                "facts": clean_facts or [example.text],
            })
    return rows


def score_fact_rows(scorer: NLIScorer, rows: Sequence[dict[str, Any]], samples_by_index: dict[int, Any],
                    out_path: Path, batch_size: int, nan_policy: str) -> list[dict[str, Any]]:
    """Score decomposed facts and the original QA claim against each row's knowledge."""
    flat: list[tuple[int, str, str, str]] = []
    for row_index, row in enumerate(rows):
        sample = samples_by_index[row["sample_index"]]
        if not sample.knowledge:
            raise ValueError(f"HaluEval sample {sample.index} has no non-empty 'knowledge' field")
        flat.extend((row_index, "fact", sample.knowledge, fact) for fact in row["facts"])
        flat.append((row_index, "claim", sample.knowledge, row["claim"]))

    fact_scores: dict[int, list[float | None]] = {i: [] for i in range(len(rows))}
    claim_scores: dict[int, float | None] = {i: None for i in range(len(rows))}
    for start in progress(range(0, len(flat), batch_size), desc=out_path.stem,
                          total=-(-len(flat) // batch_size)):
        batch = flat[start : start + batch_size]
        scores = scorer.score_pairs([(premise, hypothesis) for _, _, premise, hypothesis in batch])
        if len(scores) != len(batch):
            raise ValueError(f"Scorer returned {len(scores)} scores for {len(batch)} claim/fact pairs")
        for (row_index, kind, _, _), score in zip(batch, scores):
            valid_score = float(score) if is_valid_score(score) else None
            if kind == "fact":
                fact_scores[row_index].append(valid_score)
            else:
                claim_scores[row_index] = valid_score

    for row_index, row in enumerate(rows):
        fact_mean = sentence_score(fact_scores[row_index], nan_policy)
        row["decomposed_facts"] = [
            {"fact": fact, "score": score}
            for fact, score in zip(row["facts"], fact_scores[row_index])
        ]
        row["fact_mean_score"] = fact_mean
        row["claim_score"] = claim_scores[row_index]
        row["score"] = sentence_score([fact_mean, claim_scores[row_index]], nan_policy)
        row.pop("facts")
    write_jsonl(out_path, rows)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--dataset", help="override evaluation.dataset_path")
    parser.add_argument("--splits", help="reuse a splits.json validated against the dataset")
    parser.add_argument("--n-tune", type=int, help="override evaluation.n_tune")
    parser.add_argument("--n-test", type=int, help="override evaluation.n_test")
    parser.add_argument("--output-dir", help="override evaluation.output_dir")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    if cfg.nli.backend != "hf_classifier":
        raise ValueError("This diagnostic requires --set nli.backend=hf_classifier")
    if cfg.decomposition.batch_size < 1:
        raise ValueError("decomposition.batch_size must be at least 1")
    if cfg.nli.batch_size < 1:
        raise ValueError("nli.batch_size must be at least 1")

    ev = cfg.evaluation
    if args.n_tune is not None:
        ev.n_tune = args.n_tune
    if args.n_test is not None:
        ev.n_test = args.n_test
    if args.output_dir:
        ev.output_dir = args.output_dir
    dataset_path = args.dataset or ev.dataset_path
    out_dir = ensure_dir(ev.output_dir)

    samples = load_halueval_qa(dataset_path)
    if args.splits:
        tune_indices, test_indices = load_splits(args.splits, dataset_path)
    else:
        tune_indices, test_indices = make_splits(samples, ev.n_tune, ev.n_test, cfg.seed)
    if set(tune_indices) & set(test_indices):
        raise ValueError("Tune and test splits overlap; refusing to evaluate (data leakage)")
    save_splits(out_dir / "splits.json", dataset_path, tune_indices, test_indices,
                cfg.seed, len(tune_indices), len(test_indices))

    tune_examples = make_examples(samples, tune_indices, "question_answer")
    test_examples = make_examples(samples, test_indices, "question_answer")
    save_config(cfg, out_dir / "config_used.json")
    log.info("Decomposing %d tune and %d test question-answer examples",
             len(tune_examples), len(test_examples))

    started = time.time()
    device = resolve_device(cfg.device)
    decomposer = make_decomposer(cfg.decomposition, device)
    tune_rows = decompose_examples(decomposer, tune_examples, cfg.decomposition.batch_size)
    test_rows = decompose_examples(decomposer, test_examples, cfg.decomposition.batch_size)
    del decomposer
    gc.collect()
    if device.startswith("cuda"):
        import torch

        torch.cuda.empty_cache()

    log.info("Scoring decomposed facts against each example's HaluEval knowledge")
    scorer = make_scorer(cfg.nli, device)
    samples_by_index = {sample.index: sample for sample in samples}
    tune_rows = score_fact_rows(scorer, tune_rows, samples_by_index, out_dir / "tune_results.jsonl",
                                cfg.nli.batch_size, cfg.aggregation.nan_policy)
    test_rows = score_fact_rows(scorer, test_rows, samples_by_index, out_dir / "test_results.jsonl",
                                cfg.nli.batch_size, cfg.aggregation.nan_policy)

    tune_scores = [row["score"] for row in tune_rows]
    tune_labels = [row["label"] for row in tune_rows]
    test_scores = [row["score"] for row in test_rows]
    test_labels = [row["label"] for row in test_rows]
    selection = select_threshold(tune_scores, tune_labels, ev.criterion, ev.threshold_grid)
    tune_metrics = evaluate_scores(tune_scores, tune_labels, selection.threshold)
    test_metrics = evaluate_scores(test_scores, test_labels, selection.threshold)

    report = {
        "WARNING": ("Diagnostic only: uses HaluEval-provided knowledge and bypasses retrieval; "
                    "not an end-to-end retrieval evaluation."),
        "mock": False,
        "paper_reproduction_claim": False,
        "protocol": {
            "split_unit": "unique question",
            "n_tune_samples": len(tune_indices),
            "n_test_samples": len(test_indices),
            "n_tune_examples": len(tune_rows),
            "n_test_examples": len(test_rows),
            "seed": cfg.seed,
            "claim_format": "Question: {question} Answer: {answer}",
            "evidence_source": "HaluEval knowledge field",
            "score_aggregation": (
                "mean of the decomposed-fact mean and the original full question-answer entailment score"
            ),
            "tune_test_disjoint": True,
        },
        "threshold_selection": selection.__dict__,
        "tune_metrics_at_selected_threshold": tune_metrics,
        "test_metrics": test_metrics,
        "tune_hallucination_auc": hallucination_auc(tune_scores, tune_labels),
        "test_hallucination_auc": hallucination_auc(test_scores, test_labels),
        "components": {
            "decomposer": cfg.decomposition.backend,
            "decomposition_model": cfg.decomposition.model,
            "scorer": scorer.name,
            "checkpoint": cfg.nli.checkpoint,
        },
        "elapsed_seconds": round(time.time() - started, 2),
        "dataset_sha1": dataset_fingerprint(dataset_path),
    }
    save_json(report, out_dir / "results.json")

    metrics = report["test_metrics"]
    print(f"\n{report['WARNING']}")
    print(f"Threshold (tuned on tune split, criterion={selection.criterion}): "
          f"{selection.threshold:.4f} (tune {selection.criterion}={selection.tune_value:.4f})")
    print(f"TEST acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
          f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f} "
          f"AUC={report['test_hallucination_auc']:.4f}")
    print(f"Full report: {out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
