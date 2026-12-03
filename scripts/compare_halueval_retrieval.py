"""Compare retrieval scores with matched no-retrieval baseline/classifier predictions.

The comparison is exploratory: it reuses an already-inspected public HaluEval split.
Bootstrap resampling is by question, keeping each factual/hallucinated answer pair together.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.evaluation import (binary_metrics, dataset_fingerprint, hallucination_auc, load_halueval_qa,
                                    load_splits)
from autofactnli.utils import save_json


_METRICS = ("accuracy", "precision", "recall", "f1", "auc")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object on line {line_number} of {path}")
            rows.append(row)
    return rows


def _rows_by_id(path: Path, expected_ids: set[str]) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl(path)
    result = {}
    for row in rows:
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or example_id in result:
            raise ValueError(f"Missing or duplicate example_id in {path}: {example_id!r}")
        result[example_id] = row
    if set(result) != expected_ids:
        raise ValueError(
            f"Question split mismatch in {path}: missing={len(expected_ids - set(result))}, "
            f"unexpected={len(set(result) - expected_ids)}"
        )
    return result


def _finite_score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _metric_values(rows: list[dict[str, Any]], method: str, retrieval_threshold: float) -> dict[str, float | int | None]:
    scored = []
    for row in rows:
        label = int(row["label"])
        if method == "retrieval":
            score = _finite_score(row.get("retrieval_score"))
            if score is not None:
                scored.append((label, int(score <= retrieval_threshold), score))
        elif method == "baseline":
            score = _finite_score(row.get("baseline_score"))
            if score is not None:
                scored.append((label, int(row["baseline_prediction"]), score))
        else:
            probability = _finite_score(row.get("classifier_probability"))
            if probability is not None:
                scored.append((label, int(row["classifier_prediction"]), probability))

    labels = [item[0] for item in scored]
    predictions = [item[1] for item in scored]
    result: dict[str, float | int | None] = {
        **binary_metrics(labels, predictions),
        "n_total": len(rows),
        "n_unscored": len(rows) - len(scored),
    }
    if len(set(labels)) < 2:
        result["auc"] = None
    elif method == "classifier":
        result["auc"] = hallucination_auc([-item[2] for item in scored], labels)
    else:
        result["auc"] = hallucination_auc([item[2] for item in scored], labels)
    return result


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _bootstrap_deltas(rows_by_question: dict[int, list[dict[str, Any]]], retrieval_threshold: float,
                      replicates: int, seed: int) -> dict[str, Any]:
    question_ids = sorted(rows_by_question)
    rng = random.Random(seed)
    deltas: dict[str, dict[str, list[float]]] = {
        method: {metric: [] for metric in _METRICS} for method in ("baseline", "classifier")
    }
    for _ in range(replicates):
        sampled = [question_id for question_id in
                   (rng.choice(question_ids) for _ in range(len(question_ids)))]
        sample_rows = [row for question_id in sampled for row in rows_by_question[question_id]]
        retrieval = _metric_values(sample_rows, "retrieval", retrieval_threshold)
        for comparison in ("baseline", "classifier"):
            reference = _metric_values(sample_rows, comparison, retrieval_threshold)
            for metric in _METRICS:
                if retrieval[metric] is not None and reference[metric] is not None:
                    deltas[comparison][metric].append(float(retrieval[metric]) - float(reference[metric]))

    report = {}
    for comparison, metrics in deltas.items():
        report[comparison] = {}
        for metric, values in metrics.items():
            report[comparison][metric] = {
                "confidence_interval_95": [_percentile(values, 0.025), _percentile(values, 0.975)] if values else None,
                "valid_replicates": len(values),
            }
    return report


def compare_runs(retrieval_dir: Path, baseline_dir: Path, classifier_dir: Path, dataset_path: Path,
                 bootstrap_replicates: int = 1000, bootstrap_seed: int = 2028) -> dict[str, Any]:
    dataset_hash = dataset_fingerprint(dataset_path)
    samples = load_halueval_qa(dataset_path)
    tune_indices, test_indices = load_splits(retrieval_dir / "splits.json", dataset_path)
    _, baseline_test_indices = load_splits(baseline_dir / "splits.json", dataset_path)
    if set(test_indices) != set(baseline_test_indices):
        raise ValueError("Retrieval, no-retrieval, and classifier test question splits do not match")
    if set(tune_indices) & set(test_indices):
        raise ValueError("Tune and test question splits overlap")

    retrieval_report = _read_json(retrieval_dir / "results.json")
    baseline_report = _read_json(baseline_dir / "results.json")
    classifier_report = _read_json(classifier_dir / "results.json")
    for name, report in (("retrieval", retrieval_report), ("no-retrieval", baseline_report),
                         ("classifier", classifier_report)):
        if report.get("dataset_sha1") != dataset_hash:
            raise ValueError(f"{name} result dataset fingerprint does not match {dataset_path}")
    if baseline_report.get("protocol", {}).get("evidence_source") != "HaluEval knowledge field":
        raise ValueError("The baseline run is not identified as HaluEval-knowledge-backed")
    if "does not evaluate retrieval" not in classifier_report.get("warning", ""):
        raise ValueError("The classifier report does not identify the supervised no-retrieval input")
    if "HaluEval knowledge field not used" not in retrieval_report.get("evidence_source", ""):
        raise ValueError("The retrieval report does not confirm that HaluEval knowledge was excluded")
    classifier_input = Path(classifier_report.get("input_run_dir", ""))
    if not classifier_input.is_absolute():
        classifier_input = Path.cwd() / classifier_input
    if classifier_input.resolve() != baseline_dir.resolve():
        raise ValueError("The classifier was not trained from the specified no-retrieval baseline run")

    expected_ids = {f"{index}:{kind}" for index in test_indices for kind in ("right", "hallucinated")}
    retrieval_rows = _rows_by_id(retrieval_dir / "test_results.jsonl", expected_ids)
    baseline_rows = _rows_by_id(baseline_dir / "test_results.jsonl", expected_ids)
    classifier_rows = _rows_by_id(classifier_dir / "test_predictions.jsonl", expected_ids)
    threshold = float(retrieval_report["threshold_selection"]["threshold"])
    baseline_threshold = float(classifier_report["baseline_threshold_selection"]["threshold"])

    samples_by_index = {sample.index: sample for sample in samples}
    paired_rows = []
    rows_by_question: dict[int, list[dict[str, Any]]] = {}
    for example_id in sorted(expected_ids, key=lambda value: (int(value.split(":", 1)[0]), value)):
        retrieved = retrieval_rows[example_id]
        baseline = baseline_rows[example_id]
        classified = classifier_rows[example_id]
        sample_index = int(retrieved.get("sample_index", example_id.split(":", 1)[0]))
        if any(int(row["label"]) != int(retrieved["label"]) for row in (baseline, classified)):
            raise ValueError(f"Label mismatch for matched example {example_id}")
        if sample_index not in test_indices or sample_index not in samples_by_index:
            raise ValueError(f"Unexpected sample index for {example_id}: {sample_index}")
        retrieval_score = _finite_score(retrieved.get("score"))
        baseline_score = _finite_score(baseline.get("score"))
        if int(classified["baseline_prediction"]) != int(baseline_score is not None and baseline_score <= baseline_threshold):
            raise ValueError(f"Saved baseline prediction does not match its saved score for {example_id}")
        row = {
            "example_id": example_id,
            "sample_index": sample_index,
            "label": int(retrieved["label"]),
            "retrieval_score": retrieval_score,
            "baseline_score": baseline_score,
            "baseline_prediction": int(classified["baseline_prediction"]),
            "classifier_probability": _finite_score(classified.get("hallucination_probability")),
            "classifier_prediction": int(classified["prediction"]),
        }
        paired_rows.append(row)
        rows_by_question.setdefault(sample_index, []).append(row)

    for sample_index, rows in rows_by_question.items():
        labels = sorted(row["label"] for row in rows)
        if labels != [0, 1]:
            raise ValueError(f"Expected one factual and one hallucinated answer for question {sample_index}")

    metrics = {
        method: _metric_values(paired_rows, method, threshold)
        for method in ("retrieval", "baseline", "classifier")
    }
    point_deltas = {
        comparison: {
            metric: (None if metrics["retrieval"][metric] is None or metrics[comparison][metric] is None else
                     float(metrics["retrieval"][metric]) - float(metrics[comparison][metric]))
            for metric in _METRICS
        }
        for comparison in ("baseline", "classifier")
    }
    report = {
        "warning": (
            "Exploratory paired comparison only: this HaluEval test split has already been inspected. "
            "Do not interpret the intervals as an untouched final test."
        ),
        "dataset_sha1": dataset_hash,
        "question_count": len(rows_by_question),
        "example_count": len(paired_rows),
        "matched_question_ids": sorted(rows_by_question),
        "thresholds": {
            "retrieval": threshold,
            "no_retrieval_baseline": baseline_threshold,
            "classifier": classifier_report["threshold_selection"]["threshold"],
        },
        "evidence_sources": {
            "retrieval": retrieval_report.get("evidence_source"),
            "no_retrieval_baseline": baseline_report.get("evidence_source"),
            "classifier": classifier_report.get("warning"),
        },
        "metrics": metrics,
        "point_deltas": point_deltas,
        "paired_question_bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": bootstrap_seed,
            "delta_direction": "retrieval minus comparison method",
            "deltas": _bootstrap_deltas(rows_by_question, threshold, bootstrap_replicates, bootstrap_seed),
        },
    }
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-dir", required=True)
    parser.add_argument("--baseline-dir", required=True, help="no-retrieval HaluEval-knowledge run")
    parser.add_argument("--classifier-dir", required=True, help="supervised no-retrieval classifier output")
    parser.add_argument("--dataset", default="data/halueval/qa_data.json")
    parser.add_argument("--output", help="optional JSON report path")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=2028)
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be at least 1")
    report = compare_runs(Path(args.retrieval_dir), Path(args.baseline_dir), Path(args.classifier_dir),
                          Path(args.dataset), args.bootstrap_replicates, args.bootstrap_seed)
    if args.output:
        save_json(report, args.output)
    print(report["warning"])
    print(f"Matched {report['question_count']} questions / {report['example_count']} examples")
    for method, metrics in report["metrics"].items():
        print(f"{method}: acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
              f"rec={metrics['recall']:.4f} f1={metrics['f1']:.4f} auc={metrics['auc']}")
    if args.output:
        print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
