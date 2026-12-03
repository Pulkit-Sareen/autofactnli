"""Fit a supervised HaluEval-specific classifier from saved NLI score features.

The input run must contain tune/test results from the decomposed-fact plus full-claim
knowledge evaluator. Tune questions are split into classifier-training and threshold-
calibration groups; the input test questions remain untouched until final evaluation.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from autofactnli.evaluation import binary_metrics, dataset_fingerprint  # noqa: E402
from autofactnli.utils import ensure_dir, load_json, save_json, write_jsonl  # noqa: E402


def _finite_float(value: Any, name: str, example_id: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is missing or non-numeric for {example_id}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} is non-finite for {example_id}")
    return result


def feature_vector(row: dict[str, Any]) -> list[float]:
    """Build compact features from whole-claim and decomposed-fact entailment scores."""
    example_id = str(row.get("example_id", "<unknown>"))
    claim_score = _finite_float(row.get("claim_score"), "claim_score", example_id)
    fact_mean = _finite_float(row.get("fact_mean_score"), "fact_mean_score", example_id)
    fact_rows = row.get("decomposed_facts")
    if not isinstance(fact_rows, list) or not fact_rows:
        raise ValueError(f"decomposed_facts is missing or empty for {example_id}")
    fact_scores = [
        _finite_float(fact.get("score"), "fact score", example_id)
        for fact in fact_rows if isinstance(fact, dict)
    ]
    if len(fact_scores) != len(fact_rows):
        raise ValueError(f"Malformed decomposed fact score for {example_id}")
    fact_min, fact_max = min(fact_scores), max(fact_scores)
    fact_std = float(np.std(fact_scores))
    return [
        claim_score,
        fact_mean,
        claim_score - fact_mean,
        abs(claim_score - fact_mean),
        fact_min,
        fact_max,
        fact_std,
        float(len(fact_scores)),
        float(row.get("decomposition_status") == "empty_fallback"),
    ]


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Score file not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No score rows in {path}")
    return rows


def _validate_pair_groups(rows: Sequence[dict[str, Any]], split_name: str) -> None:
    groups: dict[int, list[int]] = {}
    for row in rows:
        sample_index = row.get("sample_index")
        if not isinstance(sample_index, int):
            raise ValueError(f"{split_name} row lacks integer sample_index")
        groups.setdefault(sample_index, []).append(int(row["label"]))
    for sample_index, labels in groups.items():
        if sorted(labels) != [0, 1]:
            raise ValueError(
                f"{split_name} sample {sample_index} must have one factual and one hallucinated answer; "
                f"found labels {labels}"
            )


def _split_tune_groups(rows: Sequence[dict[str, Any]], fraction: float, seed: int) -> tuple[set[int], set[int]]:
    sample_indices = sorted({int(row["sample_index"]) for row in rows})
    if len(sample_indices) < 10:
        raise ValueError("At least 10 tune questions are required for grouped train/calibration split")
    random.Random(seed).shuffle(sample_indices)
    n_calibration = max(1, round(len(sample_indices) * fraction))
    n_calibration = min(n_calibration, len(sample_indices) - 1)
    calibration = set(sample_indices[:n_calibration])
    training = set(sample_indices[n_calibration:])
    if training & calibration:
        raise AssertionError("Training and calibration question groups overlap")
    return training, calibration


def _select_threshold(probabilities: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    """Select probability threshold maximizing the mean of accuracy and F1."""
    candidates = sorted({0.0, 1.0, *(float(p) for p in probabilities)})
    best: tuple[float, float, dict[str, float | int]] | None = None
    for threshold in candidates:
        predictions = [int(p >= threshold) for p in probabilities]
        metrics = binary_metrics(labels, predictions)
        objective = (float(metrics["accuracy"]) + float(metrics["f1"])) / 2
        rank = (objective, -abs(threshold - 0.5))
        if best is None or rank > (best[0], -abs(best[1] - 0.5)):
            best = (objective, threshold, metrics)
    if best is None:
        raise ValueError("Cannot select threshold with no calibration examples")
    return {
        "threshold": best[1],
        "objective_mean_accuracy_f1": best[0],
        "accuracy": float(best[2]["accuracy"]),
        "f1": float(best[2]["f1"]),
    }


def _select_baseline_threshold(scores: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    """Select the low-score-positive threshold using the same accuracy/F1 objective."""
    candidates = sorted({0.0, 1.0, *(float(score) for score in scores)})
    best: tuple[float, float, dict[str, float | int]] | None = None
    for threshold in candidates:
        predictions = [int(score <= threshold) for score in scores]
        metrics = binary_metrics(labels, predictions)
        objective = (float(metrics["accuracy"]) + float(metrics["f1"])) / 2
        rank = (objective, -abs(threshold - 0.5))
        if best is None or rank > (best[0], -abs(best[1] - 0.5)):
            best = (objective, threshold, metrics)
    if best is None:
        raise ValueError("Cannot select a baseline threshold without calibration examples")
    return {
        "threshold": best[1],
        "objective_mean_accuracy_f1": best[0],
        "accuracy": float(best[2]["accuracy"]),
        "f1": float(best[2]["f1"]),
    }


def _positive_class_auc(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Calculate ROC AUC where higher probabilities indicate the positive class."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, probabilities))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True, help="claim-check evaluation output directory")
    parser.add_argument("--output-dir", required=True, help="new directory for calibrated results")
    parser.add_argument("--dataset", default="data/halueval/qa_data.json")
    parser.add_argument("--calibration-fraction", type=float, default=0.2,
                        help="fraction of tune questions reserved for threshold calibration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c", type=float, default=0.1, help="L2 logistic-regression regularization inverse")
    parser.add_argument(
        "--model-type",
        choices=("logistic_regression", "random_forest", "hist_gradient_boosting"),
        default="logistic_regression",
        help="supervised classifier family; tree settings follow tune-only nested CV screening",
    )
    args = parser.parse_args(argv)
    if not 0 < args.calibration_fraction < 1:
        raise ValueError("--calibration-fraction must be between 0 and 1")
    if args.c <= 0:
        raise ValueError("--c must be positive")

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        import joblib
        import sklearn
    except ImportError as exc:
        raise ImportError("Install scikit-learn to run this experiment: pip install scikit-learn") from exc

    input_dir = Path(args.input_dir)
    output_dir = ensure_dir(args.output_dir)
    source_report = load_json(input_dir / "results.json")
    source_dataset_hash = source_report.get("dataset_sha1")
    actual_dataset_hash = dataset_fingerprint(args.dataset)
    if source_dataset_hash and source_dataset_hash != actual_dataset_hash:
        raise ValueError("Input evaluation report was created from a different HaluEval dataset file")

    tune_rows = _load_rows(input_dir / "tune_results.jsonl")
    test_rows = _load_rows(input_dir / "test_results.jsonl")
    _validate_pair_groups(tune_rows, "tune")
    _validate_pair_groups(test_rows, "test")
    tune_ids = {int(row["sample_index"]) for row in tune_rows}
    test_ids = {int(row["sample_index"]) for row in test_rows}
    if tune_ids & test_ids:
        raise ValueError("Input tune and test question groups overlap")
    split_path = input_dir / "splits.json"
    if split_path.is_file():
        split_data = load_json(split_path)
        if set(split_data.get("tune_indices", [])) != tune_ids:
            raise ValueError("Saved tune rows do not match the run's splits.json")
        if set(split_data.get("test_indices", [])) != test_ids:
            raise ValueError("Saved test rows do not match the run's splits.json")

    train_ids, calibration_ids = _split_tune_groups(tune_rows, args.calibration_fraction, args.seed)
    training_rows = [row for row in tune_rows if int(row["sample_index"]) in train_ids]
    calibration_rows = [row for row in tune_rows if int(row["sample_index"]) in calibration_ids]
    if {int(row["sample_index"]) for row in training_rows} & {int(row["sample_index"]) for row in calibration_rows}:
        raise AssertionError("A question leaked between classifier training and calibration")

    if args.model_type == "logistic_regression":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=args.c, class_weight="balanced", max_iter=2000, random_state=args.seed),
        )
        model_config = {
            "type": args.model_type,
            "C": args.c,
            "class_weight": "balanced",
        }
    elif args.model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=args.seed,
            n_jobs=1,
        )
        model_config = {
            "type": args.model_type,
            "n_estimators": 100,
            "max_depth": 5,
            "min_samples_leaf": 10,
            "class_weight": "balanced",
        }
    else:
        model = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=7,
            l2_regularization=10.0,
            random_state=args.seed,
        )
        model_config = {
            "type": args.model_type,
            "max_iter": 100,
            "max_leaf_nodes": 7,
            "l2_regularization": 10.0,
        }
    train_x = np.asarray([feature_vector(row) for row in training_rows], dtype=np.float64)
    train_y = np.asarray([int(row["label"]) for row in training_rows], dtype=np.int64)
    model.fit(train_x, train_y)

    calibration_x = np.asarray([feature_vector(row) for row in calibration_rows], dtype=np.float64)
    calibration_y = [int(row["label"]) for row in calibration_rows]
    calibration_probabilities = model.predict_proba(calibration_x)[:, 1].tolist()
    threshold = _select_threshold(calibration_probabilities, calibration_y)
    calibration_baseline_scores = [
        _finite_float(row.get("score"), "score", str(row.get("example_id", "<unknown>")))
        for row in calibration_rows
    ]
    baseline_threshold = _select_baseline_threshold(calibration_baseline_scores, calibration_y)

    test_x = np.asarray([feature_vector(row) for row in test_rows], dtype=np.float64)
    test_y = [int(row["label"]) for row in test_rows]
    test_probabilities = model.predict_proba(test_x)[:, 1].tolist()
    test_predictions = [int(p >= threshold["threshold"]) for p in test_probabilities]
    test_metrics = binary_metrics(test_y, test_predictions)
    test_auc = _positive_class_auc(test_probabilities, test_y)
    baseline_test_scores = [
        _finite_float(row.get("score"), "score", str(row.get("example_id", "<unknown>")))
        for row in test_rows
    ]
    baseline_test_predictions = [
        int(score <= baseline_threshold["threshold"]) for score in baseline_test_scores
    ]
    baseline_test_metrics = binary_metrics(test_y, baseline_test_predictions)
    baseline_test_auc = _positive_class_auc([-score for score in baseline_test_scores], test_y)

    calibration_predictions = [int(p >= threshold["threshold"]) for p in calibration_probabilities]
    calibration_metrics = binary_metrics(calibration_y, calibration_predictions)
    feature_names = [
        "claim_score", "fact_mean_score", "claim_minus_fact_mean", "absolute_score_gap",
        "fact_min", "fact_max", "fact_std", "fact_count", "empty_decomposition_fallback",
    ]
    output_rows = []
    for index, (row, probability, prediction) in enumerate(
        zip(test_rows, test_probabilities, test_predictions)
    ):
        output_rows.append({
            "example_id": row["example_id"],
            "sample_index": row["sample_index"],
            "label": int(row["label"]),
            "hallucination_probability": probability,
            "prediction": prediction,
            "baseline_prediction": baseline_test_predictions[index],
            "claim": row.get("claim"),
            "fact_mean_score": row.get("fact_mean_score"),
            "claim_score": row.get("claim_score"),
            "decomposed_facts": row.get("decomposed_facts"),
        })
    write_jsonl(output_dir / "test_predictions.jsonl", output_rows)
    joblib.dump(model, output_dir / "score_classifier.joblib")

    report = {
        "warning": (
            "HaluEval-supervised score calibration; trained on labels from the tune questions. "
            "This is not a zero-shot result and does not evaluate retrieval."
        ),
        "dataset_sha1": actual_dataset_hash,
        "input_run_dir": str(input_dir),
        "n_train_questions": len(train_ids),
        "n_calibration_questions": len(calibration_ids),
        "n_test_questions": len(test_ids),
        "training_example_count": len(training_rows),
        "calibration_example_count": len(calibration_rows),
        "test_example_count": len(test_rows),
        "train_calibration_question_overlap": 0,
        "tune_test_question_overlap": 0,
        "seed": args.seed,
        "calibration_fraction": args.calibration_fraction,
        "threshold_selection": {
            **threshold,
            "rule": "predict hallucinated iff calibrated probability >= threshold",
            "criterion": "maximize mean of calibration accuracy and F1; ties prefer threshold nearest 0.5",
            "calibration_metrics": calibration_metrics,
        },
        "baseline_threshold_selection": {
            **baseline_threshold,
            "rule": "predict hallucinated iff baseline NLI score <= threshold",
            "criterion": "maximize mean of calibration accuracy and F1; ties prefer threshold nearest 0.5",
        },
        "test_metrics": test_metrics,
        "test_hallucination_auc": test_auc,
        "same_calibration_baseline_test_metrics": baseline_test_metrics,
        "same_calibration_baseline_test_auc": baseline_test_auc,
        "delta_vs_same_calibration_baseline": {
            "accuracy": float(test_metrics["accuracy"] - baseline_test_metrics["accuracy"]),
            "f1": float(test_metrics["f1"] - baseline_test_metrics["f1"]),
            "auc": float(test_auc - baseline_test_auc),
        },
        "baseline_input_run_test_metrics": source_report.get("test_metrics"),
        "baseline_input_run_test_auc": source_report.get("test_hallucination_auc"),
        "feature_names": feature_names,
        "model": {
            **model_config,
            "scikit_learn_version": sklearn.__version__,
        },
        "test_confusion_matrix": [[test_metrics["tn"], test_metrics["fp"]],
                                  [test_metrics["fn"], test_metrics["tp"]]],
    }
    save_json(report, output_dir / "results.json")

    print(report["warning"])
    print(f"Questions: train={len(train_ids)} calibration={len(calibration_ids)} test={len(test_ids)}")
    print(f"Calibration threshold={threshold['threshold']:.4f}; "
          f"calibration acc={calibration_metrics['accuracy']:.4f} f1={calibration_metrics['f1']:.4f}")
    print(f"TEST acc={test_metrics['accuracy']:.4f} prec={test_metrics['precision']:.4f} "
          f"rec={test_metrics['recall']:.4f} f1={test_metrics['f1']:.4f} AUC={test_auc:.4f}")
    print(
        f"Same-calibration baseline acc={baseline_test_metrics['accuracy']:.4f} "
        f"f1={baseline_test_metrics['f1']:.4f} AUC={baseline_test_auc:.4f}"
    )
    print(f"Full report: {output_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
