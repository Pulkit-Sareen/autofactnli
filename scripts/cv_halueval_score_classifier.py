"""Screen HaluEval score-classifier settings using nested question-grouped CV.

This command uses only the saved tune rows. The outer folds estimate the performance
of selecting a classifier only when inner-fold accuracy, F1, and AUC all beat the
baseline. It does not evaluate the saved test split.
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from autofactnli.evaluation import binary_metrics, dataset_fingerprint, select_threshold
from autofactnli.utils import ensure_dir, load_json, save_json
from train_halueval_score_classifier import _load_rows, _validate_pair_groups, feature_vector


def _auc(labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """Compute ROC AUC from average ranks, including tied scores."""
    y = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    if len(y) != len(values):
        raise ValueError("AUC labels and scores must have equal length")
    positives = int(np.count_nonzero(y == 1))
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUC requires at least one example from each class")
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    average_ranks = np.cumsum(counts) - (counts - 1) / 2
    positive_counts = np.bincount(inverse, weights=(y == 1).astype(np.int64))
    positive_rank_sum = float(np.dot(average_ranks, positive_counts))
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _metrics(labels: Sequence[int], predictions: Sequence[int], positive_scores: Sequence[float]) -> dict[str, float]:
    result = binary_metrics(labels, predictions)
    return {
        "accuracy": float(result["accuracy"]),
        "f1": float(result["f1"]),
        "auc": _auc(labels, positive_scores),
    }


def _threshold(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    candidates = sorted({0.0, 1.0, *(float(value) for value in probabilities)})
    best: tuple[float, float, float] | None = None
    for candidate in candidates:
        predictions = [int(value >= candidate) for value in probabilities]
        result = binary_metrics(labels, predictions)
        objective = (float(result["accuracy"]) + float(result["f1"])) / 2
        rank = (objective, -abs(candidate - 0.5), -candidate)
        if best is None or rank > best:
            best = rank
            selected = candidate
    if best is None:
        raise ValueError("Cannot select a threshold without validation rows")
    return selected


def _baseline_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    return float(select_threshold(scores, labels, criterion="f1").threshold)


def _candidate_model(config: dict[str, Any], seed: int):
    model_type = config["type"]
    if model_type == "logistic_regression":
        estimator = LogisticRegression(
            C=config["C"],
            class_weight=config["class_weight"],
            max_iter=2000,
            random_state=seed,
        )
        return make_pipeline(StandardScaler(), estimator)
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            class_weight=config["class_weight"],
            random_state=seed,
            n_jobs=1,
        )
    if model_type == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=config["max_leaf_nodes"],
            l2_regularization=config["l2_regularization"],
            random_state=seed,
        )
    raise ValueError(f"Unknown candidate model type: {model_type}")


def _oof_probabilities(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    config: dict[str, Any],
    folds: int,
    seed: int,
) -> np.ndarray:
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    probabilities = np.full(len(y), np.nan, dtype=float)
    for train_indices, validation_indices in splitter.split(x, y, groups):
        model = _candidate_model(config, seed)
        model.fit(x[train_indices], y[train_indices])
        probabilities[validation_indices] = model.predict_proba(x[validation_indices])[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("Cross-validation did not produce exactly one probability per tune row")
    return probabilities


def _choose_candidate(
    candidate_metrics: dict[str, dict[str, float]],
    baseline_metrics: dict[str, float],
) -> tuple[str | None, dict[str, Any]]:
    eligible = []
    for name, metrics in candidate_metrics.items():
        deltas = {metric: metrics[metric] - baseline_metrics[metric] for metric in baseline_metrics}
        if all(delta > 0 for delta in deltas.values()):
            eligible.append((sum(deltas.values()) / len(deltas), name, deltas))
    if not eligible:
        return None, {"reason": "no candidate improved accuracy, F1, and AUC together"}
    eligible.sort(key=lambda item: (-item[0], item[1]))
    _, name, deltas = eligible[0]
    return name, {"reason": "best average improvement among candidates improving all metrics", "deltas": deltas}


def _paired_bootstrap(
    labels: np.ndarray,
    baseline_predictions: np.ndarray,
    baseline_scores: np.ndarray,
    candidate_predictions: np.ndarray,
    candidate_scores: np.ndarray,
    groups: np.ndarray,
    fold_ids: np.ndarray,
    seed: int,
    repetitions: int,
) -> dict[str, dict[str, float]]:
    unique_groups = np.unique(groups)
    group_rows = {group: np.flatnonzero(groups == group) for group in unique_groups}
    group_folds = {group: int(fold_ids[group_rows[group][0]]) for group in unique_groups}
    fold_groups = {
        fold: [group for group in unique_groups if group_folds[group] == fold]
        for fold in np.unique(fold_ids)
    }
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in ("accuracy", "f1", "auc")}
    for _ in range(repetitions):
        sampled_groups = [
            group
            for fold in sorted(fold_groups)
            for group in rng.choice(fold_groups[fold], size=len(fold_groups[fold]), replace=True)
        ]
        sampled_rows = np.concatenate([group_rows[group] for group in sampled_groups])
        y = labels[sampled_rows]
        metrics_by_model = []
        for predictions, scores in (
            (baseline_predictions, baseline_scores),
            (candidate_predictions, candidate_scores),
        ):
            result = binary_metrics(y, predictions[sampled_rows])
            auc_values = []
            offset = 0
            for fold in sorted(fold_groups):
                fold_sample_count = sum(len(group_rows[group]) for group in sampled_groups
                                        if group_folds[group] == fold)
                fold_rows = sampled_rows[offset : offset + fold_sample_count]
                offset += fold_sample_count
                if fold_sample_count:
                    auc_values.append(_auc(labels[fold_rows], scores[fold_rows]))
            metrics_by_model.append({
                "accuracy": float(result["accuracy"]),
                "f1": float(result["f1"]),
                "auc": float(np.mean(auc_values)),
            })
        for metric in draws:
            draws[metric].append(metrics_by_model[1][metric] - metrics_by_model[0][metric])
    return {
        metric: {
            "lower_95": float(np.quantile(values, 0.025)),
            "upper_95": float(np.quantile(values, 0.975)),
            "probability_delta_positive": float(np.mean(np.asarray(values) > 0)),
        }
        for metric, values in draws.items()
    }


def run_nested_cv(
    rows: Sequence[dict[str, Any]],
    seed: int = 2026,
    outer_folds: int = 5,
    inner_folds: int = 4,
    bootstrap_repetitions: int = 5000,
) -> dict[str, Any]:
    _validate_pair_groups(rows, "tune")
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    groups = np.asarray([int(row["sample_index"]) for row in rows], dtype=np.int64)
    x = np.asarray([feature_vector(row) for row in rows], dtype=np.float64)
    baseline_scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if not np.isfinite(baseline_scores).all():
        raise ValueError("Baseline score features must all be finite")
    if len(np.unique(groups)) < outer_folds:
        raise ValueError("Not enough tune question groups for the requested outer folds")

    candidate_configs: list[dict[str, Any]] = [
        {
            "type": "logistic_regression",
            "C": c_value,
            "class_weight": class_weight,
        }
        for c_value in (0.01, 0.1, 1.0, 10.0)
        for class_weight in (None, "balanced")
    ]
    candidate_configs.extend(
        {
            "type": "random_forest",
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "class_weight": class_weight,
        }
        for max_depth in (3, 5, None)
        for min_samples_leaf in (10, 20)
        for class_weight in (None, "balanced")
    )
    candidate_configs.extend(
        {
            "type": "hist_gradient_boosting",
            "max_leaf_nodes": max_leaf_nodes,
            "l2_regularization": l2_regularization,
        }
        for max_leaf_nodes in (7, 15)
        for l2_regularization in (1.0, 10.0)
    )
    outer_splitter = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    baseline_oof_predictions = np.full(len(rows), -1, dtype=np.int64)
    candidate_oof_predictions = np.full(len(rows), -1, dtype=np.int64)
    candidate_oof_scores = np.full(len(rows), np.nan, dtype=float)
    fold_ids = np.full(len(rows), -1, dtype=np.int64)
    baseline_oof_scores = -baseline_scores
    fold_reports: list[dict[str, Any]] = []

    for fold_number, (outer_train, outer_validation) in enumerate(
        outer_splitter.split(x, labels, groups), start=1
    ):
        fold_ids[outer_validation] = fold_number
        train_x, train_y, train_groups = x[outer_train], labels[outer_train], groups[outer_train]
        inner_splitter = StratifiedGroupKFold(
            n_splits=inner_folds, shuffle=True, random_state=seed + fold_number
        )
        inner_baseline_scores = baseline_scores[outer_train]
        baseline_threshold = _baseline_threshold(inner_baseline_scores, train_y)
        baseline_inner_predictions = (inner_baseline_scores <= baseline_threshold).astype(np.int64)
        baseline_inner_metrics = _metrics(train_y, baseline_inner_predictions, -inner_baseline_scores)

        candidates: dict[str, dict[str, Any]] = {}
        for config in candidate_configs:
            candidate_name = ", ".join(
                f"{key}={value if value is not None else 'none'}"
                for key, value in config.items()
            )
            probabilities = _oof_probabilities(
                train_x, train_y, train_groups, config, inner_folds, seed + fold_number
            )
            threshold = _threshold(probabilities, train_y)
            predictions = (probabilities >= threshold).astype(np.int64)
            candidates[candidate_name] = {
                "config": config,
                "threshold": threshold,
                "metrics": _metrics(train_y, predictions, probabilities),
            }

        selected_name, selection = _choose_candidate(
            {name: candidate["metrics"] for name, candidate in candidates.items()},
            baseline_inner_metrics,
        )
        baseline_oof_predictions[outer_validation] = (
            baseline_scores[outer_validation] <= baseline_threshold
        ).astype(np.int64)
        baseline_model = "baseline"
        selected_threshold = baseline_threshold
        selected_config: dict[str, Any] | None = None

        if selected_name is not None:
            selected_config = candidates[selected_name]
            model = _candidate_model(selected_config["config"], seed + fold_number)
            model.fit(train_x, train_y)
            candidate_oof_scores[outer_validation] = model.predict_proba(x[outer_validation])[:, 1]
            selected_threshold = float(selected_config["threshold"])
            candidate_oof_predictions[outer_validation] = (
                candidate_oof_scores[outer_validation] >= selected_threshold
            ).astype(np.int64)
            baseline_model = selected_name
        else:
            candidate_oof_scores[outer_validation] = baseline_oof_scores[outer_validation]
            candidate_oof_predictions[outer_validation] = baseline_oof_predictions[outer_validation]

        fold_reports.append({
            "fold": fold_number,
            "outer_train_questions": int(len(np.unique(train_groups))),
            "outer_validation_questions": int(len(np.unique(groups[outer_validation]))),
            "inner_baseline_metrics": baseline_inner_metrics,
            "selected_candidate": selected_name,
            "selection": selection,
            "applied_threshold": selected_threshold,
            "applied_model": baseline_model,
            "selected_candidate_inner_metrics": (
                selected_config["metrics"] if selected_config is not None else None
            ),
        })

    if (baseline_oof_predictions < 0).any() or (candidate_oof_predictions < 0).any():
        raise ValueError("Outer cross-validation did not predict every tune row exactly once")
    observed_baseline = _metrics(labels, baseline_oof_predictions, baseline_oof_scores)
    candidate_metrics = _metrics(labels, candidate_oof_predictions, candidate_oof_scores)
    observed_candidate = {
        **candidate_metrics,
        "auc": float(np.average([
            _auc(
                labels[fold_ids == fold],
                candidate_oof_scores[fold_ids == fold],
            )
            for fold in np.unique(fold_ids)
        ], weights=[
            int(np.count_nonzero(fold_ids == fold))
            for fold in np.unique(fold_ids)
        ])),
    }
    observed_baseline["auc"] = float(np.average([
        _auc(labels[fold_ids == fold], baseline_oof_scores[fold_ids == fold])
        for fold in np.unique(fold_ids)
    ], weights=[
        int(np.count_nonzero(fold_ids == fold))
        for fold in np.unique(fold_ids)
    ]))
    intervals = _paired_bootstrap(
        labels, baseline_oof_predictions, baseline_oof_scores,
        candidate_oof_predictions, candidate_oof_scores, groups, fold_ids,
        seed + 100_000, bootstrap_repetitions,
    )
    return {
        "protocol": (
            "Nested question-grouped cross-validation on tune rows only. Each outer-fold "
            "classifier is selected only when inner-fold accuracy, F1, and AUC all exceed "
            "the inner baseline; otherwise that fold uses the baseline."
        ),
        "n_questions": int(len(np.unique(groups))),
        "n_examples": int(len(rows)),
        "outer_folds": outer_folds,
        "inner_folds": inner_folds,
        "candidate_grid": candidate_configs,
        "baseline_oof_metrics": observed_baseline,
        "selected_method_oof_metrics": observed_candidate,
        "delta_selected_method_minus_baseline": {
            metric: observed_candidate[metric] - observed_baseline[metric]
            for metric in observed_baseline
        },
        "paired_question_bootstrap_95_percent_intervals_for_delta": intervals,
        "folds": fold_reports,
        "notes": [
            "CV results screen the model-selection procedure and are not fresh-test metrics.",
            "The saved test split is not read or evaluated by this script.",
            "If the fresh-test result has already been inspected, reserve another test set for a final claim.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True, help="evaluation run containing tune_results.jsonl")
    parser.add_argument("--output-dir", required=True, help="new directory for CV report")
    parser.add_argument("--dataset", default="data/halueval/qa_data.json")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    args = parser.parse_args(argv)
    if args.outer_folds < 2 or args.inner_folds < 2:
        raise ValueError("Outer and inner folds must both be at least 2")
    if args.bootstrap_repetitions < 100:
        raise ValueError("At least 100 bootstrap repetitions are required")

    input_dir = Path(args.input_dir)
    output_dir = ensure_dir(args.output_dir)
    source_report = load_json(input_dir / "results.json")
    actual_fingerprint = dataset_fingerprint(args.dataset)
    if source_report.get("dataset_sha1") != actual_fingerprint:
        raise ValueError("Input evaluation report was created from a different HaluEval dataset")
    rows = _load_rows(input_dir / "tune_results.jsonl")
    report = run_nested_cv(
        rows, args.seed, args.outer_folds, args.inner_folds, args.bootstrap_repetitions
    )
    report["dataset_sha1"] = actual_fingerprint
    report["input_run_dir"] = str(input_dir)
    save_json(report, output_dir / "cross_validation.json")

    print("Nested grouped CV on tune questions only; saved test split was not evaluated.")
    for model_key in ("baseline_oof_metrics", "selected_method_oof_metrics"):
        metrics = report[model_key]
        print(
            f"{model_key}: acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"AUC={metrics['auc']:.4f}"
        )
    delta = report["delta_selected_method_minus_baseline"]
    intervals = report["paired_question_bootstrap_95_percent_intervals_for_delta"]
    for metric in ("accuracy", "f1", "auc"):
        ci = intervals[metric]
        print(
            f"delta {metric}={delta[metric]:+.4f} "
            f"95% CI [{ci['lower_95']:+.4f}, {ci['upper_95']:+.4f}]"
        )
    print(f"Full report: {output_dir / 'cross_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
