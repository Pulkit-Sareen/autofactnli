import json

import pytest

from autofactnli.evaluation import dataset_fingerprint
from autofactnli.utils import save_json, write_jsonl
from scripts.cv_halueval_score_classifier import _choose_candidate, run_nested_cv
from scripts.train_halueval_score_classifier import (
    _select_baseline_threshold,
    _select_threshold,
    _split_tune_groups,
    feature_vector,
    main,
    _positive_class_auc,
)


def test_score_classifier_features_use_claim_and_fact_scores():
    row = {
        "example_id": "4:right",
        "claim_score": 0.6,
        "fact_mean_score": 0.4,
        "decomposition_status": "ok",
        "decomposed_facts": [{"score": 0.2}, {"score": 0.6}],
    }
    assert feature_vector(row) == pytest.approx([0.6, 0.4, 0.2, 0.2, 0.2, 0.6, 0.2, 2.0, 0.0])


def test_score_classifier_rejects_missing_score_features():
    with pytest.raises(ValueError, match="claim_score"):
        feature_vector({
            "example_id": "4:right",
            "fact_mean_score": 0.4,
            "decomposed_facts": [{"score": 0.4}],
        })


def test_tune_group_split_is_reproducible_disjoint_and_question_grouped():
    rows = [
        {"sample_index": i, "label": label}
        for i in range(50)
        for label in (0, 1)
    ]
    train_a, cal_a = _split_tune_groups(rows, 0.2, 9)
    train_b, cal_b = _split_tune_groups(rows, 0.2, 9)
    assert (train_a, cal_a) == (train_b, cal_b)
    assert not train_a & cal_a
    assert len(cal_a) == 10 and len(train_a) == 40


def test_combined_threshold_optimizes_accuracy_and_f1():
    selected = _select_threshold([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert selected["accuracy"] == 1.0
    assert selected["f1"] == 1.0


def test_baseline_threshold_uses_the_same_calibration_objective():
    selected = _select_baseline_threshold([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    assert selected["accuracy"] == 1.0
    assert selected["f1"] == 1.0


def test_auc_uses_higher_probability_for_positive_class():
    assert _positive_class_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0


def test_cv_candidate_selection_requires_all_metrics_to_improve():
    baseline = {"accuracy": 0.7, "f1": 0.7, "auc": 0.7}
    candidates = {
        "auc_only": {"accuracy": 0.69, "f1": 0.7, "auc": 0.9},
        "all_metrics": {"accuracy": 0.71, "f1": 0.72, "auc": 0.71},
    }
    selected, result = _choose_candidate(candidates, baseline)
    assert selected == "all_metrics"
    assert result["reason"].startswith("best average")


def test_nested_cv_runs_only_with_question_grouped_rows():
    rows = []
    for sample_index in range(30):
        for label in (0, 1):
            score = 0.25 if label == 0 else 0.75
            rows.append({
                "example_id": f"{sample_index}:{label}",
                "sample_index": sample_index,
                "label": label,
                "score": score,
                "claim_score": score,
                "fact_mean_score": score,
                "decomposition_status": "ok",
                "decomposed_facts": [{"fact": "sample fact", "score": score}],
            })
    report = run_nested_cv(
        rows, seed=7, outer_folds=3, inner_folds=2, bootstrap_repetitions=100
    )
    assert report["n_questions"] == 30
    assert len(report["folds"]) == 3
    assert report["paired_question_bootstrap_95_percent_intervals_for_delta"]["auc"]["lower_95"] <= (
        report["paired_question_bootstrap_95_percent_intervals_for_delta"]["auc"]["upper_95"]
    )


def test_classifier_cli_writes_predictions_and_report_without_test_leakage(tmp_path):
    dataset_path = tmp_path / "qa_data.json"
    dataset_path.write_text("{}", encoding="utf-8")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    tune_indices = list(range(20))
    test_indices = list(range(20, 24))

    def rows_for(indices):
        rows = []
        for sample_index in indices:
            for label in (0, 1):
                score = 0.75 if label == 0 else 0.25
                rows.append({
                    "example_id": f"{sample_index}:{label}",
                    "sample_index": sample_index,
                    "label": label,
                    "score": score,
                    "claim_score": score,
                    "fact_mean_score": score,
                    "decomposition_status": "ok",
                    "decomposed_facts": [{"fact": "sample fact", "score": score}],
                })
        return rows

    write_jsonl(input_dir / "tune_results.jsonl", rows_for(tune_indices))
    write_jsonl(input_dir / "test_results.jsonl", rows_for(test_indices))
    save_json({
        "dataset_sha1": dataset_fingerprint(dataset_path),
        "tune_indices": tune_indices,
        "test_indices": test_indices,
    }, input_dir / "splits.json")
    save_json({"dataset_sha1": dataset_fingerprint(dataset_path)}, input_dir / "results.json")

    output_dir = tmp_path / "output"
    assert main([
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        "--dataset", str(dataset_path),
        "--model-type", "random_forest",
    ]) == 0

    report = json.loads((output_dir / "results.json").read_text(encoding="utf-8"))
    predictions = (output_dir / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert report["n_train_questions"] == 16
    assert report["n_calibration_questions"] == 4
    assert report["n_test_questions"] == 4
    assert report["model"]["type"] == "random_forest"
    assert report["tune_test_question_overlap"] == 0
    assert report["test_metrics"]["accuracy"] == 1.0
    assert report["same_calibration_baseline_test_metrics"]["accuracy"] == 1.0
    assert report["delta_vs_same_calibration_baseline"]["accuracy"] == 0.0
    assert len(predictions) == 8
    assert all("baseline_prediction" in json.loads(row) for row in predictions)
    assert (output_dir / "score_classifier.joblib").is_file()
