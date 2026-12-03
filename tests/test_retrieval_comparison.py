from scripts.compare_halueval_retrieval import _bootstrap_deltas, _metric_values
from autofactnli.evaluation import retrieval_diagnostics


def _paired_rows():
    rows = {}
    for sample_index in range(10):
        rows[sample_index] = [
            {
                "label": 0,
                "retrieval_score": 0.8,
                "baseline_score": 0.8,
                "baseline_prediction": 0,
                "classifier_probability": 0.1,
                "classifier_prediction": 0,
            },
            {
                "label": 1,
                "retrieval_score": 0.2,
                "baseline_score": 0.2,
                "baseline_prediction": 1,
                "classifier_probability": 0.9,
                "classifier_prediction": 1,
            },
        ]
    return rows


def test_metric_values_respect_score_orientation_and_unscored_count():
    rows = [
        {"label": 0, "retrieval_score": 0.8},
        {"label": 1, "retrieval_score": 0.2},
        {"label": 1, "retrieval_score": None},
    ]

    metrics = _metric_values(rows, "retrieval", retrieval_threshold=0.5)

    assert metrics["accuracy"] == 1.0
    assert metrics["auc"] == 1.0
    assert metrics["n_unscored"] == 1
    assert metrics["n_total"] == 3


def test_question_bootstrap_keeps_pairs_and_returns_reproducible_intervals():
    paired_rows = _paired_rows()

    first = _bootstrap_deltas(paired_rows, retrieval_threshold=0.5, replicates=100, seed=7)
    second = _bootstrap_deltas(paired_rows, retrieval_threshold=0.5, replicates=100, seed=7)

    assert first == second
    assert first["baseline"]["accuracy"]["confidence_interval_95"] == [0.0, 0.0]
    assert first["classifier"]["auc"]["valid_replicates"] == 100


def test_retrieval_diagnostics_count_no_evidence_fallback_separately_from_unscored():
    rows = [
        {
            "score": 0.0,
            "result": {
                "facts": [
                    {"status": "no_evidence", "evidence": []},
                    {"status": "scored", "evidence": [{"text": "Retrieved passage"}]},
                ],
            },
        },
        {
            "score": None,
            "result": {"facts": [{"status": "retrieval_failed", "evidence": []}]},
        },
    ]

    counts = retrieval_diagnostics(rows)

    assert counts["n_examples_unscored"] == 1
    assert counts["n_examples_with_no_evidence"] == 1
    assert counts["n_examples_with_retrieval_failure"] == 1
    assert counts["n_facts_no_evidence"] == 1
    assert counts["n_facts_retrieval_failed"] == 1
    assert counts["n_evidence_passages"] == 1
