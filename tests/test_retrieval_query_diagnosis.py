from scripts.diagnose_retrieval_queries import _manual_sample, _summarize, build_queries


def _example(example_id, label, fact):
    return {
        "example_id": example_id,
        "label": label,
        "result": {
            "text": "Question: Which answer is correct? Answer: sample answer",
            "facts": [{"fact": fact}],
        },
    }


def test_build_queries_matches_current_context_plus_fact_and_adds_controls():
    rows = build_queries(_example("10:right", 0, "The answer is correct."))

    assert rows == [{
        "example_id": "10:right",
        "sample_index": 10,
        "label": 0,
        "fact_index": 0,
        "fact": "The answer is correct.",
        "question_plus_fact": "Question: Which answer is correct? The answer is correct.",
        "fact_only": "The answer is correct.",
        "question_only": "Question: Which answer is correct?",
    }]


def test_summary_compares_top_k_results_for_matched_fact_queries():
    rows = []
    for mode, ids in (
        ("question_plus_fact", ["a", "b"]),
        ("fact_only", ["a", "c"]),
        ("question_only", ["d", "e"]),
    ):
        rows.append({
            "example_id": "10:right",
            "fact_index": 0,
            "query_mode": mode,
            "hits": [
                {"passage_id": passage_id, "title": passage_id, "retrieval_score": 0.8 - i / 10}
                for i, passage_id in enumerate(ids)
            ],
        })

    summary = _summarize(rows, top_k=2)

    overlap = summary["retrieval_set_comparison"]["question_plus_fact_vs_fact_only"]
    assert overlap["mean_top_k_jaccard"] == 1 / 3
    assert overlap["top1_same_fraction"] == 1.0
    assert summary["query_modes"]["question_only"]["n_queries"] == 1


def test_manual_sample_is_balanced_and_initializes_each_judgment():
    rows = []
    for question_id in (4, 8):
        for label, kind in ((0, "right"), (1, "hallucinated")):
            row = {
                **build_queries(_example(f"{question_id}:{kind}", label, f"fact {label}."))[0],
                "hits_by_mode": {
                    mode: [{"rank": 1, "passage_id": f"{mode}-{question_id}-{label}"}]
                    for mode in ("question_plus_fact", "fact_only", "question_only")
                },
            }
            rows.append(row)

    review = _manual_sample(rows, sample_questions=2, seed=3)

    assert len(review) == 4
    assert len({row["review_pair_id"] for row in review}) == 2
    assert all("label" not in row and "example_id" not in row for row in review)
    assert all(
        judgment["relevance"] == ""
        for row in review
        for judgments in row["judgments"].values()
        for judgment in judgments
    )
