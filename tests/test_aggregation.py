"""Offline unit tests: aggregation, parsing, chunking, metrics, thresholds and splits."""
import math

import pytest

from autofactnli.aggregation import (VERDICT_FACTUAL, VERDICT_HALLUCINATED, VERDICT_UNSCORED, aggregate_evidence_scores,
                                     clean_scores, is_hallucinated, sentence_score, verdict_for)
from autofactnli.config import Config, load_config
from autofactnli.corpus import chunk_words
from autofactnli.decomposition import DEMONSTRATIONS, parse_facts, render_default_prompt, render_prompt
from autofactnli.evaluation import (QASample, binary_metrics, evaluate_scores, make_examples, make_splits,
                                    hallucination_auc, make_knowledge_examples, select_threshold)
from autofactnli.nli import (HFClassifierScorer, TrueT5Scorer, attrscore_label_score,
                             true_t5_entailment_score)


def test_sentence_score_is_mean():
    assert sentence_score([1.0, 0.0, 0.5]) == pytest.approx(0.5)


def test_threshold_rule_is_inclusive():
    assert is_hallucinated(0.5, 0.5) is True      # score <= threshold -> hallucinated
    assert is_hallucinated(0.5001, 0.5) is False
    assert verdict_for(0.2, 0.5) == VERDICT_HALLUCINATED
    assert verdict_for(0.9, 0.5) == VERDICT_FACTUAL


def test_nan_and_missing_handling():
    nan = float("nan")
    assert sentence_score([1.0, nan, None]) == pytest.approx(1.0)          # skip policy
    assert sentence_score([1.0, nan, None], "zero") == pytest.approx(1 / 3)  # zero policy
    assert sentence_score([]) is None and sentence_score([nan]) is None
    assert verdict_for(None, 0.5) == VERDICT_UNSCORED and verdict_for(nan, 0.5) == VERDICT_UNSCORED
    assert clean_scores([0.2, math.inf, "x"]) == [0.2]
    with pytest.raises(ValueError):
        clean_scores([1.0], "bogus")


def test_evidence_max():
    assert aggregate_evidence_scores([0.1, 0.9, float("nan")]) == pytest.approx(0.9)
    assert aggregate_evidence_scores([float("nan")]) is None


def test_parse_facts_handles_messy_output():
    raw = "- Paris is in France.\n* paris is in france.\n1. The tower is tall.\nNO FACTS\n\nText: echoed prompt\n- ignored"
    assert parse_facts(raw) == ["Paris is in France.", "The tower is tall."]
    assert parse_facts("NO FACTS") == [] and parse_facts("") == [] and parse_facts(None) == []
    assert len(parse_facts("\n".join(f"- fact number {i} here" for i in range(50)), max_facts=5)) == 5


def test_prompt_has_eight_shots_and_custom_template():
    assert len(DEMONSTRATIONS) == 8
    prompt = render_default_prompt("X is Y.")
    assert prompt.count("Text:") == 9 and prompt.rstrip().endswith("Facts:")
    assert render_prompt("a {b}", "Say: {text}") == "Say: a {b}"
    with pytest.raises(ValueError):
        render_prompt("t", "no placeholder")


def test_chunking():
    words = " ".join(f"w{i}" for i in range(250))
    chunks = chunk_words(words, 100, 0, 5)
    assert [len(c.split()) for c in chunks] == [100, 100, 50]
    assert chunk_words("", 10) == []
    assert len(chunk_words("a b c", 100, 0, 10)) == 1  # a lone short chunk is kept
    with pytest.raises(ValueError):
        chunk_words("a b", 5, 5)


def test_binary_metrics_and_confusion():
    m = binary_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["accuracy"] == pytest.approx(0.6) and m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    z = binary_metrics([0, 0], [0, 0])  # no positives: zero-division safe
    assert z["precision"] == 0.0 and z["f1"] == 0.0


def test_select_threshold_separable_and_inclusive():
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [1, 1, 0, 0]  # low score = hallucinated
    sel = select_threshold(scores, labels, "f1")
    assert sel.threshold == pytest.approx(0.2) and sel.tune_value == pytest.approx(1.0)
    assert sel.n_candidates == 4 and sel.n_unscored == 0
    sel_grid = select_threshold(scores, labels, "accuracy", grid=[0.0, 0.5, 1.0])
    assert sel_grid.threshold == pytest.approx(0.5)


def test_select_threshold_ignores_unscored_and_rejects_empty():
    sel = select_threshold([0.1, None, 0.9, float("nan")], [1, 1, 0, 0])
    assert sel.n_scored == 2 and sel.n_unscored == 2
    with pytest.raises(ValueError):
        select_threshold([None], [1])


def test_evaluate_scores_applies_fixed_threshold():
    r = evaluate_scores([0.1, 0.9, None], [1, 0, 1], 0.5)
    assert r["tp"] == 1 and r["tn"] == 1 and r["n_unscored"] == 1
    assert r["confusion_matrix"]["matrix"] == [[1, 0], [0, 1]]


def test_splits_are_disjoint_reproducible_and_question_grouped():
    samples = [QASample(i, f"question {i % 40}", "r", "h") for i in range(120)]  # each question appears 3x
    a = make_splits(samples, 10, 10, seed=7)
    b = make_splits(samples, 10, 10, seed=7)
    assert a == b and a != make_splits(samples, 10, 10, seed=8)
    tune, test = a
    assert not set(tune) & set(test)
    q = {s.index: s.question for s in samples}
    assert not {q[i] for i in tune} & {q[i] for i in test}   # no question straddles splits
    with pytest.raises(ValueError):
        make_splits(samples, 70, 70, seed=1)  # needs ~48 unique questions (groups of 3) but only 40 exist


def test_examples_have_two_labels_per_sample():
    samples = [QASample(0, "Who?", "Right", "Wrong")]
    ex = make_examples(samples, [0], "question_answer")
    assert [(e.label, e.text) for e in ex] == [(0, "Question: Who? Answer: Right"), (1, "Question: Who? Answer: Wrong")]
    assert make_examples(samples, [0], "answer")[1].text == "Wrong"


def test_knowledge_examples_use_dataset_knowledge_and_full_claim():
    samples = [QASample(0, "Who?", "Right", "Wrong", "Evidence text.")]
    examples = make_knowledge_examples(samples, [0])
    assert [(e.premise, e.hypothesis, e.label) for e in examples] == [
        ("Evidence text.", "Question: Who? Answer: Right", 0),
        ("Evidence text.", "Question: Who? Answer: Wrong", 1),
    ]
    with pytest.raises(ValueError, match="knowledge"):
        make_knowledge_examples([QASample(0, "Who?", "Right", "Wrong")], [0])


def test_knowledge_fact_evaluation_decomposes_and_averages_per_claim(tmp_path):
    from scripts.evaluate_halueval_knowledge import decompose_examples, score_fact_rows
    from autofactnli.decomposition import Decomposer
    from autofactnli.evaluation import LabeledExample
    from autofactnli.nli import NLIScorer

    class FixedDecomposer(Decomposer):
        def decompose(self, texts):
            return [["Fact one.", "Fact two."] if "Right" in text else [] for text in texts]

    class FixedScorer(NLIScorer):
        def score_pairs(self, pairs):
            assert all(premise == "Evidence." for premise, _ in pairs)
            return [
                0.8 if hypothesis == "Fact one." else
                0.4 if hypothesis == "Fact two." else
                0.1 if hypothesis == "Question: Who? Answer: Right" else
                0.2
                for _, hypothesis in pairs
            ]

    examples = [
        LabeledExample("0:right", 0, "Question: Who? Answer: Right", 0),
        LabeledExample("0:hallucinated", 0, "Question: Who? Answer: Wrong", 1),
    ]
    rows = decompose_examples(FixedDecomposer(), examples, batch_size=2)
    assert rows[0]["facts"] == ["Fact one.", "Fact two."]
    assert rows[1]["decomposition_status"] == "empty_fallback"
    assert rows[1]["facts"] == [examples[1].text]

    samples_by_index = {0: QASample(0, "Who?", "Right", "Wrong", "Evidence.")}
    saved = score_fact_rows(FixedScorer(), rows, samples_by_index, tmp_path / "scores.jsonl",
                            batch_size=3, nan_policy="skip")
    assert saved[0]["fact_mean_score"] == pytest.approx(0.6)
    assert saved[0]["claim_score"] == pytest.approx(0.1)
    assert saved[0]["score"] == pytest.approx(0.35)
    assert saved[1]["fact_mean_score"] == pytest.approx(0.2)
    assert saved[1]["claim_score"] == pytest.approx(0.2)
    assert saved[1]["score"] == pytest.approx(0.2)
    assert len(saved[0]["decomposed_facts"]) == 2
    assert "facts" not in saved[0]


def test_hallucination_auc_uses_lower_entailment_as_positive():
    assert hallucination_auc([0.9, 0.1, 0.8, 0.2], [0, 1, 0, 1]) == pytest.approx(1.0)
    assert hallucination_auc([0.1, 0.9, 0.2, 0.8], [0, 1, 0, 1]) == pytest.approx(0.0)
    assert hallucination_auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)


def test_entailment_label_is_resolved_by_name_not_guessed():
    f = HFClassifierScorer.resolve_entailment_index
    assert f({0: "contradiction", 1: "neutral", 2: "entailment"}, "entailment", None) == 2
    assert f({0: "entailment", 1: "not_entailment"}, "entailment", None) == 0
    with pytest.raises(ValueError):
        f({0: "LABEL_0", 1: "LABEL_1"}, "entailment", None)   # ambiguous -> refuse
    assert f({0: "LABEL_0", 1: "LABEL_1"}, "entailment", 1) == 1  # explicit index allowed
    with pytest.raises(ValueError):
        f({0: "a", 1: "b"}, "entailment", 5)


def test_true_t5_binary_label_score_and_invalid_label_ids():
    # Vocabulary positions 1 and 2 represent TRUE's documented '0' and '1'.
    score, mass = true_t5_entailment_score([0.0, 1.0, 3.0, -2.0], 1, 2)
    assert score == pytest.approx(math.exp(2) / (1 + math.exp(2)))
    assert 0 < mass < 1
    nan_score, nan_mass = true_t5_entailment_score([0.0, math.nan], 0, 1)
    assert math.isnan(nan_score) and math.isnan(nan_mass)
    with pytest.raises(ValueError, match="outside"):
        true_t5_entailment_score([0.0], 0, 1)


def test_attrscore_label_interpretation_refuses_unknown_generation():
    assert attrscore_label_score("Attributable") == 1.0
    assert attrscore_label_score("contradictory.") == 0.0
    assert attrscore_label_score("Extrapolatory") == 0.0
    assert math.isnan(attrscore_label_score("Attributable because ..."))


def test_true_t5_loading_error_is_not_replaced_with_mock_scoring():
    class UnloadableTrueT5(TrueT5Scorer):
        def _ensure_loaded(self):
            raise OSError("checkpoint unavailable")

    with pytest.raises(OSError, match="checkpoint unavailable"):
        UnloadableTrueT5(Config().nli).score_pairs([("evidence", "claim")])


def test_config_defaults_match_yaml_and_validation_and_overrides():
    from pathlib import Path

    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    assert load_config(yaml_path) == Config()
    assert Config().nli.backend == "attrscore_t5"
    assert Config().nli.checkpoint == "osunlp/attrscore-flan-t5-xl"
    assert load_config(None, ["retrieval.top_k=3", "aggregation.threshold=0.7"]).retrieval.top_k == 3
    with pytest.raises(ValueError):
        load_config(None, ["retrieval.top_k=0"])
    with pytest.raises(ValueError):
        Config.from_dict({"retrieval": {"typo_key": 1}})
    with pytest.raises(ValueError):
        Config.from_dict({"nonsense": {}})
