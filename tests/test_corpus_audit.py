import json

import pytest

from scripts.audit_halueval_corpus import corpus_coverage, retrieved_coverage, token_ngrams


def test_token_ngrams_are_normalized_and_unique():
    assert token_ngrams("Alpha beta gamma. ALPHA beta gamma!", 3) == {
        ("alpha", "beta", "gamma"),
        ("beta", "gamma", "alpha"),
        ("gamma", "alpha", "beta"),
    }


def test_corpus_coverage_finds_knowledge_phrases_across_passages(tmp_path):
    passages = tmp_path / "passages.jsonl"
    passages.write_text(
        "\n".join([
            json.dumps({"text": "The answer is alpha beta gamma delta."}),
            json.dumps({"text": "Other unrelated text."}),
        ]) + "\n",
        encoding="utf-8",
    )
    coverage = corpus_coverage(passages, {1: "alpha beta gamma delta epsilon"}, ngram_size=3)
    assert coverage[1] == pytest.approx(2 / 3)


def test_retrieved_coverage_uses_saved_fact_evidence():
    rows = [{
        "example_id": "1:right",
        "result": {
            "facts": [{
                "evidence": [
                    {"text": "alpha beta gamma"},
                    {"text": "gamma delta epsilon"},
                ],
            }],
        },
    }]
    assert retrieved_coverage(rows, {1: "alpha beta gamma delta epsilon"}, ngram_size=3) == [pytest.approx(2 / 3)]
