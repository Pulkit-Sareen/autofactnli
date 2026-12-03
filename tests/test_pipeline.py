"""Offline end-to-end tests using mock components (no models, no downloads)."""
import json
import sys

import numpy as np
import pytest

from autofactnli.aggregation import VERDICT_FACTUAL, VERDICT_HALLUCINATED, VERDICT_UNSCORED
from autofactnli.config import Config
from autofactnli.corpus import Document, build_passages, iter_documents, prepare_corpus, read_passages
from autofactnli.decomposition import Decomposer, MockDecomposer
from autofactnli.demo_data import DEMO_DOCUMENTS
from autofactnli.nli import MockNLIScorer, NLIScorer
from autofactnli.pipeline import AutoFactNLI
from autofactnli.retrieval import HashingEmbedder, PassageIndex, Retriever


def make_pipeline(tmp_path, decomposer=None, scorer=None, retriever=None, **kw):
    cfg = Config()
    docs = [Document(d["id"], d["title"], d["text"]) for d in DEMO_DOCUMENTS]
    emb = HashingEmbedder(256)
    index = PassageIndex.build(list(build_passages(docs, cfg.corpus)), emb, backend="numpy")
    index.save(tmp_path / "idx")
    retriever = retriever or Retriever(emb, index_dir=tmp_path / "idx", top_k=3)
    return AutoFactNLI(decomposer or MockDecomposer(), retriever, scorer or MockNLIScorer(), threshold=0.8, top_k=3, **kw)


def test_supported_scores_higher_than_unsupported_and_structure(tmp_path):
    pipe = make_pipeline(tmp_path)
    good = pipe.check_sentence("The Eiffel Tower is in Paris and was completed in 1889.")
    bad = pipe.check_sentence("The Eiffel Tower is in Berlin and was completed in 1950.")
    assert good.score > bad.score
    assert good.verdict == VERDICT_FACTUAL and bad.verdict == VERDICT_HALLUCINATED
    assert len(good.facts) == 2 and good.threshold == 0.8
    f = good.facts[0]
    assert f.status == "scored" and 1 <= len(f.evidence) <= 3 and f.evidence[0].text
    d = good.to_dict()
    json.dumps(d)  # fully JSON-serialisable
    assert {"text", "facts", "score", "threshold", "verdict"} <= set(d)


def test_reclassify_without_recompute(tmp_path):
    res = make_pipeline(tmp_path).check_sentence("The Eiffel Tower is in Berlin and was completed in 1950.")
    assert res.with_threshold(0.0).verdict == VERDICT_FACTUAL and res.with_threshold(1.0).verdict == VERDICT_HALLUCINATED


def test_index_save_load_roundtrip_and_meta(tmp_path):
    emb = HashingEmbedder(64)
    docs = [Document("a", "A", "alpha beta gamma delta epsilon zeta"), Document("b", "B", "one two three four five six")]
    idx = PassageIndex.build(list(build_passages(docs, Config().corpus)), emb, backend="numpy")
    idx.save(tmp_path / "i")
    loaded = PassageIndex.load(tmp_path / "i")
    assert loaded.meta["dim"] == 64 and loaded.meta["n_passages"] == 2 and loaded.meta["embedding_model"] == "hashing-embedder"
    hits = Retriever(emb, index=loaded, top_k=1).retrieve(["alpha beta gamma"])
    assert hits[0][0].doc_id == "a" and hits[0][0].rank == 1
    with pytest.raises(FileNotFoundError):
        PassageIndex.load(tmp_path / "missing")


def test_retriever_blank_query_and_k_larger_than_corpus(tmp_path):
    pipe = make_pipeline(tmp_path)
    out = pipe.retriever.retrieve(["", "Eiffel Tower Paris"], top_k=50)
    assert out[0] == [] and 0 < len(out[1]) <= len(pipe.retriever.index.passages)


def test_empty_decomposition_fallback_and_unscored(tmp_path):
    class Empty(Decomposer):
        name = "empty"

        def decompose(self, texts):
            return [[] for _ in texts]

    fb = make_pipeline(tmp_path, decomposer=Empty()).check_sentence("The Eiffel Tower is in Paris.")
    assert fb.decomposition_status == "empty_fallback" and len(fb.facts) == 1 and fb.score is not None
    un = make_pipeline(tmp_path, decomposer=Empty(), empty_decomposition_policy="unscored").check_sentence("The Eiffel Tower is in Paris.")
    assert un.score is None and un.verdict == VERDICT_UNSCORED and un.warnings


def test_decomposer_failure_is_contained(tmp_path):
    class Boom(Decomposer):
        name = "boom"

        def decompose(self, texts):
            raise RuntimeError("api down")

    res = make_pipeline(tmp_path, decomposer=Boom()).check_sentences(["The Eiffel Tower is in Paris.", "Mount Kilimanjaro is in Tanzania."])
    assert all(r.decomposition_status == "failed" and r.score is not None and r.warnings for r in res)


def test_retrieval_failure_uses_no_evidence_policy(tmp_path):
    class BadRetriever:
        def retrieve(self, queries, top_k=None):
            raise OSError("index unreadable")

    zero = make_pipeline(tmp_path, retriever=BadRetriever()).check_sentence("The Eiffel Tower is in Paris.")
    assert zero.score == 0.0 and zero.facts[0].status == "retrieval_failed" and any("retrieval_failed" in w for w in zero.warnings)
    skip = make_pipeline(tmp_path, retriever=BadRetriever(), no_evidence_policy="skip").check_sentence("The Eiffel Tower is in Paris.")
    assert skip.score is None and skip.verdict == VERDICT_UNSCORED


def test_nan_scores_and_nli_exception(tmp_path):
    class NanScorer(NLIScorer):
        name = "nan"

        def score_pairs(self, pairs):
            return [float("nan")] * len(pairs)

    class BoomScorer(NLIScorer):
        name = "boom"

        def score_pairs(self, pairs):
            raise RuntimeError("cuda oom")

    r = make_pipeline(tmp_path, scorer=NanScorer()).check_sentence("The Eiffel Tower is in Paris.")
    assert r.score is None and r.facts[0].status == "nli_failed"
    r0 = make_pipeline(tmp_path, scorer=NanScorer(), nan_policy="zero").check_sentence("The Eiffel Tower is in Paris.")
    assert r0.score == 0.0
    rb = make_pipeline(tmp_path, scorer=BoomScorer()).check_sentence("The Eiffel Tower is in Paris.")
    assert rb.score is None and any("nli_failed" in w for w in rb.warnings)


def test_invalid_inputs_and_check_text(tmp_path):
    pipe = make_pipeline(tmp_path)
    res = pipe.check_sentences(["", None, "The Eiffel Tower is in Paris."])
    assert [r.decomposition_status for r in res] == ["invalid_input", "invalid_input", "ok"]
    tr = pipe.check_text("The Eiffel Tower is in Paris. The Eiffel Tower is in Berlin and was completed in 1950.")
    assert len(tr.sentences) == 2 and tr.verdict == VERDICT_HALLUCINATED
    assert pipe.check_text("").verdict == VERDICT_UNSCORED


def test_concat_evidence_mode_runs(tmp_path):
    r = make_pipeline(tmp_path, evidence_mode="concat").check_sentence("The Eiffel Tower is in Paris.")
    assert r.facts[0].status == "scored" and all(e.entailment is None for e in r.facts[0].evidence)


def test_corpus_preparation_from_jsonl_and_txt(tmp_path):
    jl = tmp_path / "docs.jsonl"
    jl.write_text("\n".join(json.dumps(d) for d in DEMO_DOCUMENTS) + '\n{"text": ""}\n', encoding="utf-8")
    assert len(list(iter_documents(jl))) == len(DEMO_DOCUMENTS)  # blank-text row skipped
    out = tmp_path / "out" / "passages.jsonl"            # output dir is created automatically
    assert prepare_corpus(Config().corpus, jl, out) >= len(DEMO_DOCUMENTS)
    assert read_passages(out)[0].text.startswith("Eiffel Tower.")
    txt = tmp_path / "txt"
    txt.mkdir()
    (txt / "My_Doc.txt").write_text("some words about a topic that are long enough to keep", encoding="utf-8")
    assert next(iter_documents(txt)).title == "My Doc"
    with pytest.raises(FileNotFoundError):
        list(iter_documents(tmp_path / "nope"))


def test_importing_package_does_not_load_ml_libraries():
    for mod in ("torch", "transformers", "sentence_transformers", "faiss"):
        assert mod not in sys.modules, f"{mod} was imported eagerly"


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(32)
    a, b = e.encode(["hello world"]), e.encode(["hello world"])
    assert np.array_equal(a, b) and np.linalg.norm(a[0]) == pytest.approx(1.0)
