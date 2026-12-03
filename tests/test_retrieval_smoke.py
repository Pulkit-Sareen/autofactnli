"""Offline contracts for the checked-in real-retrieval smoke fixture.

The optional test is the only one here that loads GTR-Base and FAISS; it is skipped
unless AUTOFACTNLI_RUN_REAL_GTR=1 is explicitly set.
"""
import json
import os
from pathlib import Path

import pytest

from autofactnli.config import Config
from autofactnli.corpus import iter_documents, build_passages
from autofactnli.retrieval import HashingEmbedder, PassageIndex, Retriever


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "data" / "smoke_retrieval" / "documents.jsonl"
QUERIES = ROOT / "data" / "smoke_retrieval" / "queries.json"


def test_smoke_fixture_has_documents_and_known_queries():
    docs = list(iter_documents(DOCUMENTS))
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    assert 5 <= len(docs) <= 20
    assert len(queries) >= 3
    doc_ids = {d.doc_id for d in docs}
    assert all(q["expected_doc_id"] in doc_ids and q["known_answer"] for q in queries)


def test_smoke_index_persistence_metadata_dimension_and_retrieval_shape(tmp_path):
    passages = list(build_passages(iter_documents(DOCUMENTS), Config().corpus))
    emb = HashingEmbedder(768, model_name="smoke-contract-embedder")
    index = PassageIndex.build(passages, emb, backend="numpy")
    index.save(tmp_path / "index")
    loaded = PassageIndex.load(tmp_path / "index")
    assert loaded.meta == {
        "format_version": 1, "backend": "numpy", "embedding_model": "smoke-contract-embedder",
        "dim": 768, "metric": "inner_product", "normalized": True, "n_passages": len(passages),
    }
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    hits = Retriever(emb, index=loaded, top_k=3).retrieve([q["query"] for q in queries])
    assert len(hits) == len(queries)
    assert all(1 <= len(row) <= 3 for row in hits)
    assert all(e.rank == rank for row in hits for rank, e in enumerate(row, start=1))


@pytest.mark.real_model
@pytest.mark.skipif(os.environ.get("AUTOFACTNLI_RUN_REAL_GTR") != "1",
                    reason="set AUTOFACTNLI_RUN_REAL_GTR=1 to download/load GTR-Base and exercise FAISS")
def test_real_gtr_faiss_smoke_contract(tmp_path):
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    from autofactnli.retrieval import GTREmbedder

    passages = list(build_passages(iter_documents(DOCUMENTS), Config().corpus))
    emb = GTREmbedder("sentence-transformers/gtr-t5-base", device="cpu", batch_size=2,
                      normalize=True, max_seq_length=256, expected_dim=768)
    index = PassageIndex.build(passages, emb, backend="faiss")
    index.save(tmp_path / "index")
    loaded = PassageIndex.load(tmp_path / "index")
    hits = Retriever(emb, index=loaded, top_k=3).retrieve(["Where is the Eiffel Tower located?"])
    assert loaded.meta["dim"] == 768 and loaded.meta["backend"] == "faiss"
    assert len(hits) == 1 and 1 <= len(hits[0]) <= 3
