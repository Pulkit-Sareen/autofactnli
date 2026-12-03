"""Compare retrieval query formulations on saved HaluEval tune examples only.

The script compares the pipeline's question-plus-fact query with fact-only and
question-only queries. It writes the retrieved passages and a balanced manual
review sample; it does not score a test split or modify an index.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import RetrievalConfig
from autofactnli.evaluation import dataset_fingerprint, load_halueval_qa, load_splits
from autofactnli.retrieval import PassageIndex, Retriever, make_embedder
from autofactnli.utils import ensure_dir, load_json, save_json, write_jsonl


QUERY_MODES = ("question_plus_fact", "fact_only", "question_only")


def build_queries(example: dict[str, Any]) -> list[dict[str, str]]:
    """Build the original pipeline query plus the two diagnostic variants."""
    result = example.get("result")
    if not isinstance(result, dict):
        raise ValueError(f"Example {example.get('example_id')} has no result object")
    text = result.get("text")
    facts = result.get("facts")
    if not isinstance(text, str) or not text.strip() or not isinstance(facts, list):
        raise ValueError(f"Example {example.get('example_id')} has invalid result text/facts")

    if text.startswith("Question:") and " Answer:" in text:
        question_context = text.split(" Answer:", 1)[0].strip()
    else:
        question_context = text.strip()

    queries = []
    for fact_index, fact_result in enumerate(facts):
        fact = fact_result.get("fact") if isinstance(fact_result, dict) else None
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError(f"Example {example.get('example_id')} has an invalid fact at {fact_index}")
        fact = fact.strip()
        queries.append({
            "example_id": str(example["example_id"]),
            "sample_index": int(example["example_id"].split(":", 1)[0]),
            "label": int(example["label"]),
            "fact_index": fact_index,
            "fact": fact,
            "question_plus_fact": f"{question_context} {fact}",
            "fact_only": fact,
            "question_only": question_context,
        })
    return queries


def _hit_record(evidence: Any) -> dict[str, Any]:
    return {
        "passage_id": evidence.passage_id,
        "title": evidence.title,
        "text": evidence.text,
        "retrieval_score": evidence.score,
        "rank": evidence.rank,
    }


def _summarize(rows: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    per_mode: dict[str, Any] = {}
    for mode in QUERY_MODES:
        mode_rows = [row for row in rows if row["query_mode"] == mode]
        top1_scores = [row["hits"][0]["retrieval_score"] for row in mode_rows if row["hits"]]
        top1_titles = Counter(row["hits"][0]["title"] for row in mode_rows if row["hits"])
        per_mode[mode] = {
            "n_queries": len(mode_rows),
            "n_nonempty_results": sum(bool(row["hits"]) for row in mode_rows),
            "mean_top1_similarity": mean(top1_scores) if top1_scores else None,
            "top1_title_frequency": top1_titles.most_common(20),
        }

    intersections: dict[str, Any] = {}
    for left, right in (
        ("question_plus_fact", "fact_only"),
        ("question_plus_fact", "question_only"),
        ("fact_only", "question_only"),
    ):
        jaccards = []
        top1_equal = 0
        for key in sorted({(row["example_id"], row["fact_index"]) for row in rows}):
            fact_rows = {
                row["query_mode"]: row for row in rows
                if (row["example_id"], row["fact_index"]) == key
            }
            left_hits = {hit["passage_id"] for hit in fact_rows[left]["hits"][:top_k]}
            right_hits = {hit["passage_id"] for hit in fact_rows[right]["hits"][:top_k]}
            union = left_hits | right_hits
            jaccards.append(len(left_hits & right_hits) / len(union) if union else 1.0)
            left_top1 = fact_rows[left]["hits"][0]["passage_id"] if fact_rows[left]["hits"] else None
            right_top1 = fact_rows[right]["hits"][0]["passage_id"] if fact_rows[right]["hits"] else None
            top1_equal += left_top1 == right_top1
        n = len(jaccards)
        intersections[f"{left}_vs_{right}"] = {
            "mean_top_k_jaccard": mean(jaccards) if jaccards else None,
            "top1_same_fraction": top1_equal / n if n else None,
            "n_facts": n,
        }

    return {
        "query_modes": per_mode,
        "retrieval_set_comparison": intersections,
        "interpretation_note": (
            "Dense similarity and hit overlap are not relevance judgments. Use the exported manual-review "
            "sample to assess passage relevance; no HaluEval knowledge text is used as a query or evidence."
        ),
    }


def _manual_sample(rows: list[dict[str, Any]], sample_questions: int, seed: int) -> list[dict[str, Any]]:
    """Choose one fact from each answer for a balanced set of tune question pairs."""
    by_question: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for row in rows:
        by_question.setdefault(row["sample_index"], {}).setdefault(row["label"], []).append(row)
    eligible = [
        question_id for question_id, labels in by_question.items()
        if 0 in labels and 1 in labels and labels[0] and labels[1]
    ]
    if sample_questions < 1:
        raise ValueError("--sample-questions must be at least one")
    if sample_questions > len(eligible):
        raise ValueError(
            f"Requested {sample_questions} review questions, but only {len(eligible)} have both labels and facts"
        )

    rng = random.Random(seed)
    selected_questions = sorted(rng.sample(eligible, sample_questions))
    selected = []
    for pair_number, question_id in enumerate(selected_questions, start=1):
        pair_rows = []
        for label in (0, 1):
            fact_row = rng.choice(by_question[question_id][label])
            pair_rows.append({
                "review_pair_id": f"pair_{pair_number:03d}",
                "fact": fact_row["fact"],
                "queries": {
                    mode: fact_row[mode]
                    for mode in QUERY_MODES
                },
                "hits": {
                    mode: fact_row["hits_by_mode"][mode]
                    for mode in QUERY_MODES
                },
                "judgments": {
                    mode: [
                        {"rank": hit["rank"], "relevance": ""}
                        for hit in fact_row["hits_by_mode"][mode]
                    ]
                    for mode in QUERY_MODES
                },
            })
        rng.shuffle(pair_rows)
        selected.extend(pair_rows)
    return selected


def diagnose(run_dir: Path, dataset_path: Path, index_dir: Path, output_dir: Path,
             sample_questions: int = 50, seed: int = 2029, top_k: int = 5,
             device: str = "cuda", batch_size: int = 64) -> dict[str, Any]:
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    if top_k < 1 or batch_size < 1:
        raise ValueError("top_k and batch_size must be positive")

    load_halueval_qa(dataset_path)
    tune_indices, test_indices = load_splits(run_dir / "splits.json", dataset_path)
    if set(tune_indices) & set(test_indices):
        raise ValueError("Run split has tune/test overlap")
    tune_ids = {f"{index}:{kind}" for index in tune_indices for kind in ("right", "hallucinated")}
    test_ids = {f"{index}:{kind}" for index in test_indices for kind in ("right", "hallucinated")}

    source_path = run_dir / "tune_results.jsonl"
    examples = []
    seen_ids = set()
    with source_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            example = json.loads(line)
            example_id = example.get("example_id")
            if example_id not in tune_ids or example_id in seen_ids:
                raise ValueError(
                    f"Unexpected or duplicate tune example_id at {source_path}:{line_number}: {example_id!r}"
                )
            seen_ids.add(example_id)
            examples.append(example)
    if seen_ids != tune_ids:
        raise ValueError(f"Tune result mismatch: missing {len(tune_ids - seen_ids)} examples")
    if seen_ids & test_ids:
        raise AssertionError("A test example entered the tune-only retrieval diagnosis")

    flat = [query for example in examples for query in build_queries(example)]
    index = PassageIndex.load(index_dir)
    run_config_path = run_dir / "config_used.json"
    original_config = load_json(run_config_path) if run_config_path.is_file() else {}
    retrieval_settings = dict(original_config.get("retrieval", {}))
    retrieval_settings["batch_size"] = batch_size
    retrieval_settings.setdefault("embedding_model", index.meta.get("embedding_model"))
    retrieval_settings.setdefault("embedding_dim", index.meta.get("dim"))
    retrieval_settings.setdefault("max_seq_length", 256)
    retrieval_settings.setdefault("normalize", index.meta.get("normalized", True))
    if retrieval_settings["embedding_model"] != index.meta.get("embedding_model"):
        raise ValueError(
            f"Run config embedder {retrieval_settings['embedding_model']!r} does not match index "
            f"embedder {index.meta.get('embedding_model')!r}"
        )
    embedder = make_embedder(RetrievalConfig(**retrieval_settings), device)
    retriever = Retriever(embedder, index=index, top_k=top_k)

    for mode in QUERY_MODES:
        queries = [item[mode] for item in flat]
        all_hits = []
        for start in range(0, len(queries), batch_size * 8):
            all_hits.extend(retriever.retrieve(queries[start:start + batch_size * 8], top_k))
        if len(all_hits) != len(flat):
            raise RuntimeError(f"{mode} retrieval returned {len(all_hits)} rows for {len(flat)} queries")
        for item, hits in zip(flat, all_hits):
            item.setdefault("hits_by_mode", {})[mode] = [_hit_record(hit) for hit in hits]

    summary_rows = []
    for item in flat:
        for mode in QUERY_MODES:
            summary_rows.append({
                **{key: item[key] for key in ("example_id", "sample_index", "label", "fact_index", "fact")},
                "query_mode": mode,
                "query": item[mode],
                "hits": item["hits_by_mode"][mode],
            })
    ensure_dir(output_dir)
    write_jsonl(output_dir / "query_comparison.jsonl", summary_rows)
    review_rows = _manual_sample(flat, sample_questions, seed)
    write_jsonl(output_dir / "manual_review.jsonl", review_rows)

    report = {
        "warning": (
            "Tune-only retrieval diagnosis. Query variants are diagnostic, not model selections; the HaluEval "
            "knowledge field is not used as a retrieval query or evidence. The test split is not read."
        ),
        "dataset_sha1": dataset_fingerprint(dataset_path),
        "source_run_dir": str(run_dir),
        "source_rows": str(source_path),
        "tune_questions": len(tune_indices),
        "tune_examples": len(examples),
        "facts_compared": len(flat),
        "test_question_count_not_read": len(test_indices),
        "index_dir": str(index_dir),
        "index_metadata": index.meta,
        "embedding_model": embedder.model_name,
        "device": device,
        "top_k": top_k,
        "query_modes": list(QUERY_MODES),
        "source_retrieval_settings": retrieval_settings,
        "summary": _summarize(summary_rows, top_k),
        "manual_review": {
            "question_pairs": sample_questions,
            "fact_examples": len(review_rows),
            "seed": seed,
            "judgment_values": ["relevant", "partially_relevant", "irrelevant"],
            "file": "manual_review.jsonl",
        },
    }
    save_json(report, output_dir / "summary.json")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="existing evaluation run with tune_results.jsonl/splits.json")
    parser.add_argument("--dataset", default="data/halueval/qa_data.json")
    parser.add_argument("--index-dir", required=True, help="existing index; it is loaded read-only")
    parser.add_argument("--output-dir", required=True, help="new, empty output directory")
    parser.add_argument("--sample-questions", type=int, default=50,
                        help="question pairs to export for manual review (default: 50)")
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    report = diagnose(Path(args.run_dir), Path(args.dataset), Path(args.index_dir), Path(args.output_dir),
                      args.sample_questions, args.seed, args.top_k, args.device, args.batch_size)
    print(report["warning"])
    print(f"Tune examples={report['tune_examples']} facts={report['facts_compared']}")
    print(json.dumps(report["summary"], indent=2))
    print(f"Manual review: {Path(args.output_dir) / 'manual_review.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
