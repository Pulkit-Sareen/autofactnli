"""HaluEval QA evaluation: loading, reproducible leak-free splits, metrics, threshold selection.

Protocol (RECONSTRUCTION CHOICE; the paper's exact protocol could not be verified):
  * each HaluEval QA sample yields two labelled examples: right_answer (label 0) and
    hallucinated_answer (label 1);
  * samples are split by UNIQUE QUESTION into disjoint tune / test sets (no question, and hence neither
    of its two answers, appears in both);
  * the threshold is selected ONLY on the tune split, then applied unchanged to the test split.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .aggregation import is_valid_score
from .config import EvaluationConfig
from .pipeline import AutoFactNLI
from .utils import ensure_dir, get_logger, load_json, progress, save_json, write_jsonl

log = get_logger(__name__)

POSITIVE = 1  # label 1 = hallucinated


@dataclass(frozen=True)
class QASample:
    index: int
    question: str
    right_answer: str
    hallucinated_answer: str
    knowledge: str | None = None


@dataclass(frozen=True)
class LabeledExample:
    example_id: str
    sample_index: int
    text: str
    label: int  # 1 = hallucinated, 0 = factual


@dataclass(frozen=True)
class KnowledgeExample:
    example_id: str
    sample_index: int
    premise: str
    hypothesis: str
    label: int  # 1 = hallucinated, 0 = factual


def load_halueval_qa(path: str | Path) -> list[QASample]:
    """Load HaluEval QA from JSON-lines or a JSON array."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"HaluEval QA file not found: {p}. Download it manually from the official HaluEval "
                                "repository (RUCAIBox/HaluEval, data/qa_data.json) and set evaluation.dataset_path.")
    raw = p.read_text(encoding="utf-8").strip()
    rows: list[Any]
    if raw.startswith("["):
        rows = json.loads(raw)
    else:
        rows = []
        for n, line in enumerate(raw.splitlines(), start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON on line {n} of {p}: {exc}") from exc
    samples: list[QASample] = []
    skipped = 0
    for i, row in enumerate(rows):
        try:
            q, r, h = (str(row[k]).strip() for k in ("question", "right_answer", "hallucinated_answer"))
        except (KeyError, TypeError):
            skipped += 1
            continue
        if not (q and r and h):
            skipped += 1
            continue
        knowledge = row.get("knowledge") if isinstance(row, dict) else None
        if not isinstance(knowledge, str) or not knowledge.strip():
            knowledge = None
        samples.append(QASample(i, q, r, h, knowledge.strip() if knowledge else None))
    if skipped:
        log.warning("Skipped %d malformed/empty HaluEval rows", skipped)
    if not samples:
        raise ValueError(f"No valid HaluEval QA samples in {p} (need question/right_answer/hallucinated_answer)")
    return samples


def dataset_fingerprint(path: str | Path) -> str:
    """SHA-1 of the dataset file bytes, used to tie split files to the exact data."""
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_splits(samples: Sequence[QASample], n_tune: int, n_test: int, seed: int) -> tuple[list[int], list[int]]:
    """Disjoint, seeded tune/test sample-index lists, grouped by normalised question text.

    Group sizes may make a split slightly exceed the requested size; exact counts are reported.
    """
    groups: dict[str, list[int]] = {}
    for s in samples:
        groups.setdefault(" ".join(s.question.lower().split()), []).append(s.index)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    tune: list[int] = []
    test: list[int] = []
    for k in keys:
        if len(tune) < n_tune:
            tune.extend(groups[k])
        elif len(test) < n_test:
            test.extend(groups[k])
        else:
            break
    if len(tune) < n_tune or len(test) < n_test:
        raise ValueError(f"Dataset too small: need {n_tune}+{n_test} unique-question samples, "
                         f"got tune={len(tune)}, test={len(test)} from {len(keys)} unique questions")
    assert not set(tune) & set(test), "tune/test overlap (bug)"
    return tune, test


def make_examples(samples: Sequence[QASample], indices: Sequence[int], text_mode: str) -> list[LabeledExample]:
    """Two examples per sample. ``question_answer`` gives the decomposer context for short answers."""
    by_index = {s.index: s for s in samples}
    out: list[LabeledExample] = []
    for i in indices:
        s = by_index[i]
        for kind, ans, label in (("right", s.right_answer, 0), ("hallucinated", s.hallucinated_answer, 1)):
            text = f"Question: {s.question} Answer: {ans}" if text_mode == "question_answer" else ans
            out.append(LabeledExample(f"{i}:{kind}", i, text, label))
    return out


def make_knowledge_examples(samples: Sequence[QASample], indices: Sequence[int]) -> list[KnowledgeExample]:
    """Build full question-answer NLI pairs using HaluEval's supplied knowledge as the premise."""
    by_index = {s.index: s for s in samples}
    out: list[KnowledgeExample] = []
    for i in indices:
        sample = by_index[i]
        if not sample.knowledge:
            raise ValueError(f"HaluEval sample {i} has no non-empty 'knowledge' field")
        for kind, answer, label in (
            ("right", sample.right_answer, 0),
            ("hallucinated", sample.hallucinated_answer, 1),
        ):
            out.append(KnowledgeExample(
                f"{i}:{kind}",
                i,
                sample.knowledge,
                f"Question: {sample.question} Answer: {answer}",
                label,
            ))
    return out


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float | int]:
    """Accuracy/precision/recall/F1 (positive = hallucinated) plus confusion counts; zero-division -> 0.0."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    return _prf(tp, fp, fn, tn)


def hallucination_auc(scores: Sequence[float | None], labels: Sequence[int]) -> float:
    """ROC AUC when lower entailment scores indicate the positive (hallucinated) class."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    pairs = [(-float(score), int(label)) for score, label in zip(scores, labels) if is_valid_score(score)]
    positives = sum(label == POSITIVE for _, label in pairs)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUC requires at least one scored example from each class")

    ordered = sorted(pairs, key=lambda pair: pair[0])
    positive_rank_sum = 0.0
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        average_rank = ((start + 1) + end) / 2
        positive_rank_sum += average_rank * sum(label == POSITIVE for _, label in ordered[start:end])
        start = end
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _prf(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": n, "accuracy": (tp + tn) / n if n else 0.0, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


@dataclass
class ThresholdSelection:
    threshold: float
    criterion: str
    tune_value: float
    n_scored: int
    n_unscored: int
    n_positive: int
    n_negative: int
    n_candidates: int
    rule: str = "hallucinated iff score <= threshold"
    tie_break: str = "smallest threshold among equal-valued candidates"


def select_threshold(scores: Sequence[float | None], labels: Sequence[int], criterion: str = "f1",
                     grid: Sequence[float] | None = None) -> ThresholdSelection:
    """Choose the threshold maximising ``criterion`` on TUNE data (rule: flag iff score <= t).

    Candidates are the observed unique scores (exact sweep) or an explicit ``grid``. Unscored items are
    excluded and counted.
    """
    if criterion not in ("f1", "accuracy"):
        raise ValueError("criterion must be 'f1' or 'accuracy'")
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if is_valid_score(s)]
    n_unscored = len(labels) - len(pairs)
    if not pairs:
        raise ValueError("No valid scores available for threshold selection")
    pos = sum(y == POSITIVE for _, y in pairs)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        log.warning("Tune split contains a single class (pos=%d, neg=%d); threshold is not meaningful", pos, neg)

    def value(tp: int, fp: int) -> float:
        m = _prf(tp, fp, pos - tp, neg - fp)
        return float(m[criterion])

    best: tuple[float, float] | None = None
    if grid is not None:
        cands = sorted(set(float(g) for g in grid))
        for t in cands:
            tp = sum(y == 1 and s <= t for s, y in pairs)
            fp = sum(y == 0 and s <= t for s, y in pairs)
            v = value(tp, fp)
            if best is None or v > best[1]:
                best = (t, v)
    else:
        ordered = sorted(pairs)
        cands = sorted({s for s, _ in ordered})
        tp = fp = 0
        j = 0
        for t in cands:
            while j < len(ordered) and ordered[j][0] <= t:
                tp += ordered[j][1] == 1
                fp += ordered[j][1] == 0
                j += 1
            v = value(tp, fp)
            if best is None or v > best[1]:
                best = (t, v)
    assert best is not None
    return ThresholdSelection(best[0], criterion, best[1], len(pairs), n_unscored, pos, neg, len(cands))


def evaluate_scores(scores: Sequence[float | None], labels: Sequence[int], threshold: float) -> dict[str, Any]:
    """Apply a FIXED threshold to scored items; unscored items are excluded and counted."""
    kept = [(s, y) for s, y in zip(scores, labels) if is_valid_score(s)]
    preds = [1 if float(s) <= threshold else 0 for s, _ in kept]  # type: ignore[arg-type]
    m = binary_metrics([y for _, y in kept], preds)
    m.update({"threshold": threshold, "n_total": len(labels), "n_unscored": len(labels) - len(kept),
              "confusion_matrix": {"rows": "true [factual, hallucinated]", "cols": "pred [factual, hallucinated]",
                                   "matrix": [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]}})
    return m


def score_examples(pipeline: AutoFactNLI, examples: Sequence[LabeledExample], out_path: str | Path | None = None,
                   desc: str = "scoring") -> list[dict]:
    """Run the pipeline on examples (no threshold dependence) and optionally save full structured results."""
    rows: list[dict] = []
    bs = pipeline.sentence_batch_size
    for start in progress(range(0, len(examples), bs), desc=desc, total=-(-len(examples) // bs)):
        batch = examples[start : start + bs]
        for ex, res in zip(batch, pipeline.check_sentences([e.text for e in batch])):
            rows.append({"example_id": ex.example_id, "label": ex.label, "score": res.score, "result": res.to_dict()})
    if out_path:
        write_jsonl(out_path, rows)
    return rows


def retrieval_diagnostics(rows: Sequence[dict]) -> dict[str, int]:
    """Count evidence and per-fact failure states, including cases scored by explicit fallback policies."""
    counts = {
        "n_examples": len(rows),
        "n_examples_unscored": sum(not is_valid_score(row.get("score")) for row in rows),
        "n_examples_with_no_evidence": 0,
        "n_examples_with_retrieval_failure": 0,
        "n_facts": 0,
        "n_evidence_passages": 0,
        "n_facts_no_evidence": 0,
        "n_facts_retrieval_failed": 0,
        "n_facts_nli_failed": 0,
    }
    for row in rows:
        facts = row.get("result", {}).get("facts", [])
        statuses = [fact.get("status") for fact in facts]
        counts["n_facts"] += len(facts)
        counts["n_evidence_passages"] += sum(len(fact.get("evidence", [])) for fact in facts)
        counts["n_facts_no_evidence"] += statuses.count("no_evidence")
        counts["n_facts_retrieval_failed"] += statuses.count("retrieval_failed")
        counts["n_facts_nli_failed"] += statuses.count("nli_failed")
        counts["n_examples_with_no_evidence"] += "no_evidence" in statuses
        counts["n_examples_with_retrieval_failure"] += "retrieval_failed" in statuses
    return counts


def run_evaluation(pipeline: AutoFactNLI, samples: Sequence[QASample], cfg: EvaluationConfig, seed: int,
                   splits: tuple[list[int], list[int]] | None = None, mock: bool = False,
                   extra_meta: dict | None = None) -> dict[str, Any]:
    """Full protocol: split -> score tune/test -> pick threshold on tune -> evaluate test."""
    out_dir = ensure_dir(cfg.output_dir)
    tune_idx, test_idx = splits or make_splits(samples, cfg.n_tune, cfg.n_test, seed)
    if set(tune_idx) & set(test_idx):
        raise ValueError("Tune and test splits overlap; refusing to evaluate (data leakage)")
    t0 = time.time()
    tune_rows = score_examples(pipeline, make_examples(samples, tune_idx, cfg.text_mode), out_dir / "tune_results.jsonl", "tune")
    test_rows = score_examples(pipeline, make_examples(samples, test_idx, cfg.text_mode), out_dir / "test_results.jsonl", "test")
    sel = select_threshold([r["score"] for r in tune_rows], [r["label"] for r in tune_rows], cfg.criterion, cfg.threshold_grid)
    tune_metrics = evaluate_scores([r["score"] for r in tune_rows], [r["label"] for r in tune_rows], sel.threshold)
    test_metrics = evaluate_scores([r["score"] for r in test_rows], [r["label"] for r in test_rows], sel.threshold)
    report = {
        "WARNING": ("MOCK COMPONENTS: numbers are meaningless smoke-test output." if mock else
                    "Independent reimplementation; not verified to reproduce the paper's results."),
        "mock": mock,
        "paper_reproduction_claim": False,
        "protocol": {"split_unit": "unique question", "n_tune_samples": len(tune_idx), "n_test_samples": len(test_idx),
                     "n_tune_examples": len(tune_rows), "n_test_examples": len(test_rows), "seed": seed,
                     "text_mode": cfg.text_mode, "tune_test_disjoint": True},
        "threshold_selection": asdict(sel),
        "tune_metrics_at_selected_threshold": tune_metrics,
        "test_metrics": test_metrics,
        "tune_hallucination_auc": hallucination_auc([r["score"] for r in tune_rows],
                                                      [r["label"] for r in tune_rows]),
        "test_hallucination_auc": hallucination_auc([r["score"] for r in test_rows],
                                                      [r["label"] for r in test_rows]),
        "tune_retrieval_diagnostics": retrieval_diagnostics(tune_rows),
        "test_retrieval_diagnostics": retrieval_diagnostics(test_rows),
        "evidence_source": ("mock retrieval fixture" if mock else
                            "retrieved passages from the configured corpus index; HaluEval knowledge field not used"),
        "components": {"decomposer": pipeline.decomposer.name, "nli": pipeline.scorer.name,
                       "evidence_mode": pipeline.evidence_mode, "top_k": pipeline.top_k},
        "elapsed_seconds": round(time.time() - t0, 2),
        **(extra_meta or {}),
    }
    save_json(report, out_dir / "results.json")
    return report


def save_splits(path: str | Path, dataset_path: str | Path, tune: list[int], test: list[int], seed: int,
                n_tune: int, n_test: int) -> Path:
    """Persist split indices with the dataset fingerprint for exact reuse."""
    return save_json({"seed": seed, "requested": {"n_tune": n_tune, "n_test": n_test},
                      "dataset_sha1": dataset_fingerprint(dataset_path), "tune_indices": tune, "test_indices": test}, path)


def load_splits(path: str | Path, dataset_path: str | Path) -> tuple[list[int], list[int]]:
    """Load a split file, refusing it if the dataset changed or the splits overlap."""
    d = load_json(path)
    if d.get("dataset_sha1") != dataset_fingerprint(dataset_path):
        raise ValueError(f"Split file {path} was created for a different dataset file; regenerate it")
    tune, test = list(d["tune_indices"]), list(d["test_indices"])
    if set(tune) & set(test):
        raise ValueError(f"Split file {path} has overlapping tune/test indices")
    return tune, test
