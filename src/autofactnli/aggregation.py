"""Score aggregation: pure functions with no model dependencies.

Rule (as described in the task brief for the paper): a sentence's score is the MEAN of its
atomic-fact entailment scores, and the sentence is flagged as hallucinated when
``score <= threshold`` (inclusive). Handling of NaN/missing values is configurable and documented.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

VERDICT_HALLUCINATED = "hallucinated"
VERDICT_FACTUAL = "factual"
VERDICT_UNSCORED = "unscored"


def is_valid_score(x: object) -> bool:
    """True for finite numbers (rejects None, NaN, inf and non-numeric values)."""
    if x is None or isinstance(x, bool):
        return False
    try:
        return math.isfinite(float(x))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def clean_scores(scores: Iterable[object], nan_policy: str = "skip") -> list[float]:
    """Drop invalid scores (``skip``) or replace them with 0.0 (``zero``)."""
    if nan_policy not in ("skip", "zero"):
        raise ValueError(f"nan_policy must be 'skip' or 'zero', got '{nan_policy}'")
    out: list[float] = []
    for s in scores:
        if is_valid_score(s):
            out.append(float(s))  # type: ignore[arg-type]
        elif nan_policy == "zero":
            out.append(0.0)
    return out


def aggregate_evidence_scores(scores: Sequence[object], mode: str = "max") -> float | None:
    """Reduce one fact's per-passage entailment scores to one score (``max``); None if none valid."""
    if mode != "max":
        raise ValueError(f"Unsupported evidence aggregation '{mode}' (only 'max' is reduced here)")
    valid = [float(s) for s in scores if is_valid_score(s)]  # type: ignore[arg-type]
    return max(valid) if valid else None


def sentence_score(fact_scores: Sequence[object], nan_policy: str = "skip") -> float | None:
    """Mean atomic-fact score for a sentence, or None if there is nothing to average."""
    cleaned = clean_scores(fact_scores, nan_policy)
    return sum(cleaned) / len(cleaned) if cleaned else None


def is_hallucinated(score: float | None, threshold: float) -> bool | None:
    """``score <= threshold`` -> hallucinated. Returns None when ``score`` is missing/invalid."""
    if not is_valid_score(score):
        return None
    return float(score) <= threshold  # type: ignore[arg-type]


def verdict_for(score: float | None, threshold: float) -> str:
    """Map a sentence score to ``hallucinated`` / ``factual`` / ``unscored``."""
    flag = is_hallucinated(score, threshold)
    if flag is None:
        return VERDICT_UNSCORED
    return VERDICT_HALLUCINATED if flag else VERDICT_FACTUAL
