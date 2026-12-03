"""AutoFactNLI pipeline: decompose -> retrieve -> NLI -> aggregate -> threshold.

Per sentence: split into atomic facts; retrieve top-K passages per fact; score (passage, fact) with NLI;
fact score = max over passages (or one joint pair in ``concat`` mode); sentence score = mean of fact
scores; verdict = hallucinated iff score <= threshold. Every failure mode degrades to a recorded
warning rather than an exception.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

from .aggregation import (VERDICT_FACTUAL, VERDICT_HALLUCINATED, VERDICT_UNSCORED, aggregate_evidence_scores,
                          is_valid_score, sentence_score, verdict_for)
from .config import Config
from .decomposition import Decomposer, make_decomposer
from .nli import NLIScorer, make_scorer
from .retrieval import Evidence, Retriever, make_embedder
from .utils import batched, get_logger, resolve_device, split_sentences, to_jsonable

log = get_logger(__name__)


@dataclass
class EvidenceScore:
    """A retrieved passage and its entailment score for one fact (None in ``concat`` mode or on failure)."""

    passage_id: str
    title: str
    text: str
    retrieval_score: float
    rank: int
    entailment: float | None = None


@dataclass
class FactResult:
    fact: str
    score: float | None
    status: str  # scored | no_evidence | nli_failed | retrieval_failed
    evidence: list[EvidenceScore] = field(default_factory=list)


@dataclass
class SentenceResult:
    text: str
    facts: list[FactResult]
    score: float | None
    threshold: float
    verdict: str
    decomposition_status: str  # ok | empty_fallback | empty | failed | invalid_input
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return to_jsonable(asdict(self))

    def with_threshold(self, threshold: float) -> "SentenceResult":
        """Re-classify the stored score at a different threshold (no model calls)."""
        return SentenceResult(self.text, self.facts, self.score, threshold, verdict_for(self.score, threshold),
                              self.decomposition_status, list(self.warnings))


@dataclass
class TextResult:
    text: str
    sentences: list[SentenceResult]
    score: float | None  # mean of valid sentence scores
    threshold: float
    verdict: str  # hallucinated if ANY sentence is flagged

    def to_dict(self) -> dict:
        return to_jsonable(asdict(self))


class AutoFactNLI:
    """Orchestrates the four components. Components are injected, so tests can use mocks."""

    def __init__(self, decomposer: Decomposer, retriever: Retriever, scorer: NLIScorer, *, threshold: float = 0.5,
                 nan_policy: str = "skip", no_evidence_policy: str = "zero",
                 empty_decomposition_policy: str = "sentence_fallback", evidence_mode: str = "max",
                 sentence_batch_size: int = 8, top_k: int | None = None):
        self.decomposer, self.retriever, self.scorer = decomposer, retriever, scorer
        self.threshold, self.nan_policy = threshold, nan_policy
        self.no_evidence_policy, self.empty_decomposition_policy = no_evidence_policy, empty_decomposition_policy
        self.evidence_mode, self.sentence_batch_size, self.top_k = evidence_mode, sentence_batch_size, top_k

    @classmethod
    def from_config(cls, cfg: Config, *, decomposer: Decomposer | None = None, retriever: Retriever | None = None,
                    scorer: NLIScorer | None = None) -> "AutoFactNLI":
        """Build from config; any component can be overridden (e.g. mocks). Models load lazily."""
        device = resolve_device(cfg.device)
        a = cfg.aggregation
        return cls(
            decomposer or make_decomposer(cfg.decomposition, device),
            retriever or Retriever(make_embedder(cfg.retrieval, device), index_dir=cfg.retrieval.index_dir, top_k=cfg.retrieval.top_k),
            scorer or make_scorer(cfg.nli, device),
            threshold=a.threshold, nan_policy=a.nan_policy, no_evidence_policy=a.no_evidence_policy,
            empty_decomposition_policy=a.empty_decomposition_policy, evidence_mode=a.evidence_mode,
            sentence_batch_size=a.sentence_batch_size, top_k=cfg.retrieval.top_k)

    # ---- public API -------------------------------------------------------------------------
    def check_sentence(self, sentence: str, threshold: float | None = None) -> SentenceResult:
        return self.check_sentences([sentence], threshold)[0]

    def check_text(self, text: str, threshold: float | None = None) -> TextResult:
        """Split ``text`` into sentences (naive regex) and verify each."""
        thr = self.threshold if threshold is None else threshold
        sents = self.check_sentences(split_sentences(text), thr)
        scores = [s.score for s in sents if is_valid_score(s.score)]
        score = sum(scores) / len(scores) if scores else None
        if any(s.verdict == VERDICT_HALLUCINATED for s in sents):
            verdict = VERDICT_HALLUCINATED
        elif scores:
            verdict = VERDICT_FACTUAL
        else:
            verdict = VERDICT_UNSCORED
        return TextResult(text, sents, score, thr, verdict)

    def check_sentences(self, sentences: Sequence[str], threshold: float | None = None) -> list[SentenceResult]:
        """Verify many sentences, batching retrieval and NLI across them."""
        thr = self.threshold if threshold is None else threshold
        results: list[SentenceResult] = []
        for chunk in batched(list(sentences), self.sentence_batch_size):
            results.extend(self._check_chunk(list(chunk), thr))
        return results

    # ---- internals --------------------------------------------------------------------------
    def _decompose(self, sentences: list[str]) -> tuple[list[list[str]], list[str], list[list[str]]]:
        """Return (facts per sentence, status per sentence, warnings per sentence)."""
        facts: list[list[str]] = [[] for _ in sentences]
        status = ["ok"] * len(sentences)
        warns: list[list[str]] = [[] for _ in sentences]
        try:
            out = self.decomposer.decompose(sentences)
            if len(out) != len(sentences):
                raise ValueError(f"decomposer returned {len(out)} results for {len(sentences)} inputs")
        except Exception as exc:  # noqa: BLE001 - degrade per item below
            log.warning("Batch decomposition failed (%r); retrying one by one", exc)
            out = []
            for i, s in enumerate(sentences):
                try:
                    out.append(self.decomposer.decompose([s])[0])
                except Exception as exc2:  # noqa: BLE001
                    out.append([])
                    status[i] = "failed"
                    warns[i].append(f"decomposition_failed: {exc2!r}")
        for i, f in enumerate(out):
            facts[i] = [x for x in (f or []) if isinstance(x, str) and x.strip()]
            if not facts[i]:
                if status[i] != "failed":
                    status[i] = "empty"
                if self.empty_decomposition_policy == "sentence_fallback":
                    facts[i] = [sentences[i]]
                    status[i] = "empty_fallback" if status[i] == "empty" else "failed"
                    warns[i].append("no atomic facts; using the whole sentence as a single fact")
                else:
                    warns[i].append("no atomic facts; sentence left unscored")
        return facts, status, warns

    def _retrieve(self, facts: list[str]) -> tuple[list[list[Evidence]], str | None]:
        try:
            ev = self.retriever.retrieve(facts, self.top_k)
            if len(ev) != len(facts):
                raise ValueError(f"retriever returned {len(ev)} results for {len(facts)} queries")
            return ev, None
        except Exception as exc:  # noqa: BLE001
            log.warning("Retrieval failed: %r", exc)
            return [[] for _ in facts], f"retrieval_failed: {exc!r}"

    def _check_chunk(self, sentences: list[str], thr: float) -> list[SentenceResult]:
        valid_idx = [i for i, s in enumerate(sentences) if isinstance(s, str) and s.strip()]
        valid = [sentences[i].strip() for i in valid_idx]
        results: dict[int, SentenceResult] = {
            i: SentenceResult(str(sentences[i]), [], None, thr, VERDICT_UNSCORED, "invalid_input", ["empty or non-string input"])
            for i in range(len(sentences)) if i not in set(valid_idx)}
        if valid:
            facts_by_s, d_status, d_warns = self._decompose(valid)
            flat = [(si, f) for si, fs in enumerate(facts_by_s) for f in fs]
            retrieval_queries = []
            for si, fact in flat:
                text = valid[si]
                if text.startswith("Question:") and " Answer:" in text:
                    context = text.split(" Answer:", 1)[0]
                else:
                    context = text
                retrieval_queries.append(f"{context} {fact}")

            evidence, retrieval_err = self._retrieve(retrieval_queries)

            pairs: list[tuple[str, str]] = []
            owner: list[tuple[int, int]] = []  # (flat index, evidence position or -1 for concat)
            for fi, ((_, fact), ev) in enumerate(zip(flat, evidence)):
                if not ev:
                    continue
                if self.evidence_mode == "concat":
                    pairs.append((" ".join(e.text for e in ev), fact))
                    owner.append((fi, -1))
                else:
                    for pos, e in enumerate(ev):
                        pairs.append((e.text, fact))
                        owner.append((fi, pos))
            nli_err = None
            try:
                scores = list(self.scorer.score_pairs(pairs)) if pairs else []
                if len(scores) != len(pairs):
                    raise ValueError(f"scorer returned {len(scores)} scores for {len(pairs)} pairs")
            except Exception as exc:  # noqa: BLE001
                log.warning("NLI scoring failed: %r", exc)
                scores, nli_err = [float("nan")] * len(pairs), f"nli_failed: {exc!r}"
            per_fact: dict[int, list[float | None]] = {}
            for (fi, _), s in zip(owner, scores):
                per_fact.setdefault(fi, []).append(float(s) if is_valid_score(s) else None)

            fact_results: list[list[FactResult]] = [[] for _ in valid]
            for fi, ((si, fact), ev) in enumerate(zip(flat, evidence)):
                evs = [EvidenceScore(e.passage_id, e.title, e.text, e.score, e.rank) for e in ev]
                got = per_fact.get(fi, [])
                if self.evidence_mode == "max":
                    for es, s in zip(evs, got):
                        es.entailment = s
                if not ev:
                    status = "retrieval_failed" if retrieval_err else "no_evidence"
                    score = 0.0 if self.no_evidence_policy == "zero" else None
                else:
                    score = aggregate_evidence_scores(got)
                    status = "scored" if score is not None else "nli_failed"
                fact_results[si].append(FactResult(fact, score, status, evs))

            for local, orig in enumerate(valid_idx):
                warns = list(d_warns[local])
                if retrieval_err:
                    warns.append(retrieval_err)
                if nli_err:
                    warns.append(nli_err)
                fr = fact_results[local]
                skip_unscored = d_status[local] == "empty" and self.empty_decomposition_policy == "unscored"
                score = None if skip_unscored else sentence_score([f.score for f in fr], self.nan_policy)
                results[orig] = SentenceResult(valid[local], fr, score, thr, verdict_for(score, thr), d_status[local], warns)
        return [results[i] for i in range(len(sentences))]
