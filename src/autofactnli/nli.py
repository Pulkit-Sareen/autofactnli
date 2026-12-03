"""NLI entailment scoring (premise = evidence passage, hypothesis = atomic fact).

``true_t5``: google/t5_xxl_true_nli_mixture (official model card: input
``"premise: {p} hypothesis: {h}"``, generates the label token ``"1"`` = entailment or ``"0"``).
  Score = P("1") / (P("0") + P("1")) at the first decoder step, i.e. the probability of the
  entailment label renormalised over the two label tokens (RECONSTRUCTION CHOICE; the TRUE paper's
  exact score extraction was not retrievable). A warning is logged if the two label tokens hold
  little probability mass, which would indicate a wrong checkpoint/format.
``hf_classifier``: any sequence-classification NLI checkpoint. The entailment class is looked up by
  NAME in ``config.id2label`` (or given explicitly); an unresolvable label raises instead of guessing.
``attrscore_t5``: AttrScore FLAN-T5, which generates ``Attributable``, ``Contradictory``, or
  ``Extrapolatory`` for its documented claim/reference prompt. Only the exact ``Attributable``
  label maps to 1.0; the other documented labels map to 0.0. This is attribution scoring, not TRUE.
``mock``: lexical-overlap scorer for offline tests only.
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Any, Sequence

from .config import NLIConfig
from .utils import batched, from_pretrained_with_dtype, get_logger

log = get_logger(__name__)

NAN = float("nan")


def true_t5_entailment_score(logits: Sequence[float], zero_id: int, one_id: int) -> tuple[float, float]:
    """Return ``(P(1 | {0,1}), P(0)+P(1))`` for one first-step logit row.

    TRUE's public checkpoint emits text labels rather than a classifier head.  The
    first value is deliberately normalised only across its documented ``0`` and
    ``1`` labels; the second lets the caller detect an incompatible checkpoint or
    prompt.  This pure-Python helper keeps that interpretation testable without
    loading a model.
    """
    try:
        zero, one = float(logits[zero_id]), float(logits[one_id])
    except (IndexError, TypeError) as exc:
        raise ValueError("TRUE label token IDs are outside the model vocabulary") from exc
    if not math.isfinite(zero) or not math.isfinite(one):
        return NAN, NAN
    # Stable two-class softmax, plus full-vocabulary probability mass for 0/1.
    peak = max(float(x) for x in logits)
    if not math.isfinite(peak):
        return NAN, NAN
    weights = [math.exp(float(x) - peak) for x in logits]
    total = sum(weights)
    binary = weights[zero_id] + weights[one_id]
    if not math.isfinite(total) or total <= 0 or binary <= 0:
        return NAN, NAN
    return weights[one_id] / binary, binary / total


class NLIScorer(ABC):
    """Interface: score (premise, hypothesis) pairs -> entailment probability in [0, 1] (NaN on failure)."""

    name: str = "nli"

    @abstractmethod
    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return one score per pair, same order."""


def _resolve_dtype(torch: Any, dtype: str, device: str) -> Any:
    if dtype == "fp32":
        return torch.float32
    if dtype == "bf16":
        return torch.bfloat16
    if dtype == "fp16":
        log.warning("fp16 with T5 models can overflow to NaN; prefer bf16/fp32 (NaNs are handled as failed scores)")
        return torch.float16
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _quant_kwargs(quantization: str) -> dict[str, Any]:
    if quantization == "none":
        return {}
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:  # pragma: no cover
        raise ImportError("transformers is required for quantization") from exc
    cfg = BitsAndBytesConfig(load_in_8bit=True) if quantization == "8bit" else BitsAndBytesConfig(load_in_4bit=True)
    return {"quantization_config": cfg, "device_map": "auto"}


class TrueT5Scorer(NLIScorer):
    """TRUE-style T5 NLI scorer (see module docstring). Lazy-loaded."""

    name = "true_t5"

    def __init__(self, cfg: NLIConfig, device: str = "cpu"):
        self.cfg, self.device = cfg, device
        self._tok: Any = None
        self._model: Any = None
        self._one_id = self._zero_id = -1
        self._warned_mass = False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoTokenizer, T5ForConditionalGeneration
        except ImportError as exc:
            raise ImportError("transformers + torch (+ sentencepiece) are required for TRUE NLI: pip install -r requirements.txt") from exc
        log.info("Loading NLI checkpoint %s (device=%s, dtype=%s, quantization=%s)", self.cfg.checkpoint, self.device, self.cfg.dtype, self.cfg.quantization)
        tok = AutoTokenizer.from_pretrained(self.cfg.checkpoint)
        quant = _quant_kwargs(self.cfg.quantization)
        model = from_pretrained_with_dtype(T5ForConditionalGeneration, self.cfg.checkpoint,
                                           _resolve_dtype(torch, self.cfg.dtype, self.device), **quant)
        if not quant:
            model = model.to(self.device)
        model.eval()
        ones, zeros = tok.encode("1", add_special_tokens=False), tok.encode("0", add_special_tokens=False)
        if len(ones) != 1 or len(zeros) != 1:
            raise ValueError(f"Label tokens '1'/'0' must each map to ONE token for this tokenizer; got {ones} and {zeros}. "
                             "Use a TRUE-compatible T5 checkpoint or set nli.backend=hf_classifier.")
        self._tok, self._model, self._one_id, self._zero_id = tok, model, ones[0], zeros[0]

    def _fit(self, premise: str, hypothesis: str) -> tuple[str, str]:
        """Truncate the premise (never the hypothesis) so the pair fits ``max_input_tokens``."""
        limit = self.cfg.max_input_tokens
        h_ids = self._tok.encode(hypothesis, add_special_tokens=False)
        if len(h_ids) > limit // 2:
            hypothesis = self._tok.decode(h_ids[: limit // 2])
            h_ids = h_ids[: limit // 2]
        budget = max(limit - len(h_ids) - 16, 8)
        p_ids = self._tok.encode(premise, add_special_tokens=False)
        if len(p_ids) > budget:
            premise = self._tok.decode(p_ids[:budget])
        return premise, hypothesis

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        self._ensure_loaded()
        import torch

        out = [NAN] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for chunk in batched(order, self.cfg.batch_size):
            texts = []
            for i in chunk:
                p, h = self._fit(str(pairs[i][0]), str(pairs[i][1]))
                texts.append(f"premise: {p} hypothesis: {h}")
            enc = self._tok(texts, return_tensors="pt", padding=True, truncation=True,
                            max_length=self.cfg.max_input_tokens).to(self._model.device)
            start = self._model.config.decoder_start_token_id
            dec = torch.full((len(chunk), 1), start, dtype=torch.long, device=self._model.device)
            with torch.no_grad():
                logits = self._model(**enc, decoder_input_ids=dec).logits[:, -1, :].float()
            scores_and_masses = [true_t5_entailment_score(row, self._zero_id, self._one_id)
                                 for row in logits.tolist()]
            if not self._warned_mass and any(math.isfinite(mass) and mass < 0.5 for _, mass in scores_and_masses):
                self._warned_mass = True
                log.warning("Label tokens '0'/'1' hold under 50 percent of next-token mass for some inputs; "
                            "check that the checkpoint is a TRUE-style NLI model and the input format matches.")
            for i, (s, _) in zip(chunk, scores_and_masses):
                out[i] = float(s) if math.isfinite(s) else NAN
        return out


ATTRSCORE_PROMPT = """As an Attribution Validator, your task is to verify whether a given reference can support the given claim. A claim can be either a plain sentence or a question followed by its answer. Specifically, your response should clearly indicate the relationship: Attributable, Contradictory or Extrapolatory.
A contradictory error occurs when you can infer that the answer contradicts the fact presented in the context, while an extrapolatory error means that you cannot infer the correctness of the answer based on the information provided in the context.

Claim: {claim}
Reference: {reference}"""


def attrscore_label_score(label: str) -> float:
    """Map AttrScore's documented generated labels to a binary support score.

    Unknown generations are deliberately unscored rather than treated as a
    non-entailment label.
    """
    normalized = re.sub(r"[^a-z]", "", str(label).lower())
    if normalized == "attributable":
        return 1.0
    if normalized in ("contradictory", "extrapolatory"):
        return 0.0
    return NAN


class AttrScoreT5Scorer(NLIScorer):
    """Lazy AttrScore FLAN-T5 scorer using its published attribution prompt."""

    name = "attrscore_t5"

    def __init__(self, cfg: NLIConfig, device: str = "cpu"):
        self.cfg, self.device = cfg, device
        self._tok: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoTokenizer, T5ForConditionalGeneration
        except ImportError as exc:
            raise ImportError("transformers + torch (+ sentencepiece) are required for AttrScore: pip install -r requirements.txt") from exc
        log.info("Loading AttrScore checkpoint %s (device=%s, dtype=%s, quantization=%s)", self.cfg.checkpoint, self.device, self.cfg.dtype, self.cfg.quantization)
        tok = AutoTokenizer.from_pretrained(self.cfg.checkpoint)
        quant = _quant_kwargs(self.cfg.quantization)
        model = from_pretrained_with_dtype(T5ForConditionalGeneration, self.cfg.checkpoint,
                                           _resolve_dtype(torch, self.cfg.dtype, self.device), **quant)
        if not quant:
            model = model.to(self.device)
        self._tok, self._model = tok, model.eval()

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        self._ensure_loaded()
        import torch

        out = [NAN] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for chunk in batched(order, self.cfg.batch_size):
            prompts = [ATTRSCORE_PROMPT.format(claim=str(pairs[i][1]), reference=str(pairs[i][0])) for i in chunk]
            enc = self._tok(prompts, return_tensors="pt", padding=True, truncation=True,
                            max_length=self.cfg.max_input_tokens).to(self._model.device)
            with torch.no_grad():
                generated = self._model.generate(**enc, max_new_tokens=8)
            for i, text in zip(chunk, self._tok.batch_decode(generated, skip_special_tokens=True)):
                score = attrscore_label_score(text)
                out[i] = score if math.isfinite(score) else NAN
        return out


class HFClassifierScorer(NLIScorer):
    """Sequence-classification NLI model with explicit, name-based entailment label resolution."""

    name = "hf_classifier"

    def __init__(self, cfg: NLIConfig, device: str = "cpu"):
        self.cfg, self.device = cfg, device
        self._tok: Any = None
        self._model: Any = None
        self._ent_idx = -1

    @staticmethod
    def resolve_entailment_index(id2label: dict, label: str, explicit: int | None) -> int:
        """Find the entailment class index by name; raise rather than guess."""
        n = len(id2label)
        if explicit is not None:
            if not 0 <= explicit < n:
                raise ValueError(f"nli.entailment_index={explicit} out of range for {n} classes")
            return explicit
        names = {int(k): str(v).strip().lower() for k, v in id2label.items()}
        hits = [i for i, v in names.items() if v == label.strip().lower()]
        if len(hits) != 1:
            raise ValueError(f"Cannot identify the entailment class: id2label={names}, wanted label '{label}'. "
                             "Set nli.entailment_label or nli.entailment_index explicitly.")
        return hits[0]

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError("transformers + torch are required for hf_classifier NLI") from exc
        log.info("Loading NLI classifier %s on %s", self.cfg.checkpoint, self.device)
        tok = AutoTokenizer.from_pretrained(self.cfg.checkpoint)
        model = from_pretrained_with_dtype(AutoModelForSequenceClassification, self.cfg.checkpoint,
                                           _resolve_dtype(torch, self.cfg.dtype, self.device)).to(self.device).eval()
        self._ent_idx = self.resolve_entailment_index(model.config.id2label, self.cfg.entailment_label, self.cfg.entailment_index)
        self._tok, self._model = tok, model

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        self._ensure_loaded()
        import torch

        out = [NAN] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for chunk in batched(order, self.cfg.batch_size):
            enc = self._tok([str(pairs[i][0]) for i in chunk], [str(pairs[i][1]) for i in chunk], return_tensors="pt",
                            padding=True, truncation="only_first", max_length=min(self.cfg.max_input_tokens, 512)).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits.float(), dim=-1)[:, self._ent_idx]
            for i, s in zip(chunk, probs.tolist()):
                out[i] = float(s) if math.isfinite(s) else NAN
        return out


_STOP = frozenset("a an the is are was were be been of in on at to for and or by with as from that this it its has have had".split())


class MockNLIScorer(NLIScorer):
    """Offline lexical scorer: fraction of the hypothesis' content words present in the premise."""

    name = "mock"

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        out: list[float] = []
        for premise, hypothesis in pairs:
            p = set(re.findall(r"[a-z0-9]+", str(premise).lower()))
            h = [t for t in re.findall(r"[a-z0-9]+", str(hypothesis).lower()) if t not in _STOP]
            out.append(sum(t in p for t in h) / len(h) if h else 0.0)
        return out


def make_scorer(cfg: NLIConfig, device: str = "cpu") -> NLIScorer:
    """Build the configured NLI scorer (checkpoint loads lazily)."""
    if cfg.backend == "attrscore_t5":
        return AttrScoreT5Scorer(cfg, device)
    if cfg.backend == "true_t5":
        return TrueT5Scorer(cfg, device)
    if cfg.backend == "hf_classifier":
        return HFClassifierScorer(cfg, device)
    if cfg.backend == "mock":
        return MockNLIScorer()
    raise ValueError(f"Unknown NLI backend '{cfg.backend}'")
