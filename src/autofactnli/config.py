"""Typed, validated configuration loaded from YAML with ``--set a.b=value`` overrides."""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from .utils import save_json, to_jsonable

NAN_POLICIES = ("skip", "zero")
NO_EVIDENCE_POLICIES = ("zero", "skip")
EMPTY_DECOMP_POLICIES = ("sentence_fallback", "unscored")
EVIDENCE_MODES = ("max", "concat")
DECOMP_BACKENDS = ("hf", "openai_compatible", "mock")
NLI_BACKENDS = ("attrscore_t5", "true_t5", "hf_classifier", "mock")
INDEX_BACKENDS = ("faiss", "numpy")
TEXT_MODES = ("question_answer", "answer")
CRITERIA = ("f1", "accuracy")


@dataclass
class CorpusConfig:
    raw_path: str = "data/raw_documents"
    passages_path: str = "data/passages.jsonl"
    chunk_words: int = 100
    chunk_overlap_words: int = 0
    min_chunk_words: int = 5
    include_title: bool = True


@dataclass
class DecompositionConfig:
    backend: str = "hf"
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    batch_size: int = 4
    max_new_tokens: int = 256
    max_facts: int = 20
    prompt_path: str | None = None
    api_base: str = "https://api.openai.com/v1"
    api_mode: str = "chat"
    api_key_env: str = "OPENAI_API_KEY"
    request_timeout: int = 60
    max_retries: int = 3


@dataclass
class RetrievalConfig:
    embedding_model: str = "sentence-transformers/gtr-t5-base"
    embedding_dim: int = 768
    max_seq_length: int = 256
    batch_size: int = 64
    normalize: bool = True
    index_backend: str = "faiss"
    index_dir: str = "artifacts/index"
    top_k: int = 5


@dataclass
class NLIConfig:
    backend: str = "attrscore_t5"
    checkpoint: str = "osunlp/attrscore-flan-t5-xl"
    batch_size: int = 4
    max_input_tokens: int = 1024
    dtype: str = "auto"
    quantization: str = "none"
    entailment_label: str = "entailment"
    entailment_index: int | None = None


@dataclass
class AggregationConfig:
    threshold: float = 0.5
    nan_policy: str = "skip"
    no_evidence_policy: str = "zero"
    empty_decomposition_policy: str = "sentence_fallback"
    evidence_mode: str = "max"
    sentence_batch_size: int = 8


@dataclass
class EvaluationConfig:
    dataset_path: str = "data/halueval/qa_data.json"
    output_dir: str = "artifacts/eval"
    n_tune: int = 200
    n_test: int = 500
    text_mode: str = "question_answer"
    criterion: str = "f1"
    threshold_grid: list[float] | None = None


_SECTIONS: dict[str, type] = {
    "corpus": CorpusConfig,
    "decomposition": DecompositionConfig,
    "retrieval": RetrievalConfig,
    "nli": NLIConfig,
    "aggregation": AggregationConfig,
    "evaluation": EvaluationConfig,
}


def _build_section(cls: type, data: Any, name: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"Config section '{name}' must be a mapping, got {type(data).__name__}")
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - valid)
    if unknown:
        raise ValueError(f"Unknown key(s) in config section '{name}': {unknown}. Valid keys: {sorted(valid)}")
    return cls(**data)


@dataclass
class Config:
    seed: int = 42
    device: str = "auto"
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    decomposition: DecompositionConfig = field(default_factory=DecompositionConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    nli: NLIConfig = field(default_factory=NLIConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Config":
        data = dict(data or {})
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in _SECTIONS:
                kwargs[key] = _build_section(_SECTIONS[key], value, key)
            elif key in ("seed", "device"):
                kwargs[key] = value
            else:
                raise ValueError(
                    f"Unknown top-level config key '{key}'. Valid: seed, device, {', '.join(_SECTIONS)}"
                )
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict:
        return to_jsonable(dataclasses.asdict(self))

    def validate(self) -> None:
        """Raise ``ValueError`` with an actionable message for invalid settings."""

        def check(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"Invalid config: {msg}")

        c, d, r, n, a, e = self.corpus, self.decomposition, self.retrieval, self.nli, self.aggregation, self.evaluation
        check(isinstance(self.seed, int), "seed must be an integer")
        check(c.chunk_words >= 1, "corpus.chunk_words must be >= 1")
        check(0 <= c.chunk_overlap_words < c.chunk_words, "corpus.chunk_overlap_words must be in [0, chunk_words)")
        check(c.min_chunk_words >= 1, "corpus.min_chunk_words must be >= 1")
        check(d.backend in DECOMP_BACKENDS, f"decomposition.backend must be one of {DECOMP_BACKENDS}")
        check(d.api_mode in ("chat", "completions"), "decomposition.api_mode must be 'chat' or 'completions'")
        check(d.batch_size >= 1 and d.max_new_tokens >= 1 and d.max_facts >= 1, "decomposition sizes must be >= 1")
        check(r.top_k >= 1 and r.batch_size >= 1 and r.embedding_dim >= 1, "retrieval top_k/batch_size/embedding_dim must be >= 1")
        check(r.index_backend in INDEX_BACKENDS, f"retrieval.index_backend must be one of {INDEX_BACKENDS}")
        check(n.backend in NLI_BACKENDS, f"nli.backend must be one of {NLI_BACKENDS}")
        check(n.batch_size >= 1 and n.max_input_tokens >= 32, "nli.batch_size >= 1 and nli.max_input_tokens >= 32 required")
        check(n.dtype in ("auto", "fp32", "bf16", "fp16"), "nli.dtype must be auto|fp32|bf16|fp16")
        check(n.quantization in ("none", "8bit", "4bit"), "nli.quantization must be none|8bit|4bit")
        check(a.nan_policy in NAN_POLICIES, f"aggregation.nan_policy must be one of {NAN_POLICIES}")
        check(a.no_evidence_policy in NO_EVIDENCE_POLICIES, f"aggregation.no_evidence_policy must be one of {NO_EVIDENCE_POLICIES}")
        check(a.empty_decomposition_policy in EMPTY_DECOMP_POLICIES, f"aggregation.empty_decomposition_policy must be one of {EMPTY_DECOMP_POLICIES}")
        check(a.evidence_mode in EVIDENCE_MODES, f"aggregation.evidence_mode must be one of {EVIDENCE_MODES}")
        check(a.sentence_batch_size >= 1, "aggregation.sentence_batch_size must be >= 1")
        check(e.n_tune >= 1 and e.n_test >= 1, "evaluation.n_tune and n_test must be >= 1")
        check(e.text_mode in TEXT_MODES, f"evaluation.text_mode must be one of {TEXT_MODES}")
        check(e.criterion in CRITERIA, f"evaluation.criterion must be one of {CRITERIA}")


def _set_nested(data: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"Override '{dotted}': '{k}' is not a section")
    node[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: Sequence[str] | None = None) -> Config:
    """Load config from YAML (or defaults if ``path`` is None) and apply ``key=value`` overrides."""
    data: dict = {}
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        data = loaded or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config file {p} must contain a YAML mapping")
    data = Config.from_dict(data).to_dict()
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like section.key=value")
        key, raw = item.split("=", 1)
        _set_nested(data, key.strip(), yaml.safe_load(raw))
    return Config.from_dict(data)


def save_config(cfg: Config, path: str | Path) -> Path:
    """Persist the effective configuration as JSON (for reproducibility records)."""
    return save_json(cfg.to_dict(), path)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--config`` and repeatable ``--set section.key=value`` options."""
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set retrieval.top_k=3 (repeatable)")


def config_from_args(args: argparse.Namespace) -> Config:
    """Build a ``Config`` from parsed CLI args (falls back to defaults if the default file is absent)."""
    path = Path(args.config)
    if not path.is_file() and args.config == "configs/default.yaml":
        return load_config(None, args.overrides)
    return load_config(path, args.overrides)
