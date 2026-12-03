"""Atomic-fact decomposition with a documented 8-shot prompt and pluggable backends.

IMPORTANT: the paper reportedly used ``text-davinci-003`` (8-shot). That model is retired and the
paper's exact prompt was NOT retrievable, so the demonstrations below are ORIGINAL examples written
in the style of FActScore-type decomposition (RECONSTRUCTION CHOICE). Default backend is a small
local instruction model (``hf``); this is NOT the original model.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Sequence

from .config import DecompositionConfig
from .utils import batched, from_pretrained_with_dtype, get_logger

log = get_logger(__name__)

PROMPT_INSTRUCTION = (
    "Please break down the following text into independent atomic facts. Each fact must be a short, "
    "self-contained statement that can be verified on its own. Replace pronouns with the entity they "
    "refer to and do not add information that is not in the text. If the text contains no verifiable "
    'facts, write "NO FACTS".'
)

# 8 demonstrations (5 declarative, 2 question/answer, 1 no-fact). Original text; see module docstring.
DEMONSTRATIONS: list[tuple[str, list[str]]] = [
    ("Marie Curie was a Polish-born physicist and chemist who won Nobel Prizes in two different sciences.",
     ["Marie Curie was born in Poland.", "Marie Curie was a physicist.", "Marie Curie was a chemist.",
      "Marie Curie won Nobel Prizes.", "Marie Curie won Nobel Prizes in two different sciences."]),
    ("The Eiffel Tower, completed in 1889, stands in Paris and was designed by the engineering firm of Gustave Eiffel.",
     ["The Eiffel Tower was completed in 1889.", "The Eiffel Tower stands in Paris.",
      "The Eiffel Tower was designed by the engineering firm of Gustave Eiffel."]),
    ("Mount Kilimanjaro is the highest mountain in Africa and is located in Tanzania.",
     ["Mount Kilimanjaro is the highest mountain in Africa.", "Mount Kilimanjaro is located in Tanzania."]),
    ("Ada Lovelace worked with Charles Babbage on the Analytical Engine and is often regarded as an early computer programmer.",
     ["Ada Lovelace worked with Charles Babbage.", "Ada Lovelace worked on the Analytical Engine.",
      "Ada Lovelace is often regarded as an early computer programmer."]),
    ("The Amazon River flows through Peru, Colombia and Brazil before reaching the Atlantic Ocean.",
     ["The Amazon River flows through Peru.", "The Amazon River flows through Colombia.",
      "The Amazon River flows through Brazil.", "The Amazon River reaches the Atlantic Ocean."]),
    ("Question: Who wrote the novel Frankenstein? Answer: Mary Shelley",
     ["Mary Shelley wrote the novel Frankenstein."]),
    ("Question: In which year did the Berlin Wall fall? Answer: 1989",
     ["The Berlin Wall fell in 1989."]),
    ("I'm not sure about that, but I can try to help you find out.", []),
]


def render_default_prompt(text: str) -> str:
    """Render the 8-shot prompt for ``text``."""
    blocks = [PROMPT_INSTRUCTION, ""]
    for demo_text, facts in DEMONSTRATIONS:
        blocks.append(f"Text: {demo_text}")
        blocks.append("Facts:")
        blocks.extend([f"- {f}" for f in facts] or ["NO FACTS"])
        blocks.append("")
    blocks.append(f"Text: {text}")
    blocks.append("Facts:")
    return "\n".join(blocks)


def render_prompt(text: str, template: str | None = None) -> str:
    """Render with a custom template containing ``{text}`` (plain replace, so braces in text are safe)."""
    if template is None:
        return render_default_prompt(text)
    if "{text}" not in template:
        raise ValueError("Custom prompt template must contain the placeholder {text}")
    return template.replace("{text}", text)


_BULLET = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)])\s*")


def parse_facts(raw: str | None, max_facts: int = 20, min_words: int = 2, max_chars: int = 500) -> list[str]:
    """Parse model output into a validated list of unique atomic facts.

    Stops at an echoed ``Text:`` block, strips bullets/numbering, drops ``NO FACTS``, empty,
    too-short and over-long lines, de-duplicates (case-insensitive) and caps at ``max_facts``.
    Never raises on malformed output; returns ``[]`` instead.
    """
    if not isinstance(raw, str) or not raw.strip():
        return []
    raw = re.split(r"\n\s*Text:", "\n" + raw, maxsplit=1)[0]
    facts: list[str] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        fact = _BULLET.sub("", line).strip().strip('"').strip()
        if not fact or fact.upper().rstrip(".") == "NO FACTS" or fact.lower().startswith("facts:"):
            continue
        if len(fact.split()) < min_words or len(fact) > max_chars:
            continue
        key = fact.lower()
        if key in seen:
            continue
        seen.add(key)
        facts.append(fact)
        if len(facts) >= max_facts:
            break
    return facts


class DecompositionError(RuntimeError):
    """Raised when a backend cannot produce output (e.g. API failure after retries)."""


class Decomposer(ABC):
    """Interface: map texts to lists of atomic facts."""

    name: str = "decomposer"

    @abstractmethod
    def decompose(self, texts: Sequence[str]) -> list[list[str]]:
        """Return one list of facts per input text (same order)."""


class MockDecomposer(Decomposer):
    """Offline, deterministic, NON-SEMANTIC decomposer for tests/demos.

    Uses an explicit ``mapping`` when given; otherwise splits on ``;`` / `` and `` when each part has
    >= 3 words, else returns the text itself as one fact.
    """

    name = "mock"

    def __init__(self, mapping: dict[str, list[str]] | None = None):
        self.mapping = mapping or {}

    def decompose(self, texts: Sequence[str]) -> list[list[str]]:
        out: list[list[str]] = []
        for t in texts:
            if t in self.mapping:
                out.append(list(self.mapping[t]))
                continue
            t = (t or "").strip().rstrip(".")
            parts = [p.strip() for p in re.split(r";|\band\b", t) if p.strip()]
            out.append(parts if len(parts) > 1 and all(len(p.split()) >= 3 for p in parts) else ([t] if t else []))
        return out


class HFDecomposer(Decomposer):
    """Local Hugging Face causal LM (greedy decoding). Lazy-loaded; chat template used when available."""

    name = "hf"

    def __init__(self, cfg: DecompositionConfig, device: str = "cpu", template: str | None = None):
        self.cfg, self.device, self.template = cfg, device, template
        self._tok: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("transformers + torch are required for the 'hf' decomposer: pip install -r requirements.txt") from exc
        log.info("Loading decomposition model %s on %s", self.cfg.model, self.device)
        tok = AutoTokenizer.from_pretrained(self.cfg.model)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        model = from_pretrained_with_dtype(AutoModelForCausalLM, self.cfg.model, dtype).to(self.device).eval()
        self._tok, self._model = tok, model

    def _format(self, text: str) -> str:
        prompt = render_prompt(text, self.template)
        if getattr(self._tok, "chat_template", None):
            return self._tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return prompt

    def decompose(self, texts: Sequence[str]) -> list[list[str]]:
        self._ensure_loaded()
        import torch

        results: list[list[str]] = []
        for chunk in batched(list(texts), self.cfg.batch_size):
            prompts = [self._format(t) for t in chunk]
            enc = self._tok(prompts, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                out = self._model.generate(**enc, max_new_tokens=self.cfg.max_new_tokens, do_sample=False,
                                           pad_token_id=self._tok.pad_token_id)
            for row in out[:, enc["input_ids"].shape[1]:]:
                results.append(parse_facts(self._tok.decode(row, skip_special_tokens=True), self.cfg.max_facts))
        return results


class OpenAICompatibleDecomposer(Decomposer):
    """Any OpenAI-compatible HTTP endpoint (OpenAI, vLLM, Ollama, LM Studio) using only the stdlib."""

    name = "openai_compatible"

    def __init__(self, cfg: DecompositionConfig, template: str | None = None):
        self.cfg, self.template = cfg, template

    def _request(self, prompt: str) -> str:
        base = self.cfg.api_base.rstrip("/")
        chat = self.cfg.api_mode == "chat"
        body: dict[str, Any] = {"model": self.cfg.model, "temperature": 0, "max_tokens": self.cfg.max_new_tokens, "stop": ["\nText:"]}
        body.update({"messages": [{"role": "user", "content": prompt}]} if chat else {"prompt": prompt})
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.cfg.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{base}/{'chat/completions' if chat else 'completions'}",
                                     data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        last: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.request_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                return choice["message"]["content"] if chat else choice["text"]
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
                last = exc
            time.sleep(2 ** attempt)
        raise DecompositionError(f"Decomposition API call failed after {self.cfg.max_retries} attempt(s): {last!r}")

    def decompose(self, texts: Sequence[str]) -> list[list[str]]:
        return [parse_facts(self._request(render_prompt(t, self.template)), self.cfg.max_facts) for t in texts]


def make_decomposer(cfg: DecompositionConfig, device: str = "cpu") -> Decomposer:
    """Build the configured decomposer (models are not loaded until first use)."""
    template = None
    if cfg.prompt_path:
        with open(cfg.prompt_path, "r", encoding="utf-8") as fh:
            template = fh.read()
    if cfg.backend == "mock":
        return MockDecomposer()
    if cfg.backend == "hf":
        return HFDecomposer(cfg, device, template)
    if cfg.backend == "openai_compatible":
        return OpenAICompatibleDecomposer(cfg, template)
    raise ValueError(f"Unknown decomposition backend '{cfg.backend}'")
