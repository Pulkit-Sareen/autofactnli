"""Shared helpers: logging, seeding, device selection, safe file IO, batching.

Nothing here imports heavy ML libraries at module import time.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import math
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence, TypeVar

T = TypeVar("T")

_ROOT_LOGGER = "autofactnli"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the ``autofactnli`` namespace (configured once)."""
    root = logging.getLogger(_ROOT_LOGGER)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return logging.getLogger(name) if name else root


def set_seed(seed: int) -> None:
    """Seed ``random``, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_device(preference: str = "auto") -> str:
    """Resolve ``auto`` to ``cuda`` when available, else ``cpu``. Explicit values pass through."""
    pref = (preference or "auto").lower()
    if pref != "auto":
        return pref
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    """Convert dataclasses, Paths, NumPy scalars and non-finite floats to JSON-safe values."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item") and callable(obj.item) and not isinstance(obj, (str, bytes)):
        try:
            return to_jsonable(obj.item())  # NumPy scalar
        except (ValueError, TypeError):
            pass
    return obj


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write text via a temp file + rename so readers never see partial files."""
    p = Path(path)
    ensure_dir(p.parent)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return p


def save_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    """Save ``obj`` as strict JSON (NaN/inf become ``null``)."""
    return atomic_write_text(path, json.dumps(to_jsonable(obj), indent=indent, ensure_ascii=False) + "\n")


def load_json(path: str | Path) -> Any:
    """Load a JSON file with a clear error if it is missing or malformed."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON file not found: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {p}: {exc}") from exc


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> int:
    """Write rows as JSON lines; returns the number of rows written."""
    lines = [json.dumps(to_jsonable(r), ensure_ascii=False) for r in rows]
    atomic_write_text(path, "".join(line + "\n" for line in lines))
    return len(lines)


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield dict rows from a JSON-lines file, skipping blank lines."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSONL file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on line {lineno} of {p}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {lineno} of {p} is not a JSON object")
            yield row


def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """Yield consecutive slices of ``items`` with at most ``size`` elements."""
    if size < 1:
        raise ValueError(f"batch size must be >= 1, got {size}")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def progress(iterable: Iterable[T], desc: str = "", total: int | None = None) -> Iterable[T]:
    """Wrap ``iterable`` in tqdm if installed; otherwise return it unchanged."""
    if importlib.util.find_spec("tqdm") is None:
        return iterable
    from tqdm import tqdm

    return tqdm(iterable, desc=desc, total=total)


def split_sentences(text: str) -> list[str]:
    """Naive regex sentence splitter (no NLTK dependency). Good enough for demos/QA answers."""
    text = (text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if p.strip()]


def from_pretrained_with_dtype(cls: Any, name: str, dtype: Any, **kwargs: Any) -> Any:
    """Call ``cls.from_pretrained`` using ``dtype=`` (new) or ``torch_dtype=`` (older transformers)."""
    if dtype is None:
        return cls.from_pretrained(name, **kwargs)
    try:
        return cls.from_pretrained(name, dtype=dtype, **kwargs)
    except TypeError:
        return cls.from_pretrained(name, torch_dtype=dtype, **kwargs)
