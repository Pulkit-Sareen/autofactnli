"""AutoFactNLI: independent reimplementation of the hallucination-detection pipeline from the
HaluCheck paper (Heo, Son & Park, Expert Systems with Applications, 2025). Not an official release.

Importing this package never loads ML models or downloads anything.
"""
from .aggregation import VERDICT_FACTUAL, VERDICT_HALLUCINATED, VERDICT_UNSCORED
from .config import Config, load_config
from .pipeline import AutoFactNLI, FactResult, SentenceResult, TextResult

__all__ = [
    "AutoFactNLI", "Config", "load_config", "FactResult", "SentenceResult", "TextResult",
    "VERDICT_FACTUAL", "VERDICT_HALLUCINATED", "VERDICT_UNSCORED",
]
__version__ = "0.1.0"
