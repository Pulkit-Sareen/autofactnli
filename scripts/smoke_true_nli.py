"""Score one evidence/claim pair with the configured real T5 support model.

This intentionally bypasses decomposition, retrieval, corpora, and evaluation. It
is only a model-format/VRAM smoke test; it does not establish pipeline quality.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.config import add_config_args, config_from_args  # noqa: E402
from autofactnli.nli import make_scorer  # noqa: E402
from autofactnli.utils import resolve_device  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--premise", default="Paris is the capital of France.")
    parser.add_argument("--hypothesis", default="Paris is in France.")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    if cfg.nli.backend not in ("attrscore_t5", "true_t5"):
        parser.error("This smoke test requires attrscore_t5 or true_t5; it never substitutes a mock scorer.")
    score = make_scorer(cfg.nli, resolve_device(cfg.device)).score_pairs([(args.premise, args.hypothesis)])[0]
    if not math.isfinite(score):
        raise RuntimeError("The model returned a non-finite score; the pair is unscored, not replaced with a mock score.")
    print(f"checkpoint={cfg.nli.checkpoint}")
    print(f"entailment_score={score:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
