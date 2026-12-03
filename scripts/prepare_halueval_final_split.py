"""Reserve new HaluEval tune/test questions excluded from prior saved splits."""
import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autofactnli.evaluation import dataset_fingerprint, load_halueval_qa, save_splits  # noqa: E402
from autofactnli.utils import ensure_dir, save_json  # noqa: E402


def collect_used_indices(split_paths: Sequence[Path], dataset_hash: str) -> set[int]:
    used: set[int] = set()
    for path in split_paths:
        split_data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if split_data.get("dataset_sha1") != dataset_hash:
            raise ValueError(f"Prior split uses a different dataset fingerprint: {path}")
        used.update(int(index) for index in split_data.get("tune_indices", []))
        used.update(int(index) for index in split_data.get("test_indices", []))
    return used


def find_prior_split_paths(artifacts_dir: Path) -> list[Path]:
    split_paths = set(artifacts_dir.rglob("splits.json"))
    archive_dir = artifacts_dir / "halueval_prior_splits_seed2028"
    if archive_dir.is_dir():
        split_paths.update(archive_dir.glob("*.json"))
    return sorted(split_paths)


def make_unseen_splits(
    samples: Sequence[Any],
    used_indices: set[int],
    n_tune: int,
    n_test: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    groups: dict[str, list[int]] = {}
    for sample in samples:
        question_key = " ".join(sample.question.lower().split())
        groups.setdefault(question_key, []).append(int(sample.index))

    available = [
        indices
        for indices in groups.values()
        if all(index not in used_indices for index in indices)
    ]
    random.Random(seed).shuffle(available)
    tune: list[int] = []
    test: list[int] = []
    for indices in available:
        if len(tune) < n_tune:
            tune.extend(indices)
        elif len(test) < n_test:
            test.extend(indices)
        else:
            break
    if len(tune) < n_tune or len(test) < n_test:
        raise ValueError(
            f"Not enough unused question groups: requested tune={n_tune}, test={n_test}; "
            f"available={sum(len(indices) for indices in available)}"
        )
    if set(tune) & set(test) or set(tune + test) & used_indices:
        raise AssertionError("Generated splits overlap each other or a previously used index")
    return tune, test


def make_full_dataset_splits(
    samples: Sequence[Any],
    used_indices: set[int],
    n_test: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Use every question: test only on unseen groups, tune on every other group."""
    groups: dict[str, list[int]] = {}
    for sample in samples:
        question_key = " ".join(sample.question.lower().split())
        groups.setdefault(question_key, []).append(int(sample.index))

    unseen_groups = [
        indices
        for indices in groups.values()
        if all(index not in used_indices for index in indices)
    ]
    if len(unseen_groups) < n_test:
        raise ValueError(
            f"Not enough unused question groups for test: requested {n_test}, "
            f"available {len(unseen_groups)}"
        )
    random.Random(seed).shuffle(unseen_groups)
    test = [index for group in unseen_groups[:n_test] for index in group]
    test_set = set(test)
    tune = [int(sample.index) for sample in samples if int(sample.index) not in test_set]
    if set(tune) & test_set:
        raise AssertionError("Generated tune/test splits overlap")
    if len(tune) + len(test) != len(samples):
        raise ValueError("Full-dataset split did not assign every sample exactly once")
    if test_set & used_indices:
        raise AssertionError("Final test split overlaps a previously used sample index")
    return tune, test


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/halueval/qa_data.json")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--output", default="artifacts/halueval_final_seed2028/splits.json")
    parser.add_argument("--n-tune", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument(
        "--use-all-data",
        action="store_true",
        help="put all non-test questions in tune; test is sampled only from previously unused questions",
    )
    args = parser.parse_args(argv)
    if args.n_tune < 1 or args.n_test < 1:
        raise ValueError("--n-tune and --n-test must be positive")

    dataset_path = Path(args.dataset)
    output_path = Path(args.output)
    manifest_path = output_path.with_name("split_manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing final split or manifest: {output_path}, {manifest_path}"
        )

    samples = load_halueval_qa(dataset_path)
    fingerprint = dataset_fingerprint(dataset_path)
    split_paths = find_prior_split_paths(Path(args.artifacts_dir))
    if not split_paths:
        raise FileNotFoundError(f"No prior splits.json files found under {args.artifacts_dir}")
    used_indices = collect_used_indices(split_paths, fingerprint)
    if args.use_all_data:
        tune, test = make_full_dataset_splits(samples, used_indices, args.n_test, args.seed)
    else:
        tune, test = make_unseen_splits(samples, used_indices, args.n_tune, args.n_test, args.seed)
    ensure_dir(output_path.parent)
    save_splits(output_path, dataset_path, tune, test, args.seed, len(tune), len(test))
    save_json({
        "dataset_sha1": fingerprint,
        "seed": args.seed,
        "requested_tune_questions": len(tune),
        "requested_test_questions": args.n_test,
        "actual_tune_questions": len(tune),
        "actual_test_questions": len(test),
        "used_all_dataset_questions": len(tune) + len(test) == len(samples),
        "previous_split_files": [str(path) for path in split_paths],
        "previously_used_sample_indices": len(used_indices),
        "new_split_indices_overlap_previous": 0,
        "tune_test_overlap": 0,
        "note": (
            "Indices excluded from all saved split files present at creation time. "
            "This is not a blinded test; HaluEval is public and the final test must not be used for further tuning."
        ),
    }, manifest_path)
    print(f"Reserved tune={len(tune)} test={len(test)} question groups")
    print(f"Excluded {len(used_indices)} indices found in {len(split_paths)} prior split files")
    print(f"Split file: {output_path}")
    print(f"Audit manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
