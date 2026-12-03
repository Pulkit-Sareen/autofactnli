from types import SimpleNamespace

import pytest

from scripts.prepare_halueval_final_split import (
    find_prior_split_paths,
    make_full_dataset_splits,
    make_unseen_splits,
)


def test_final_split_excludes_prior_questions_and_keeps_pairs_grouped():
    samples = [
        SimpleNamespace(index=index, question=f"Question {index}")
        for index in range(20)
    ]
    tune, test = make_unseen_splits(samples, {0, 1, 2, 3}, 5, 5, 17)
    assert len(tune) == 5
    assert len(test) == 5
    assert not (set(tune) & set(test))
    assert not (set(tune + test) & {0, 1, 2, 3})


def test_final_split_requires_enough_unused_groups():
    samples = [
        SimpleNamespace(index=index, question=f"Question {index}")
        for index in range(6)
    ]
    with pytest.raises(ValueError, match="Not enough unused question groups"):
        make_unseen_splits(samples, {0, 1, 2}, 2, 2, 17)


def test_full_dataset_split_uses_all_questions_and_unseen_test_groups():
    samples = [
        SimpleNamespace(index=index, question=f"Question {index}")
        for index in range(20)
    ]
    previously_used = set(range(8))
    tune, test = make_full_dataset_splits(samples, previously_used, 5, 23)
    assert len(tune) == 15
    assert len(test) == 5
    assert set(tune) | set(test) == set(range(20))
    assert not (set(tune) & set(test))
    assert not (set(test) & previously_used)


def test_prior_split_discovery_includes_archived_split_files(tmp_path):
    archive = tmp_path / "halueval_prior_splits_seed2028"
    archive.mkdir()
    archived_split = archive / "earlier_run.json"
    archived_split.write_text("{}", encoding="utf-8")
    run = tmp_path / "older_run"
    run.mkdir()
    saved_split = run / "splits.json"
    saved_split.write_text("{}", encoding="utf-8")
    assert find_prior_split_paths(tmp_path) == sorted([archived_split, saved_split])
