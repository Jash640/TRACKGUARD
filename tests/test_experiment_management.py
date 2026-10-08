"""Experiment management for the real-Waymo study: content-blind segment selection and per-segment comparisons."""

from __future__ import annotations

import importlib.util

import numpy as np

from trackguard.utils.config import PROJECT_ROOT


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_segment_selection_is_deterministic_and_excludes_evaluated_segment():
    select = _load_script("select_waymo_segments")
    listing = [f"gs://bucket/validation/camera_box/seg_{i:03d}.parquet\n" for i in range(50)]
    listing.append(f"gs://bucket/validation/camera_box/{select.ALREADY_EVALUATED[0]}.parquet\n")
    first, total = select.select(listing)
    second, _ = select.select(list(reversed(listing)))  # listing order must not matter
    assert first == second and len(first) == 4 and len(set(first)) == 4 and total == 51
    assert select.ALREADY_EVALUATED[0] not in first
    assert select.select(listing, seed=select.SEED + 1)[0] != first


def test_paired_comparison_counts_improved_worse_and_tied_segments():
    evaluate = _load_script("evaluate")
    per_sequence = {
        "trackguard_full": {"a": {"MOTA": 0.5, "IDF1": 0.6, "IDSW": 3}, "b": {"MOTA": 0.4, "IDF1": 0.5, "IDSW": 9},
                            "c": {"MOTA": 0.3, "IDF1": 0.4, "IDSW": 5}},
        "bytetrack_baseline": {"a": {"MOTA": 0.4, "IDF1": 0.6, "IDSW": 5}, "b": {"MOTA": 0.5, "IDF1": 0.4, "IDSW": 7},
                               "c": {"MOTA": 0.2, "IDF1": 0.3, "IDSW": 5}},
    }
    result = evaluate.paired_comparison(per_sequence, "trackguard_full")
    mota = result["trackguard_full_vs_bytetrack_baseline/MOTA"]
    assert (mota["sequences_improved"], mota["sequences_worse"], mota["sequences_tied"]) == (2, 1, 0)
    idsw = result["trackguard_full_vs_bytetrack_baseline/IDSW"]  # lower is better
    assert (idsw["sequences_improved"], idsw["sequences_worse"], idsw["sequences_tied"]) == (1, 1, 1)
    assert np.isclose(result["trackguard_full_vs_bytetrack_baseline/IDF1"]["mean_difference"], 0.2 / 3)
