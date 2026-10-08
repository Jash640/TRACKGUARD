"""Reproducible, content-blind selection of additional Waymo validation segments.

Rule: take the official Waymo Open Dataset v2.0.1 validation listing (segment names of
``gs://waymo_open_dataset_v_2_0_1/validation/camera_box/``), sort it, remove segments already
evaluated, and draw N names with ``numpy.random.default_rng(SEED).choice(..., replace=False)``.
Only names are used — no segment content or result is looked at before selection.

Usage:
  gcloud storage ls gs://waymo_open_dataset_v_2_0_1/validation/camera_box/ > listing.txt
  python scripts/select_waymo_segments.py listing.txt
"""

from __future__ import annotations

import argparse

import numpy as np

SEED = 20261008  # fixed before selection (date the multi-segment experiment was set up)
ALREADY_EVALUATED = ["10203656353524179475_7625_000_7645_000"]
NUM_NEW = 4


def select(listing_lines: list[str], seed: int = SEED, num_new: int = NUM_NEW) -> tuple[list[str], int]:
    names = sorted({line.strip().rsplit("/", 1)[-1].removesuffix(".parquet")
                    for line in listing_lines if line.strip().endswith(".parquet")})
    candidates = [name for name in names if name not in ALREADY_EVALUATED]
    chosen = np.random.default_rng(seed).choice(len(candidates), size=num_new, replace=False)
    return [candidates[i] for i in chosen], len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("listing", help="output of `gcloud storage ls .../validation/camera_box/`")
    args = parser.parse_args()
    with open(args.listing, encoding="utf-8") as handle:
        selected, total = select(handle.readlines())
    print(f"official validation segments: {total}; excluded (already evaluated): {ALREADY_EVALUATED}")
    print(f"seed {SEED}; selected {len(selected)}:")
    for name in selected:
        print(f"  {name}")


if __name__ == "__main__":
    main()
