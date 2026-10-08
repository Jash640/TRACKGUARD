"""Inspect and validate LOCAL Waymo Open Dataset v2 files. This script never downloads anything.

  --inspect   list what is under the data root and print the Parquet schema of each component
  --check     load every segment (boxes + poses + calibration, no images) and report frame count,
              measured frame rate, pose availability and object counts

The data root comes from configs/dataset.yaml (waymo.data_root, default ${WAYMO_DATA_ROOT:data/waymo}).
See data/README.md for which files to place where.

Usage:  WAYMO_DATA_ROOT=/path/to/waymo python scripts/prepare_waymo.py --inspect --check
"""

from __future__ import annotations

import argparse
from pathlib import Path

from trackguard.data import waymo_loader as wl
from trackguard.utils.config import load_config, resolve_path
from trackguard.utils.logging import setup_logging


def inspect(root: Path, split: str) -> None:
    print(wl.describe_layout(root))
    split_dir = root / split
    if not split_dir.is_dir():
        return
    for segment in wl.find_segments(root, split)[:1]:
        for component in ("camera_box", "camera_calibration", "vehicle_pose", "camera_image"):
            path = wl.component_path(root, split, component, segment)
            if not path.exists():
                print(f"\n[{component}] missing for {segment}")
                continue
            print(f"\n[{component}] schema of {path.relative_to(root)}:")
            for column in wl.read_schema(path):
                print(f"   {column}")


def check(root: Path, split: str, camera: str, object_types: list[int]) -> None:
    segments = wl.find_segments(root, split)
    if not segments:
        print(f"No segments with a camera_box component under {root / split}.")
        return
    for segment in segments:
        try:
            sequence = wl.load_segment(root, split, segment, camera, object_types, load_images=False)
        except wl.WaymoFormatError as error:
            print(f"[FAIL] {segment}: {error}")
            continue
        intervals = sequence.metadata["frame_interval_s"]
        n_boxes = sum(len(g) for g in sequence.ground_truth or [])
        print(f"[OK] {sequence.describe()}\n     frame interval median {intervals['median']:.3f}s "
              f"(min {intervals['min']:.3f}, max {intervals['max']:.3f}); poses: {sequence.metadata['has_poses']}; "
              f"{n_boxes} {camera} boxes; images present: "
              f"{wl.component_path(root, split, 'camera_image', segment).exists()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    setup_logging("WARNING")
    cfg = load_config("dataset")["waymo"]
    root = resolve_path(cfg["data_root"])
    if not root.exists():
        raise SystemExit(f"Waymo data root {root} does not exist. Set WAYMO_DATA_ROOT or edit configs/dataset.yaml; "
                         "see data/README.md. (This script does not download data.)")
    if args.inspect or not args.check:
        inspect(root, cfg["split"])
    if args.check:
        check(root, cfg["split"], cfg.get("camera", "FRONT"), cfg.get("object_types", [1, 2, 4]))


if __name__ == "__main__":
    main()
