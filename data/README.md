# Data directory

The Waymo Open Dataset is **not** included (licence + size) and is never downloaded automatically.

## Getting a few Waymo segments (manual)
1. Accept the licence at https://waymo.com/open and sign in with the Google account used for access.
2. Download Perception **v2** Parquet components for a few segments from the Google Cloud bucket listed on the
   download page (e.g. with `gcloud storage cp` / `gsutil cp`). Only these components are needed:

| component | needed for | size |
|---|---|---|
| `camera_box` | ground truth 2D boxes + IDs (required) | small |
| `camera_calibration` | camera intrinsics/extrinsics (required) | tiny |
| `vehicle_pose` | MotionGuard (strongly recommended) | small |
| `camera_image` | YOLO detector + demo video (optional) | large |

3. Arrange them like this (same segment file name in every component folder). The per-segment layout
   `validation/<segment>/<component>/<segment>.parquet` (used for our 5 segments) is also accepted:
```
$WAYMO_DATA_ROOT/
  validation/
    camera_box/<segment>.parquet
    camera_calibration/<segment>.parquet
    vehicle_pose/<segment>.parquet
    camera_image/<segment>.parquet        # optional
```
4. `export WAYMO_DATA_ROOT=/path/to/that/folder` (or edit `configs/dataset.yaml`), then
   `python scripts/prepare_waymo.py --inspect --check` to verify the schema, frame count and frame rate.
5. `python scripts/evaluate.py --source waymo`.

If the schema check fails, the error lists the expected and the actual columns; the column constants are at the top
of `src/trackguard/data/waymo_loader.py`.
