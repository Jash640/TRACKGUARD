# Real Waymo Open Dataset validation (one segment)

**Status: executed successfully end to end on REAL Waymo data.** This is a validation on **one** 20-second
segment, not a benchmark result. Synthetic results are reported separately (README §14) and were not changed.

## 1. The data that was actually used
Waymo Open Dataset **v2.0.1, validation split**, segment `10203656353524179475_7625_000_7645_000`, components
`camera_box`, `camera_image`, `camera_calibration`, `vehicle_pose` (≈ 330 MB, almost all images).

Verified from the files themselves (`scripts/prepare_waymo.py --inspect --check`):

| Item | Finding |
|---|---|
| Layout | `validation/<segment>/<component>/<segment>.parquet` — one level deeper than the bucket layout; the loader now accepts both |
| Schema | every column name the loader reads is present, exactly as in the official component definitions; extra columns: `index` (stored pandas index), box `difficulty_level.*`, calibration distortion `k1,k2,p1,p2,k3` and `rolling_shutter_direction`, image pose/velocity/rolling-shutter fields |
| Cameras | 5 (FRONT, FRONT_LEFT, FRONT_RIGHT, SIDE_LEFT, SIDE_RIGHT) in boxes, images and calibration; 198 images per camera |
| Frames | 198, interval 0.1000 s (min 0.0998, max 0.1002), 19.7 s; pose, image and box timestamps are identical sets → components join exactly on `key.frame_timestamp_micros` |
| FRONT labels | 4 097 boxes, 71 object IDs (3 470 vehicle, 627 pedestrian, 0 cyclist), ≈ 21 per frame, no duplicate (frame, ID); IDs are per camera; box heights 4–902 px |
| Calibration | FRONT f = 2059 px, 1920×1280, mounted at (1.54, −0.02, 2.12) m; optical axis = vehicle +x (confirms the x-forward camera convention used by the code); radial distortion k1 = 0.042, k2 = −0.342 (ignored by the code) |
| Pose | valid rigid 4×4 row-major transforms; ego speed ≈ 18 m/s (65 km/h), 347 m travelled, 9.5° heading change |
| Images | all 198 FRONT JPEGs decode to 1920×1280×3 |

Scene: a fast multi-lane arterial road with a construction zone, parked work trucks, mostly distant vehicles and a few
pedestrians.

## 2. Protocol (fixed before looking at tracking results)
* Camera: FRONT. Tracker: the synthetic-validated configuration **unchanged** (no tuning on this segment).
* **Main run — real detector:** pretrained YOLOv8m (COCO → Waymo classes), chosen a priori because many objects are
  small. **Control run — GT-derived simulated detector** (same sensor model as the synthetic study; Waymo has no
  visibility value, so occlusion-dependent misses are not simulated → optimistic).
* GT: boxes ≥ 12 px tall (the synthetic GT rule; 7 % of boxes removed, all 71 objects kept). An all-labels run is
  also reported.
* PreMortem: **the model trained on SYNTHETIC data**, applied unchanged (cross-domain transfer test). With one
  segment there is no honest way to train and test PreMortem on Waymo.
* Ground truth is used only for evaluation. `run_inference()` received no ground truth in any run.

Result files: `outputs/results_summary/summary_waymo_*.md` (+ JSON).

## 3. Detection is the bottleneck
| detector | precision | recall | recall 12–25 px | 25–50 px | 50–100 px | > 100 px |
|---|---|---|---|---|---|---|
| YOLOv8m (real images) | 0.345 | 0.355 | 0.17 | 0.46 | 0.61 | 0.47 |
| GT-derived (control) | 0.973 | 0.578 | 0.23 | 0.80 | 0.92 | 0.91 |

44 % of the GT boxes are 12–25 px tall. Inspection of frames shows that Waymo's camera labels also include objects
that no image detector can see (a car hidden behind shrubs, a truck whose labelled extent continues behind
vegetation, a trailer-mounted arrow board, many distant cars). The median score of correct YOLO detections is 0.54,
below ByteTrack's default new-track threshold of 0.6, so many true detections never start a track.

## 4. Tracking results (REAL Waymo, 198 frames, 3 792 GT boxes)
| variant | YOLO: MOTA | IDF1 | IDSW | Frag | control: MOTA | IDF1 | IDSW | Frag |
|---|---|---|---|---|---|---|---|---|
| ByteTrack (default) | 0.104 | 0.216 | 12 | 24 | 0.400 | 0.480 | 85 | 203 |
| ByteTrack + MotionGuard | 0.107 | 0.253 | 8 | 19 | 0.468 | 0.557 | 73 | 250 |
| ByteTrack 3 s + MotionGuard (strong baseline) | 0.108 | 0.254 | 8 | 19 | 0.462 | 0.556 | 95 | 257 |
| ByteTrack + GhostTrack | 0.100 | 0.217 | 17 | 27 | 0.400 | 0.469 | 103 | 221 |
| GhostTrack + MotionGuard | 0.102 | 0.236 | 10 | 21 | 0.469 | 0.560 | 86 | 259 |
| **TRACKGUARD full** | **0.117** | 0.250 | **5** | 22 | **0.480** | 0.558 | 83 | 263 |

All labels (no 12 px filter), YOLO: ByteTrack MOTA 0.096 / IDF1 0.202; TRACKGUARD 0.109 / 0.234.
Post-hoc sensitivity (YOLO, thresholds lowered to high 0.3 / new 0.4 **after** seeing results — optimistic):
IDF1 rises slightly (TRACKGUARD 0.273) but MOTA falls (0.068) because of extra false tracks; the pre-specified
configuration remains the reported result.

**Interpretation.**
* Absolute numbers are low because of detection (§3), not because the tracker fails on real data.
* **MotionGuard is the clearest real-data effect.** At 18 m/s the image moves a lot between frames; with
  compensation the Kalman prediction overlaps the next detection far better (IoU ≈ 0.75–0.85 vs 0.5–0.7 without;
  `outputs/visualizations/waymo_yolo_gt12px/motionguard_prediction_iou.png`) and identity metrics improve in both
  runs (IDF1 +0.04 / +0.08).
* **GhostTrack shows no overall benefit over MotionGuard alone on this segment.** Without MotionGuard it is harmful
  (control IDSW 85 → 103). In the control, long gaps (11–20 frames) are recovered 5/12 times vs 0/10 (MotionGuard)
  and 1/14 (strong baseline) — consistent with the synthetic study but based on 12 events — while reconnection
  precision is lower (0.853 vs 0.932) and ID switches higher (86 vs 73). In the YOLO run the gap counts (≤ 11 per
  bucket) are too small to conclude anything.
* TRACKGUARD-full vs the strong baseline: YOLO IDF1 −0.004, MOTA +0.009, IDSW 8 → 5; control IDF1 +0.002, MOTA
  +0.018, IDSW 95 → 83. Single segment → no variance estimate; these differences are not evidence of improvement.

## 5. Feature evaluation on real data
**SwapRadar.** YOLO run: only 5 identity switches, **none swap-type** → early-warning recall/precision **cannot be
evaluated**. Control run: 54 % of swap-type switches (19/35) warned *before* they happened, median lead 6 frames;
25 % of all switches; episode precision 0.31; pair-frame AUROC 0.813 vs 0.625 for proximity alone (PR-AUC 0.279 vs
0.121). This reproduces the synthetic finding on real trajectories, with GT-derived detections.

**PreMortem (synthetic-trained, transfer).** YOLO run: 577 samples, 64 positive (14 failure events): AUROC 0.698,
PR-AUC 0.256 (base rate 0.111); precision 0.176 / recall 0.703 at the synthetic threshold; **Brier 0.126, worse than a
constant predictor (0.099)** — the probabilities are not calibrated for real data; all 14 events warned before they
happened (median lead 4.5 frames), but with many false alarms. Control run: AUROC 0.775, PR-AUC 0.668 (base 0.314),
event recall 0.887 of 160, median lead 7 frames, Brier 0.168 vs 0.215. The ranking signal transfers; calibration and
threshold do not. A Waymo-trained PreMortem needs several segments with a segment-level split.

**LinkLens.** YOLO: 778 decisions, control: 1 940. Decomposition error ≤ 1.1e-16 and **replay consistency 1.000** in
both — explanations reproduce the tracker exactly on real data. 11 % (YOLO) / 19 % (control) of decisions would change
if one cue were removed; in the control, 70 % of decisions at identity switches were fragile (n = 37).

**MotionGuard** — see §4. Ground-plane check: with ground z = 0, vehicles 40–150 px below the horizon imply heights of
2.1–2.2 m (plausible for this SUV/truck mix); far vehicles (footpoint < 40 px from the horizon, ≈ 220 m by ground
ray) are unreliable, so ground-mode compensation is applied only up to 80 m and far objects get rotation-only
compensation. Lens distortion (k2 = −0.34) is ignored.

## 6. Visualisation
`python scripts/visualize.py --source waymo --detector yolo` →
`outputs/videos/demo_10203656353524179475_7625_000_7645_000_yolo.mp4` (198 frames) and
`outputs/visualizations/waymo_yolo_gt12px/` (key frames: normal tracking, ghost with uncertainty ellipse, ghost
recovery, SwapRadar HIGH warning, PreMortem risk, LinkLens explanation; charts). Every frame is labelled
"WAYMO OPEN DATASET", the detector is named, and PreMortem is marked "trained on SYNTHETIC data – not validated here".
These images/videos contain Waymo imagery and are **not committed to git** (Waymo licence: no redistribution).

## 7. What this does and does not show
Shows: the full TRACKGUARD pipeline runs on real Waymo v2 data with a real detector; the loader, calibration
convention and pose handling are correct; MotionGuard clearly helps on a fast-moving real vehicle; LinkLens is exact;
SwapRadar's and PreMortem's ranking signals carry over to real trajectories.
Does not show: improvement of TRACKGUARD over a strong baseline on real data (one segment, differences within noise);
GhostTrack's value on real data; PreMortem calibration on real data; anything about other scenes, cameras or
detectors.
