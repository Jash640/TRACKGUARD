# Real Waymo Open Dataset validation

Two real-data studies, both executed successfully. Synthetic results (README §14) are separate and unchanged.

* **Part A — five-segment evaluation (main real-data result).** 5 validation segments, 991 frames, one fixed
  configuration, segments chosen content-blind with a fixed seed.
* **Part B — single-segment deep dive** (the first segment; sections 1–7 below). Kept for its schema validation and
  diagnostics. Two of its conclusions were **not confirmed** by Part A (see A.6).

# Part A — five-segment evaluation

## A.1 Segment selection (pre-registered, content-blind)
* Source: official Waymo Open Dataset **v2.0.1 validation** listing
  (`gcloud storage ls gs://waymo_open_dataset_v_2_0_1/validation/camera_box/`), 202 segments; the listing is saved as
  `configs/waymo_v2_0_1_validation_listing.txt`.
* Rule (`scripts/select_waymo_segments.py`): sort the names, remove the already-evaluated segment, draw 4 with
  `numpy.random.default_rng(20261008).choice(..., replace=False)`. **Seed: 20261008.** Only names were used; no segment
  content or result was inspected before the draw. Sizes were checked afterwards only to confirm the files exist.
* Already evaluated (kept): `10203656353524179475_7625_000_7645_000`.
* Selected: `9265793588137545201_2981_960_3001_960`, `12374656037744638388_1412_711_1432_711`,
  `13941626351027979229_3363_930_3383_930`, `11387395026864348975_3820_000_3840_000`.
* Fixed list used for the run: `configs/waymo_segments_5seg.txt`. Downloaded components per segment: `camera_box`,
  `camera_calibration`, `camera_image`, `vehicle_pose` (≈ 1.46 GB for the four new segments).

| segment | frames | FRONT GT boxes ≥ 12 px (vehicle / pedestrian) | ego speed (median) | note |
|---|---|---|---|---|
| 10203656353524179475_7625_000_7645_000 | 198 | 3 167 / 625 | 18.0 m/s | construction zone, arterial road |
| 9265793588137545201_2981_960_3001_960 | 198 | 1 563 / 727 | 9.7 m/s | |
| 12374656037744638388_1412_711_1432_711 | 199 | 2 032 / 82 | 16.1 m/s | |
| 13941626351027979229_3363_930_3383_930 | 199 | 2 703 / 351 | 0.7 m/s | ego almost stationary |
| 11387395026864348975_3820_000_3840_000 | 197 | 4 137 / 37 | 0.7 m/s | ego almost stationary; one 0.2 s frame gap in the source |

No cyclist labels occur in the FRONT camera of these segments.

## A.2 Fixed configuration (identical for every segment; nothing tuned on Waymo)
FRONT camera; classes vehicle/pedestrian/cyclist; GT boxes ≥ 12 px; YOLOv8m; `configs/tracker.yaml` unchanged
(ByteTrack baseline, MotionGuard, GhostTrack, SwapRadar, thresholds); `configs/experiment.yaml` windows unchanged;
PreMortem = synthetic-trained model with its synthetic-validation threshold (0.218). Command:

    python scripts/evaluate.py --source waymo --detector yolo --segments @configs/waymo_segments_5seg.txt \
        --tag waymo_5seg_yolo_gt12px

Re-running the command reproduces the report bit-for-bit. Report: `outputs/results_summary/summary_waymo_5seg_yolo_gt12px.md`.

**Aggregation.** *Pooled* = raw counts (TP/FP/FN/IDSW, IDTP, HOTA components) summed over the 5 segments, then each
metric computed once. *Mean ± std* = unweighted mean and sample standard deviation of the per-segment values, shown
separately to expose variability. Feature statistics pool events/samples over segments.

## A.3 Per-segment results (YOLOv8m)
| segment | det P | det R | ByteTrack MOTA / IDF1 / IDSW | + MotionGuard | strong baseline (3 s + MG) | TRACKGUARD full |
|---|---|---|---|---|---|---|
| 10203656…7625 | 0.345 | 0.355 | 0.104 / 0.216 / 12 | 0.107 / 0.253 / 8 | 0.108 / 0.254 / 8 | 0.117 / 0.250 / 5 |
| 92657935…2981 | 0.665 | 0.671 | 0.393 / 0.452 / 16 | 0.480 / 0.589 / 6 | 0.481 / 0.608 / 5 | 0.474 / 0.611 / 9 |
| 12374656…1412 | 0.711 | 0.504 | 0.315 / 0.463 / 3 | 0.354 / 0.503 / 2 | 0.354 / 0.503 / 2 | 0.357 / 0.523 / 1 |
| 13941626…3363 | 0.742 | 0.858 | 0.606 / 0.755 / 2 | 0.615 / 0.763 / 1 | 0.624 / 0.737 / 2 | 0.613 / 0.759 / 4 |
| 11387395…3820 | 0.506 | 0.264 | 0.104 / 0.199 / 0 | 0.105 / 0.200 / 0 | 0.109 / 0.208 / 0 | 0.100 / 0.198 / 1 |
| **pooled** | 0.571 | 0.497 | **0.275 / 0.419 / 33** | **0.296 / 0.457 / 17** | **0.299 / 0.456 / 17** | **0.297 / 0.461 / 20** |
| mean ± std | | | 0.304±0.212 / 0.417±0.227 / 6.6±7.0 | 0.332±0.226 / 0.462±0.235 / 3.4±3.4 | 0.335±0.228 / 0.462±0.227 / 3.4±3.1 | 0.332±0.223 / 0.468±0.239 / 4.0±3.3 |

Pooled HOTA: ByteTrack 0.378, + MotionGuard 0.400, strong baseline 0.396, TRACKGUARD 0.400.

**Segment-level comparisons (TRACKGUARD full − baseline; no significance test is claimed with n = 5):**

| comparison | MOTA | IDF1 | IDSW (lower is better) |
|---|---|---|---|
| vs ByteTrack | +0.028 ± 0.035; better 4, worse 1 | +0.051 ± 0.065; better 4, worse 1 | −2.6 ± 4.3; better 3, worse 2 |
| vs strong baseline (ByteTrack 3 s + MotionGuard) | −0.003 ± 0.009; better 2, **worse 3** | +0.006 ± 0.014; better 3, worse 2 | +0.6 ± 2.7; better 2, **worse 3** |

## A.4 Interpretation
* **Detection still dominates.** Detector recall ranges 0.26–0.86 across segments and tracking accuracy follows it.
* **MotionGuard is the one consistent real-data effect:** ByteTrack → ByteTrack + MotionGuard improves MOTA and IDF1
  on **5/5** segments and reduces ID switches on 4/5 (one tie), pooled IDSW 33 → 17. The gain is small on the two
  segments where the ego vehicle is almost stationary, as expected.
* **TRACKGUARD full does not improve over the strong MotionGuard baseline** across these 5 segments (mixed signs,
  mean differences far smaller than their spread). Its gain over ByteTrack is essentially the MotionGuard gain.
* **GhostTrack:** overall same-ID recovery 0.71 (n = 70 gaps) vs 0.70 (n = 53) for the strong baseline; for gaps of
  ≥ 11 frames 5/11 vs 2/11 recovered (very few events). The tracker's own ghost reconnections were correct 29 times
  and wrong 6 times (precision 0.83) vs 13 / 2 (0.87) for the strong baseline. Without MotionGuard, GhostTrack is
  harmful (ID switches 33 → 43; 14 correct vs 12 wrong reconnections).

## A.5 Features on real data
**SwapRadar — not evaluable.** Only 20 identity switches occurred in 991 frames, and only **1** was an identity
exchange between two existing tracks; it was not warned. On pair-frame ranking the risk score (AUROC 0.612) was worse
than proximity alone (0.861) at a 0.19 % positive rate. Too few events for any conclusion; the synthetic evidence for
SwapRadar is not confirmed on real data.

**PreMortem — synthetic-to-real transfer FAILS.** Model trained only on synthetic data, threshold from synthetic
validation, applied unchanged. Pooled over 4 693 samples (491 positive, 66 failure events): **AUROC 0.432**, PR-AUC
0.097 (base rate 0.105); at the threshold precision 0.099, recall 0.332, F1 0.152; **Brier 0.144 vs 0.094** for a
constant predictor. 62 % of failure events were preceded by a warning (median 6 frames), but with near-random scores
this reflects how often it warns, not skill. Per-segment AUROC: 0.698, 0.309, 0.455, 0.518, 0.381 — the pooled result
is not an aggregation artefact. Non-ML baselines did better (SwapRadar risk 0.642, low detection confidence 0.581).
Conclusion: PreMortem's synthetic training does not transfer to real Waymo data with a YOLO detector; a real-data
model would need training on many real segments with a segment-level split (not done; not requested).

**LinkLens — exact.** 5 187 decisions explained; contributions equal the recorded cost to ≤ 1.1e-16 and recomputing
every stage reproduces 100 % of the tracker's decisions. 6.6 % of decisions would change if one cue were removed.

## A.6 Corrections to the single-segment study (Part B)
* "PreMortem's ranking signal transfers to real data" (AUROC 0.70 on the first segment) — **not confirmed**: across 5
  segments AUROC is 0.43, and the first segment was the best of the five.
* "SwapRadar's ranking carries over to real trajectories" — Part B showed this only with GT-derived detections; with
  YOLO on 5 segments there are too few identity exchanges to evaluate it.
* MotionGuard's benefit and LinkLens's exactness **are** confirmed.

# Part B — single-segment deep dive (first segment)

## 1. The data that was actually used (first segment)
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
event recall 0.887 of 160, median lead 7 frames, Brier 0.168 vs 0.215. On this segment the ranking signal appeared to
transfer — **this was not confirmed across 5 segments (Part A: AUROC 0.43)**. A Waymo-trained PreMortem needs several segments with a segment-level split.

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
A second demo renders segment `9265793588137545201_2981_960_3001_960` (residential street, vehicles and pedestrians)
with the same configuration (`--segments 9265793588137545201_2981_960_3001_960 --vis-dir-name
9265793588137545201_2981_960_3001_960_yolo --no-report-charts`). Tracks are labelled with their inference-time class and
persistent ID (e.g. `VEHICLE #17`) and a per-frame live-track counter is shown.
These images/videos contain Waymo imagery and are **not committed to git or attached to releases** (Waymo licence §2:
modified data may only be shared with registered users; see README → Demonstrations).

## 7. What this does and does not show
Shows: the full TRACKGUARD pipeline runs on real Waymo v2 data with a real detector; the loader, calibration
convention and pose handling are correct; MotionGuard clearly helps on a fast-moving real vehicle; LinkLens is exact;
(on this segment only) SwapRadar's and PreMortem's ranking
signals appeared to carry over — not confirmed in Part A.
Does not show: improvement of TRACKGUARD over a strong baseline on real data (one segment, differences within noise);
GhostTrack's value on real data; PreMortem calibration on real data; anything about other scenes, cameras or
detectors.
