# TRACKGUARD — An Intelligent Self-Aware Object Tracking System for Autonomous Driving

**Team 5 · ESE ML use case: OBJECT TRACKING · Dataset: Waymo Open Dataset (Perception v2)**

> *Traditional object tracking assigns identities frame by frame. TRACKGUARD goes further by monitoring the
> reliability of those identities. It remembers objects through temporary disappearance, warns when identities may
> become confused, predicts possible tracking failures before they occur, and explains why tracking decisions were
> made.*

> **Data status — please read.** Two separate experiments are reported and never mixed:
> * **SYNTHETIC** (§14): 60 generated sequences with a proper train/val/test split — all development, tuning and
>   PreMortem training happened here.
> * **REAL WAYMO** (§14b, [`docs/real_waymo_results.md`](docs/real_waymo_results.md)): the full pipeline executed on
>   **five** real Waymo Open Dataset v2.0.1 validation segments (991 frames; four chosen content-blind with a fixed
>   seed) with a real YOLOv8m detector and one fixed configuration. Five segments are a validation, not a benchmark.

![TRACKGUARD demo frame (synthetic)](docs/figures/keyframe_swapradar_warning.png)
*Synthetic demo frame: tracks 27 and 29 (two pedestrians crossing) get a HIGH SwapRadar warning; the panel shows
PreMortem's failure probabilities and LinkLens's explanation of a contested association.*

---

## 🎥 Demonstrations

Every frame of every demo carries its data-source label (`SYNTHETIC DATA (not Waymo)` or `WAYMO OPEN DATASET`). Tracks
are labelled with the **class the tracker holds at inference time** (from the detector, never from ground truth) and
their **persistent tracker ID**, e.g. `VEHICLE #17`, `PEDESTRIAN #8`, `CYCLIST #4` ("VEHICLE" covers the detector's car,
truck, bus and motorcycle classes). A *LIVE TRACKS (this frame)* box counts the objects tracked in the current frame;
the side panel shows SwapRadar, PreMortem and LinkLens.

### Synthetic demonstrations

Rendered from the project's own synthetic driving world (no Waymo imagery), held-out **test** sequences, simulated
GT-derived detections (labelled as such in the video). 20 s, 200 frames, 10 fps, 1808×832, H.264. Full videos are
attached to the GitHub release
[**TRACKGUARD v1.0 — Demonstrations**](https://github.com/Jash640/TRACKGUARD/releases/tag/v1.0).

| Demo | Preview (4 s, camera view) | What it shows |
|---|---|---|
| **1. Synthetic Crosswalk** — [▶ full video (MP4, 3.4 MB)](https://github.com/Jash640/TRACKGUARD/releases/download/v1.0/TRACKGUARD_Synthetic_Crosswalk.mp4) | <img src="docs/media/preview_synthetic_crosswalk.gif" width="360" alt="Synthetic crosswalk preview"> | Ego vehicle slows, stops at a crosswalk and pulls away while pedestrians cross in both directions. Persistent IDs for vehicles and pedestrians (33 identities); **GhostTrack** ghosts with uncertainty ellipses and 46 identity recoveries after gaps of ≥ 3 frames; **SwapRadar** warnings as pedestrians cross (30 frames, 4 HIGH); **PreMortem** risk tags; **LinkLens** explanations. No turning in this sequence. |
| **2. Synthetic Turning** — [▶ full video (MP4, 3.6 MB)](https://github.com/Jash640/TRACKGUARD/releases/download/v1.0/TRACKGUARD_Synthetic_Turning.mp4) | <img src="docs/media/preview_synthetic_turning.gif" width="360" alt="Synthetic turning preview"> | Ego vehicle drives through a curve (up to 8 °/s for ~7 s): **MotionGuard** ego-motion compensation (ego speed, yaw rate and mean correction in the panel); vehicles, pedestrians and cyclists (55 identities); **GhostTrack** recoveries (51 after gaps of ≥ 3 frames); **SwapRadar** warnings (48 frames, 7 HIGH); **PreMortem** risk tags; **LinkLens** explanations. |

PreMortem in these videos is the synthetic-trained model on unseen synthetic test sequences.

### Real-world evaluation — Waymo

Two demonstrations were rendered from the real five-segment Waymo evaluation (YOLOv8m detections, FRONT camera, the
identical TRACKGUARD configuration):

| Demo | Segment (Waymo v2.0.1 validation) | Content |
|---|---|---|
| Real Waymo demo 1 | `10203656353524179475_7625_000_7645_000` | fast arterial road with a construction zone; ghosts, swap warning, recoveries |
| Real Waymo demo 2 | `9265793588137545201_2981_960_3001_960` | residential street with vehicles and pedestrians; ghosts, a HIGH swap warning, a 12-frame identity recovery |

> Real Waymo demonstrations were generated locally for evaluation and presentation. The repository does not
> redistribute Waymo imagery or derived video artifacts. The source data is obtained directly from the
> [Waymo Open Dataset](https://waymo.com/open) under its applicable terms.

Why: the [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms) allows only *small
extracts for illustration in research publications* (§2a) and distribution of modified data *only to people who have
registered and accepted the terms* (§2b). A rendered 20-second camera sequence is a modification of the dataset, and a
GitHub repository or release cannot restrict access to registered users, so these videos are not uploaded here.
Anyone with Waymo access can regenerate them exactly:

```bash
python scripts/visualize.py --source waymo --detector yolo --segments 10203656353524179475_7625_000_7645_000
python scripts/visualize.py --source waymo --detector yolo --segments 9265793588137545201_2981_960_3001_960 \
    --vis-dir-name 9265793588137545201_2981_960_3001_960_yolo --no-report-charts
```

**Attribution.** This software and its real-data results were made using the Waymo Open Dataset, provided by Waymo
LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at
[waymo.com/open/terms](https://waymo.com/open/terms), and your access and use of such work are governed by the terms
and conditions therein.

---

## Contents
[Demonstrations](#-demonstrations) · 1. [Motivation](#1-motivation) · 2. [Problem statement](#2-problem-statement) · 3. [Dataset](#3-dataset) ·
4. [Baseline tracker](#4-baseline-tracker) · 5. [GhostTrack](#5-ghosttrack--identity-through-disappearance) ·
6. [SwapRadar](#6-swapradar--detecting-possible-id-mix-ups) · 7. [PreMortem](#7-premortem--predicting-tracking-failure) ·
8. [LinkLens](#8-linklens--explaining-tracking-decisions) · 9. [MotionGuard](#9-motionguard-supporting-technology) ·
10. [Architecture](#10-architecture) · 11. [Data flow](#11-data-flow) · 12. [Training methodology](#12-training-methodology) ·
13. [Evaluation methodology](#13-evaluation-methodology) · 14. [Results](#14-results-synthetic-data) ·
15. [Limitations](#15-limitations) · 16. [Installation](#16-installation) · 17. [Usage](#17-usage) ·
18. [Reproducibility](#18-reproducibility)

---

## 1. Motivation
A self-driving car must know not only *what* is around it but *which* object is which over time: the pedestrian who
stepped behind a parked van is the same person who will step out of it a second later. Detection alone answers
"what is visible in this frame?"; **tracking** answers "which detection is the same object as before?". Trackers
fail in characteristic ways — they lose objects during occlusion, they swap identities when objects cross, and they
give no warning or explanation when this happens. TRACKGUARD is a tracker that is *aware of its own reliability*.

## 2. Problem statement
Given a sequence of camera frames from a driving segment, the ego vehicle's pose, and per-frame object detections,
assign a persistent identity to every object (multi-object tracking, MOT) and additionally:
1. keep identities through short disappearances (**GhostTrack**),
2. warn **before** two identities are likely to be confused (**SwapRadar**),
3. predict, with a trained model, that a track is likely to fail in the next second (**PreMortem**),
4. explain each association decision with the cues the tracker actually used (**LinkLens**),
using ego-motion compensation (**MotionGuard**) as supporting technology. Ground truth is never used at inference.

## 3. Dataset
| Source | Status | Used for |
|---|---|---|
| **Waymo Open Dataset, Perception v2.0.1 (Parquet)** | 5 validation segments, 991 frames, FRONT camera (IDs and selection rule: §14b, `configs/waymo_segments_5seg.txt`); schema, frame rate and joins verified from the files | real-data validation (§14b) |
| **Synthetic** (this repo) | 60 sequences × 200 frames @ 10 Hz (20 s each), 1920×1280 FRONT camera | all development, training, and every reported number |
| **Sample** video | course clip (phone footage *of* a Waymo car, not an onboard camera) | smoke test of the YOLO image path only; no labels → no metrics |

*Waymo v2* stores each component as a Parquet table per segment. TRACKGUARD needs `camera_box` (2D boxes + object
IDs → ground truth / GT-derived detections), `camera_calibration` (intrinsics/extrinsics), `vehicle_pose` (ego pose →
MotionGuard) and optionally `camera_image` (JPEG → YOLO detector, demo video). Column names were taken from the
official component definitions (`waymo_open_dataset/v2/perception/*.py`) and **confirmed on the real files**;
`scripts/prepare_waymo.py --inspect` prints the schema and the loader raises a clear error if it differs. Both the
bucket layout (`<split>/<component>/<segment>.parquet`) and the per-segment layout
(`<split>/<segment>/<component>/<segment>.parquet`) are accepted. Frame rate and frame count are **measured
from the timestamps**, not assumed. The v1 TFRecord format is not supported (it needs TensorFlow, unavailable for
Apple-Silicon macOS).

*Synthetic world.* A road with optional curves; an ego vehicle (cruising, stopping at a crosswalk, or turning) with
a Waymo-convention forward camera (x forward, y left, z up; f = 2050 px); parked cars, lead/oncoming vehicles,
cyclists, pedestrians on sidewalks (some walking side-by-side) and pedestrians crossing in both directions.
Occlusion is computed by painting boxes nearest-first; an object is labelled when ≥ 30 % visible. Scenarios
(`urban_drive`, `crosswalk`, `turning`) cycle with the seed.

## 4. Baseline tracker
| Component | Choice | Why |
|---|---|---|
| **Detector** (supporting component, not our contribution) | *Simulated detector*: noisy boxes derived from GT geometry (miss probability rises with occlusion and small size; correlated misses; confidence falls with occlusion; localisation noise; clutter false positives). *Optional*: pretrained **YOLOv8n** (Ultralytics) on camera images. | No Waymo images were available; the simulated sensor follows the MOT-Challenge "public detections" protocol so the **tracker** can be studied under controlled detection quality. It never passes identities to the tracker. |
| **Tracker** | **ByteTrack** (Zhang et al., ECCV 2022) | Strong, simple, appearance-free (no re-ID network → runs on CPU), uses low-confidence detections to keep occluded objects. |
| **Motion model** | Constant-velocity Kalman filter on (cx, cy, aspect, height), noise ∝ box height | Exactly ByteTrack/DeepSORT's filter. |
| **Association** | Stage 1: confirmed + lost tracks vs high-score detections (1 − IoU, fused with score, Hungarian); stage 2: remaining confirmed tracks vs low-score detections; stage 3: tentative tracks; new tracks from confident leftovers; lost tracks deleted after 1 s | ByteTrack reference algorithm and defaults. |

The baseline is the same code with all TRACKGUARD features switched off (`configs/experiment.yaml →
bytetrack_baseline`). A **stronger baseline** (`bytetrack_3s_buffer_plus_motionguard`: same 3 s memory as GhostTrack,
plus MotionGuard) is also reported, so improvements are not measured against a strawman.

*Limitations of the baseline:* no appearance model, so objects of equal size at the same place are indistinguishable;
IoU fails when an object moves more than its own width between frames or after long gaps.

## 5. GhostTrack — identity through disappearance
**Mechanism** (`src/trackguard/ghosttrack/`):
1. A confirmed track that receives no detection becomes a **ghost**: its ID, Kalman state and covariance are kept.
2. Each frame the ghost is **predicted** with the Kalman motion model after **MotionGuard** compensation; the
   covariance grows, so the region where the object may reappear widens (drawn as the 95 % ellipse in the demo).
3. Ghosts first compete in ByteTrack's tight IoU stage (reliable for short gaps). Detections still unclaimed after
   the visible tracks have been served go to a dedicated **uncertainty-gated re-identification** stage: cost =
   0.7·(Mahalanobis² / χ²₀.₉₉,₄) + 0.3·size inconsistency, hard-gated at χ²₀.₉₉ with 4 dof, accepted if ≤ 0.3.
   Low-score detections are allowed (a re-emerging object is often still partly occluded).
4. On a match the ghost is **recovered with its original ID**; otherwise it expires after 3 s or when its prediction
   leaves the image. Every ghost episode is logged (`recovered` / `expired` / `left_view`).

Measured: identity recovery rate by gap length and reconnection precision (correct object?), see §14.

![GhostTrack](docs/figures/keyframe_ghost_recovered.png)
*Track 3 is reconnected after 23 frames by the re-identification stage; LinkLens shows the motion and size cues.*

## 6. SwapRadar — detecting possible ID mix-ups
**A transparent heuristic, not a learned model** (`src/trackguard/swapradar/`). Every frame, for every pair of
same-class live tracks (the class gate makes cross-class swaps impossible) within 3 box heights:
* **predicted overlap** — max IoU over the next 10 frames between the two Kalman-predicted boxes, each enlarged by
  its 1-σ position uncertainty (also gives the time to closest approach);
* **association ambiguity** — from this frame's real cost matrix, exp(−(cost_other − cost_own)/0.1): how nearly the
  tracker gave one track's detection to the other;
* **size similarity** — equal-sized objects cannot be separated by the IoU/size cues.

`risk = max(overlap, ambiguity) × (0.5 + 0.5·size_similarity)`; ≥ 0.5 → MEDIUM, ≥ 0.7 → HIGH warning, with a
plain-language reason. Because overlap is *predicted*, warnings can precede the meeting of the objects.
Evaluation credits a warning **only if it is issued strictly before** an identity switch between that exact pair
(within 20 frames); warnings at or after the switch do not count.

## 7. PreMortem — predicting tracking failure
**A trained ML model** (`src/trackguard/premortem/`):
* **Target:** for a confirmed track T correctly following GT object g at frame t, will a failure start within the
  next **10 frames (1 s)**? Failure = *identity switch* (g taken by another track, or T drifts to another object) or
  *track loss* (g visible ≥ 3 consecutive frames but not followed by T).
* **Inputs:** 28 tracker-internal features — track age and hit ratio, recent ghost frames, detection confidence and
  its drop, association cost/stage, NIS (Mahalanobis² innovation), association margin, candidate count, position
  uncertainty, box size/aspect/size change, image speed, border distance, crowding (neighbours, nearest distance,
  nearby ghosts), max SwapRadar risk, MotionGuard correction, ego speed/yaw rate, scene density. Full list with
  definitions: `FEATURE_DESCRIPTIONS` in `feature_builder.py`.
* **Model:** logistic regression vs gradient-boosted trees, fitted on the train split; the one with the higher
  **validation** PR-AUC is kept (gradient boosting won: 0.435 vs 0.399), threshold = max-F1 on validation.
* **Output:** "Track 29 — elevated failure probability 0.76".
* **Leakage control:** GT appears only in `failure_labels.py`; the feature builder never imports GT/evaluation code
  (checked by an AST test); inference is bit-identical when the GT is deleted (test); online scores equal offline
  training features (test); splits are by **sequence**.

## 8. LinkLens — explaining tracking decisions
`src/trackguard/linklens/`. Each association stage stores an `AssociationRecord` (cue matrices, weights, gates,
detection scores, final cost, threshold, decisions). LinkLens reads **only** that record:
* **decomposition** — `cost = Σ_c (w_c/Σw)·cue_c + (1 − base)·(1 − score)`; only cues with non-zero weight are shown;
  the terms add up to the recorded cost exactly (max error 1.1e-16 over 19 523 decisions);
* gates satisfied (same class, motion gate), **runner-up** track and margin (and, when the runner-up had a lower cost,
  that the Hungarian assignment gave it another detection);
* **local counterfactuals** — remove one cue (or the confidence fusion), recompute the stage's cost with the
  tracker's own `combine_cues` and re-run the same thresholded Hungarian assignment → *same decision / would go to
  Track k / would stay unmatched*. Removing the only active cue is reported as not applicable.

In the ByteTrack baseline the only cue is IoU, and LinkLens says exactly that. The full configuration uses
IoU 0.6 / motion 0.25 / size 0.15.

![LinkLens](docs/figures/keyframe_linklens_explanation.png)

## 9. MotionGuard (supporting technology)
`src/trackguard/tracking/ego_motion.py`. The camera moves with the car, so parked cars "move" in the image and turns
sweep the whole scene sideways. Between frames, MotionGuard takes the relative ego pose from Waymo's
`world_from_vehicle` transforms, lifts each track's **footpoint** (bottom-centre) onto the ground plane through the
camera ray, moves that 3D point with the ego motion, projects it back, and scales the box by the depth ratio. The
Kalman state (position, size, velocity, covariance) is warped accordingly — like BoT-SORT's camera-motion
compensation, but computed from the pose instead of image features. Above the horizon it falls back to rotation-only
compensation. Unit tests show sub-pixel agreement with the true projection of static ground points.

![MotionGuard](docs/figures/motionguard_prediction_iou.png)

## 10. Architecture
```
src/trackguard/
  data/           frame.py (SensorFrame = INPUT, CameraCalibration, SequenceData), annotations.py (GroundTruthFrame),
                  synthetic.py, waymo_loader.py (v2 Parquet), video.py (SAMPLE videos)
  detection/      detector.py (Detections: boxes/scores/classes, no IDs), simulated.py, yolo.py
  tracking/       tracker.py (ByteTrack + hooks), track.py, motion_model.py (Kalman), association.py (cues/cost/
                  Hungarian), ego_motion.py (MotionGuard)
  ghosttrack/     ghost_manager.py, reidentification.py, uncertainty.py
  swapradar/      pair_analysis.py, swap_detector.py
  premortem/      feature_builder.py (no GT), failure_labels.py (GT, training only), failure_model.py
  linklens/       decision_explainer.py, counterfactual.py
  evaluation/     ground_truth.py (CLEAR-MOT matching), metrics.py, failure_analysis.py
  visualization/  overlays.py, renderer.py, dashboard.py
  pipeline.py     run_inference (no GT parameter) / compute_detections
  experiment.py   configs, splits, cached detections, variants
scripts/  prepare_waymo.py · run_tracking.py · train_premortem.py · evaluate.py · visualize.py
configs/  dataset.yaml · tracker.yaml · experiment.yaml
```
Details and diagrams: [`docs/architecture.md`](docs/architecture.md).

## 11. Data flow
```
SequenceData ──inputs (SensorFrame: pose, image)──► Detector ──Detections (no IDs)──┐
     │                                                                              ▼
     │                        run_inference  ── TrackGuardTracker (MotionGuard, ByteTrack stages, GhostTrack)
     │                                         ├─► SwapRadar.assess(FrameOutput)
     │                                         └─► PreMortemPredictor.step(FrameOutput, pairs)
     │                                                 │  InferenceResult (tracks, snapshots, records, warnings)
     └──ground_truth (GroundTruthFrame)──► evaluation ◄┘  (matching, metrics, labels, LinkLens stats)
```
Ground truth flows only into `evaluation/` and `premortem/failure_labels.py`, and into the simulated detector,
which is a documented sensor model that outputs no identities.

## 12. Training methodology
* 60 synthetic sequences (seeds 1000–1059): **train 0–35, validation 36–47, test 48–59** (by sequence).
* Tracker hyper-parameters (GhostTrack threshold etc.) were chosen on train/val only; the decisions and the
  alternatives tried are logged in [`docs/methodology.md`](docs/methodology.md).
* PreMortem: features from the full tracker's own output on each split → labels from GT matching → fit on train,
  select model/threshold on val, report on test. 57 340 / 19 344 / 18 555 samples (15.5 / 17.3 / 14.0 % positive).
* Seeds: generator seeds are fixed; detector RNG = f(config seed, sequence name); models use `random_state=0`.

## 13. Evaluation methodology
CLEAR-MOT matching at IoU ≥ 0.5 (previous correspondences kept, Hungarian for the rest), then:
| Metric | Meaning |
|---|---|
| **MOTA** | 1 − (FN + FP + IDSW)/GT — overall accuracy (dominated by detection) |
| **IDF1** | how long the *same* ID follows the same object (global one-to-one trajectory assignment) |
| **HOTA / DetA / AssA** | balanced detection × association accuracy, averaged over IoU 0.05–0.95; **AssA = association accuracy** |
| **IDSW** (+ swap-type) | identity switches; *swap-type* = the new ID had been following a different object |
| **Frag**, MT/PT/ML | trajectory interruptions; mostly tracked/partly/mostly lost |
| **Identity continuity**, IDs per object | share of a GT object's frames carrying its main ID; number of IDs it received |
| **Identity recovery rate by gap** | after a disappearance of k frames, did the object come back with the same ID? |
| **Reconnection precision** | of the ghost recoveries the tracker made, how many were the right object |
| **SwapRadar** | recall of identity switches warned *before* they happened, lead time, warning-episode precision, pair-frame AUROC/PR-AUC vs a proximity-only baseline |
| **PreMortem** | AUROC, PR-AUC, precision/recall/F1 at the validation threshold, Brier score + calibration, event recall and lead time, non-ML baselines |
| **LinkLens** | decomposition fidelity, replay consistency, counterfactual flip rate per cue, fragile-decision rate overall vs at identity switches |

MOTA/IDF1/IDSW/Frag/MT/ML are verified against `py-motmetrics` in the test suite.

## 14. Results (SYNTHETIC data)
**All results below are on the 12 held-out synthetic test sequences (2 400 frames) with simulated GT-derived
detections. They are not Waymo results.** Full tables: [`outputs/results_summary/summary_synthetic.md`](outputs/results_summary/summary_synthetic.md).

| variant | MOTA | IDF1 | HOTA | AssA | IDSW | IDs / object |
|---|---|---|---|---|---|---|
| ByteTrack (default, 1 s buffer) | 0.595 | 0.675 | 0.553 | 0.572 | 182 | 1.40 |
| ByteTrack + 3 s buffer | 0.601 | 0.713 | 0.576 | 0.616 | 152 | 1.34 |
| ByteTrack + MotionGuard | 0.605 | 0.689 | 0.565 | 0.584 | 157 | 1.35 |
| ByteTrack + 3 s buffer + MotionGuard (strong baseline) | 0.613 | 0.735 | 0.592 | 0.636 | 106 | 1.23 |
| ByteTrack + GhostTrack | 0.610 | 0.716 | 0.579 | 0.613 | 147 | 1.32 |
| GhostTrack + MotionGuard | 0.624 | **0.743** | **0.597** | **0.637** | **102** | **1.22** |
| **TRACKGUARD full** (+ multi-cue association) | **0.625** | 0.741 | **0.597** | 0.635 | 104 | **1.22** |

* Per-sequence IDF1, TRACKGUARD vs default ByteTrack: **+0.067 ± 0.048, better on 12/12 sequences**; vs the strong
  baseline: **+0.006 ± 0.009, better on 11/12** — a small but consistent gain.
* **MotionGuard** is the largest single contributor to identity quality (fewer swap-type switches: 23 → 14 when added
  to ByteTrack); the prediction-IoU plot above shows its effect during a turn.
* **Multi-cue association** (IoU + motion + size) gives no measurable tracking gain over IoU-only here; its value is
  that LinkLens can show richer, decisive cues.

![Ablation](docs/figures/ablation.png)

**GhostTrack** — identity recovered after a disappearance of … frames:

| variant | 1–2 | 3–5 | 6–10 | 11–20 | 21–30 | > 30 | reconnection precision |
|---|---|---|---|---|---|---|---|
| ByteTrack default | 0.99 | 0.96 | 0.80 | 0.00 | 0.00 | 0.00 | 0.976 |
| strong baseline | 1.00 | 0.99 | 0.90 | 0.76 | 0.67 | 0.00 | 0.983 |
| TRACKGUARD full | 1.00 | 0.99 | 0.91 | **0.79** | **0.71** | 0.05 | 0.966 |

Most of the long-gap gain over default ByteTrack comes from longer memory plus MotionGuard-compensated prediction;
the uncertainty-gated re-identification stage adds a little on top, at a slightly lower reconnection precision.

![Gap recovery](docs/figures/ghosttrack_gap_recovery.png)

**SwapRadar** (heuristic): **58 % of swap-type identity switches (14/24) were warned before they happened**, median
lead time **6 frames (0.6 s)**; over *all* switches 16 % (most switches are fragmentations where the new ID did not
exist yet, so no pair warning is possible). Pair-frame AUROC **0.853** vs 0.724 for proximity alone (PR-AUC 0.096 vs
0.048 at a 0.5 % positive rate). Warning-episode precision is low (**11 %**): most warnings are not followed by a
switch — SwapRadar is a sensitive early-warning signal, not a confirmation. *On real Waymo data SwapRadar could not be evaluated (only 1 identity exchange in 5 segments) — §14b.*

**PreMortem** (gradient boosting): AUROC **0.709**, PR-AUC **0.383** (positive rate 0.140); at the validation threshold
precision 0.376 / recall 0.402; Brier 0.106 vs 0.121 for a constant predictor; **64 % of failure events warned
before they happened** (median lead 8 frames). Non-ML baselines: low detection confidence AUROC 0.642, SwapRadar
risk alone 0.530. Failures are dominated by track loss (492 events) over identity switches (41); the most important
feature is box height (far, small objects are lost more often — partly a property of the simulated detector). *This synthetic result did not transfer to real Waymo data (pooled AUROC 0.43) — §14b.*

![Lead times](docs/figures/lead_times.png)
![Calibration](docs/figures/premortem_calibration.png)

**LinkLens:** 19 523 decisions explained; decomposition error ≤ 1.1e-16; recomputing every stage from the stored cues
reproduces 100 % of the tracker's decisions. Only **3.7 %** of decisions would change if one cue were removed, but
**57 %** of the decisions at identity switches would (n = 28) — fragile decisions flagged by LinkLens are where
identity errors concentrate.

## 14b. Results on REAL Waymo data (five segments)
Full report: [`docs/real_waymo_results.md`](docs/real_waymo_results.md) (selection protocol, per-segment tables,
single-segment deep dive). Five v2.0.1 validation segments, 991 frames, FRONT camera, YOLOv8m, GT boxes ≥ 12 px, one
fixed configuration (unchanged from the synthetic study; nothing tuned on Waymo). Four segments were drawn from the
official listing with seed 20261008 (`scripts/select_waymo_segments.py`) without looking at their content.

| pooled over 5 segments | MOTA | IDF1 | HOTA | IDSW |
|---|---|---|---|---|
| ByteTrack | 0.275 | 0.419 | 0.378 | 33 |
| ByteTrack + MotionGuard | 0.296 | 0.457 | 0.400 | 17 |
| strong baseline (ByteTrack 3 s + MotionGuard) | 0.299 | 0.456 | 0.396 | 17 |
| TRACKGUARD full | 0.297 | 0.461 | 0.400 | 20 |

* **Detection dominates:** detector recall 0.26–0.86 per segment (pooled precision 0.571, recall 0.497).
* **MotionGuard** is the one consistent real-data effect: MOTA and IDF1 improve on **5/5** segments vs ByteTrack.
* **TRACKGUARD vs ByteTrack:** MOTA and IDF1 better on 4/5 segments (worse on 1) — essentially the MotionGuard gain.
* **TRACKGUARD vs the strong MotionGuard baseline: no improvement** (MOTA better 2 / worse 3; IDF1 better 3 / worse 2;
  ID switches better 2 / worse 3).
* **GhostTrack:** recovery 0.71 vs 0.70; 29 correct vs 6 wrong reconnections; harmful without MotionGuard.
* **SwapRadar: not evaluable** — only 1 identity exchange occurred in 991 frames.
* **PreMortem (synthetic-to-real transfer): fails** — pooled AUROC 0.43 (per segment 0.31–0.70), Brier worse than a
  constant predictor. The 0.70 seen on the first segment did not generalise.
* **LinkLens:** exact (error ≤ 1.1e-16, 100 % replay consistency over 5 187 decisions).

Real-data videos/frames are produced locally (`outputs/videos`, `outputs/visualizations/waymo_*`) and are not
committed because the Waymo licence does not allow redistributing its imagery.

## 15. Limitations
* **Real Waymo validation covers five 20 s segments** (FRONT camera only): differences between TRACKGUARD and the
  strong baseline are within segment-to-segment noise; too few identity exchanges to evaluate SwapRadar; PreMortem,
  trained on synthetic data only, does not transfer (no Waymo-trained model was built). The synthetic world (box-shaped objects, flat
  ground, rectangle occlusion, a parametric detector) is far simpler than reality.
* All synthetic experiments and the real-data control use GT-derived detections; the real YOLOv8m run shows that
  detection, not association, dominates real-data accuracy. PreMortem must be **retrained** for a new detector/dataset (its feature importances reflect the synthetic
  detector).
* No appearance model: same-size objects that overlap remain hard (SwapRadar warns, it does not resolve).
* SwapRadar is a hand-designed heuristic with low episode precision; its weights were not learned.
* MotionGuard assumes flat ground, objects standing on it and no lens distortion; rolling shutter is ignored.
* LinkLens counterfactuals are local (one stage, one frame); they do not replay the rest of the sequence.
* Small test set for rare events (24 swap-type switches, 41 identity-switch failures in test) → wide uncertainty.
* MotionGuard ignores lens distortion (real FRONT k2 = −0.34) and road slope; far objects get rotation-only
  compensation. ByteTrack thresholds were not re-calibrated for YOLOv8 scores (a post-hoc check did not help).

## 16. Installation
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
# optional real-image detector
pip install ultralytics
```
Tested with Python 3.11.17 on macOS (Apple M5, CPU).

## 17. Usage
```bash
pytest                                   # 60 tests
python scripts/train_premortem.py        # run tracker on train/val/test, train + evaluate PreMortem
python scripts/evaluate.py               # all variants + feature evaluation on the test split
python scripts/visualize.py              # demo videos, key frames, charts -> outputs/
python scripts/run_tracking.py --index 48            # one sequence -> MOT txt + events json

# Real Waymo data (files under data/waymo/ or $WAYMO_DATA_ROOT — see data/README.md)
python scripts/prepare_waymo.py --inspect --check              # verify schema/frame rate; never downloads
python scripts/evaluate.py  --source waymo --detector yolo --segments @configs/waymo_segments_5seg.txt \
                            --tag waymo_5seg_yolo_gt12px        # main real run (5 segments)
python scripts/evaluate.py  --source waymo --detector yolo \
                            --segments 10203656353524179475_7625_000_7645_000   # single-segment run
python scripts/evaluate.py  --source waymo --detector simulated  # GT-derived control
python scripts/evaluate.py  --source waymo --detector yolo --gt-min-height 0   # all labels
python scripts/visualize.py --source waymo --detector yolo     # real video + key frames (local only)

# Any driving video (SAMPLE, no metrics)
TRACKGUARD_SAMPLE_VIDEO=/path/clip.mp4 python scripts/run_tracking.py --source sample
```
Outputs: `outputs/metrics/` (JSON + Markdown), `outputs/videos/`, `outputs/visualizations/` (+ `index.html`),
`outputs/tracks/`, `outputs/models/`.

## 18. Reproducibility
Everything is deterministic given the configs: `train_premortem.py → evaluate.py → visualize.py` regenerates every
number and figure in this README (≈ 3 minutes on a laptop CPU). The exact results are committed in
`outputs/results_summary/`. Configuration lives in `configs/`; the data source is printed in every output.

---
Further reading: [`docs/architecture.md`](docs/architecture.md) · [`docs/methodology.md`](docs/methodology.md) ·
[`docs/viva_notes.md`](docs/viva_notes.md) · [`data/README.md`](data/README.md)
