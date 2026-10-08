# Methodology

## 1. Data
* **Synthetic** sequences are generated deterministically from a seed (`base_seed + index`); 60 × 200 frames at
  10 Hz. Scenario cycles with the seed: `urban_drive`, `crosswalk`, `turning`.
* **Split by sequence:** train 0–35, val 36–47, test 48–59. Frames of one sequence never appear in two splits.
* **Waymo v2:** not available during development; real-data validation was added later on 5 validation segments
  with the configuration frozen from the synthetic study (§6 and `docs/real_waymo_results.md`).

## 2. Detections
Simulated detector (GT-derived sensor model): detection probability
`0.95 · sigmoid((visibility − 0.35)/0.07) · clip((height − 12)/20, 0, 1)`, ×0.6 if missed in the previous frame;
score `0.25 + 0.65·visibility + N(0, 0.07)`; centre noise 3 % of box size, size noise 5 % (log-normal);
Poisson(0.4) clutter boxes per frame with scores U(0.1, 0.55). Output is shuffled and has no IDs.
Measured detector recall at IoU 0.5 on 9 sequences: 0.715.

## 3. Development log (what was tried, on train/val only)
Honest record of the decisions that shaped the final configuration.

1. **Detector midpoint.** First version used visibility midpoint 0.45; FN were dominated by objects 30–60 % visible
   that were almost never detected, hiding tracker differences. Changed to 0.35 (a sensor-model setting, decided
   before any feature tuning).
2. **GhostTrack v1** (ghosts only in a dedicated Mahalanobis stage, threshold 0.85) raised MOTA but **increased**
   swap-type identity switches (72 → 266 with MotionGuard). Diagnosis with GT on train: 93 % of reconnections were
   correct; wrong ones had median Mahalanobis² 7.4 vs 1.2 and were *unambiguous* (a different object appearing inside
   a wide gate).
3. **Stronger baseline added.** ByteTrack with a 3 s buffer + MotionGuard outperformed GhostTrack v1 (IDF1 0.714 vs
   0.700 on train/val), so it was added to all reports.
4. **GhostTrack v2** (final): ghosts also compete in the tight IoU stage first; re-identification only for leftovers.
   Threshold sweep on train/val: 0.2 / 0.3 / 0.5 → IDF1 0.721 / 0.722 / 0.720, IDSW 469 / 477 / 506; 0.3 chosen.
   Earlier, on the v1 design (threshold 0.35–0.5), we also tried: no low-score detections for ghosts (IDF1 −0.010),
   2 s lifetime (−0.010), gate 0.95 (no change), process-noise ×2 (IDF1 +0.002 but more swap-type switches);
   none was adopted.
5. **SwapRadar** formula and thresholds were fixed by design (not tuned); train/val AUROC 0.857.
6. **Association cue weights** (0.6/0.25/0.15) were set by design; they gave no measurable gain over IoU-only.

## 4. PreMortem
* Samples: (confirmed track, frame) where the track matches a GT object; windows running past the sequence end are
  dropped. Label = identity switch or track loss (≥ 3 visible-but-unfollowed frames) starting within 10 frames.
* Candidates: standardised logistic regression (class-balanced) and HistGradientBoosting (300 iterations, lr 0.05,
  31 leaves, min 40 samples/leaf, L2 1.0). Selection by validation PR-AUC; threshold = max F1 on validation.
* Reported on test only. Permutation importance (drop in PR-AUC) computed on validation.

## 5. Evaluation protocol
* Matching: CLEAR-MOT at IoU 0.5; metrics aggregated by summing counts over sequences.
* Identity switch types: *swap-type* if the new track ID had previously followed another GT object.
* SwapRadar: pair-frame label = an identity switch between exactly that pair within the next 20 frames; event recall
  counts warnings in [t − 20, t − 1]; episodes = runs of warning frames (gaps ≤ 2) and are correct if a switch on the
  pair follows within 20 frames of the episode.
* PreMortem: event = distinct (sequence, track, failure frame); warned if any sample of that track in the 10 frames
  before had p ≥ threshold. Lead time is therefore capped at 10 frames.
* LinkLens: replay = recompute each stage from the stored cues and compare to the tracker's decisions.

## 6. Real Waymo validation (see real_waymo_results.md)
Five-segment study: segments 2–5 drawn content-blind from the official v2.0.1 validation listing
(`configs/waymo_v2_0_1_validation_listing.txt`) by `scripts/select_waymo_segments.py` with seed 20261008; fixed list in
`configs/waymo_segments_5seg.txt`; same configuration for all segments; results tagged `waymo_5seg_yolo_gt12px`.
Pooled metrics sum raw counts before computing ratios; per-segment mean ± std reported separately.

Single-segment study (first segment):
Protocol fixed before running: tracker config unchanged from synthetic; YOLOv8m chosen a priori; GT ≥ 12 px plus an
all-labels run; synthetic-trained PreMortem applied as a transfer test; GT-derived detections as a control; one
post-hoc threshold sensitivity run, labelled as such.

## 7. Steps for additional Waymo segments
1. Place files as described in `data/README.md`; run `prepare_waymo.py --inspect --check`.
2. Choose detections: `detector.type: yolo` (needs `camera_image`) or `simulated` (GT-derived, must be labelled so).
3. Run `evaluate.py --source waymo`. To train PreMortem on Waymo, several segments are needed; split by segment.
4. Check `ground_z_in_vehicle_frame` for MotionGuard (vehicle-frame origin height).
