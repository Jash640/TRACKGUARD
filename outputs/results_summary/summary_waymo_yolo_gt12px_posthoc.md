# TRACKGUARD evaluation — WAYMO data

*Data source: **WAYMO** · detections: yolo image detector · split: all segments · 1 sequences, 198 frames.*

> REAL Waymo Open Dataset data: 1 segment(s) — [WAYMO] 10203656353524179475_7625_000_7645_000: 198 frames @ 10.00 Hz (19.8 s), 71 labelled objects, camera FRONT 1920x1280.
> GT boxes shorter than 12 px are excluded (0 = all labels kept).
> With a single segment there is no train/test split on Waymo: tracker settings come from the synthetic experiments unchanged, and PreMortem is the SYNTHETIC-trained model applied to real data (cross-domain transfer test). Rare-event statistics rest on very few events.

> **POST-HOC SENSITIVITY RUN** — tracker settings {'high_score_threshold': 0.3, 'new_track_threshold': 0.4} were chosen after seeing results on this same data. Optimistic; not a fair test result.

## Detector quality (before tracking)

- precision 0.345, recall 0.355 at IoU 0.5 (3905 detections, 3792 GT boxes); median score TP 0.54 / FP 0.20
- recall by GT box height: 12-25px: 0.17 (n=1665), 25-50px: 0.46 (n=1216), 100-infpx: 0.47 (n=393), 50-100px: 0.61 (n=518)

## Tracking (all variants)

| variant | MOTA | IDF1 | HOTA | AssA | DetA | IDSW | IDSW_swap_type | Frag | FP | FN | MT | ML | IdentityContinuity | IDsPerGTObject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.118 | 0.239 | 0.206 | 0.347 | 0.125 | 12 | 1 | 31 | 158 | 3176 | 3 | 52 | 0.921 | 1.364 |
| bytetrack_3s_buffer | 0.118 | 0.240 | 0.207 | 0.348 | 0.125 | 14 | 2 | 34 | 161 | 3171 | 3 | 52 | 0.899 | 1.424 |
| baseline_plus_motionguard | 0.066 | 0.272 | 0.214 | 0.339 | 0.137 | 17 | 0 | 33 | 447 | 3077 | 3 | 48 | 0.941 | 1.410 |
| bytetrack_3s_buffer_plus_motionguard | 0.067 | 0.273 | 0.214 | 0.338 | 0.138 | 18 | 1 | 35 | 448 | 3071 | 3 | 48 | 0.941 | 1.436 |
| baseline_plus_ghosttrack | 0.109 | 0.238 | 0.206 | 0.343 | 0.125 | 16 | 3 | 38 | 195 | 3167 | 3 | 52 | 0.895 | 1.485 |
| ghosttrack_plus_motionguard | 0.065 | 0.281 | 0.219 | 0.341 | 0.144 | 18 | 2 | 39 | 486 | 3040 | 3 | 47 | 0.943 | 1.415 |
| trackguard_full | 0.068 | 0.273 | 0.211 | 0.327 | 0.139 | 18 | 2 | 39 | 457 | 3060 | 3 | 47 | 0.927 | 1.425 |

### Paired per-sequence IDF1 differences

- trackguard_full_vs_bytetrack_baseline: mean +0.0343 ± nan (improved 1/1, worse 0)
- trackguard_full_vs_bytetrack_3s_buffer_plus_motionguard: mean +0.0001 ± nan (improved 1/1, worse 0)

## GhostTrack — identity recovery by gap length

| variant | 1-2 | 3-5 | 6-10 | 11-20 | 21-30 | >30 | all | reconnection precision |
|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.93 (n=14) | 0.50 (n=4) | 0.57 (n=7) | 0.00 (n=1) | 0.00 (n=1) | 0.00 (n=4) | 0.61 (n=31) | 0.900 |
| bytetrack_3s_buffer | 0.87 (n=15) | 0.50 (n=6) | 0.57 (n=7) | 0.00 (n=1) | 0.00 (n=1) | 0.00 (n=4) | 0.59 (n=34) | 0.769 |
| baseline_plus_motionguard | 0.91 (n=11) | 0.57 (n=7) | 0.71 (n=7) | 0.00 (n=3) | 0.00 (n=2) | 0.00 (n=3) | 0.58 (n=33) | 1.000 |
| bytetrack_3s_buffer_plus_motionguard | 0.92 (n=12) | 0.50 (n=8) | 0.71 (n=7) | 0.00 (n=3) | 0.00 (n=3) | 0.00 (n=2) | 0.57 (n=35) | 0.769 |
| baseline_plus_ghosttrack | 0.88 (n=17) | 0.60 (n=5) | 0.43 (n=7) | 0.25 (n=4) | 0.00 (n=2) | 0.00 (n=3) | 0.58 (n=38) | 0.733 |
| ghosttrack_plus_motionguard | 1.00 (n=14) | 0.56 (n=9) | 0.50 (n=8) | 0.00 (n=3) | 0.00 (n=2) | 0.00 (n=3) | 0.59 (n=39) | 0.733 |
| trackguard_full | 0.88 (n=17) | 0.50 (n=8) | 0.71 (n=7) | 0.33 (n=3) | 0.00 (n=1) | 0.00 (n=3) | 0.64 (n=39) | 0.800 |

## SwapRadar (heuristic early warning)

- swap-type identity switches warned BEFORE they happened: 0.500 (of 2)
- all identity switches warned before: 0.111 (of 18)
- median lead time: 2.0 frames
- warning-episode precision: 0.091 (11 episodes)
- pair-frame AUROC / PR-AUC: 0.947 / 0.095 (proximity-only baseline 0.970 / 0.170; positive rate 0.0045)

## PreMortem (ML: gradient_boosting, trained on SYNTHETIC train split)

- samples 678, positives 131
- AUROC 0.691, PR-AUC 0.360 (positive rate 0.193)
- at threshold 0.218: precision 0.282, recall 0.748, F1 0.410
- Brier 0.1593 (constant-rate baseline 0.1559)
- failure events warned before they happened: 0.935 of 31 (by type {'track_loss': 0.9615384615384616, 'identity_switch': 0.8}), median lead 4.0 frames
- non-ML baselines (AUROC / PR-AUC): swapradar_risk_only 0.525 / 0.191, low_detection_confidence 0.760 / 0.480

## LinkLens

- decisions explained: 1183 ({'stage1_high': 982, 'stage3_tentative': 74, 'stage2_low': 101, 'ghost_reid': 26})
- max |sum of contributions - recorded cost|: 2.22e-16
- replay consistency (recomputed decision == tracker decision): 1.000
- decisions changed by removing at least one cue: 0.135; at identity-switch decisions: 0.500 (n=6)
- decisions with margin < 0.1: 0.010
- counterfactual flip rate per stage/cue: ghost_reid/motion 0.231, ghost_reid/size 0.000, stage1_high/detection_confidence 0.009, stage1_high/iou 0.108, stage1_high/motion 0.004, stage1_high/size 0.033, stage2_low/iou 0.079, stage2_low/motion 0.010, stage2_low/size 0.040, stage3_tentative/detection_confidence 0.027, stage3_tentative/iou 0.081, stage3_tentative/motion 0.027, stage3_tentative/size 0.149
