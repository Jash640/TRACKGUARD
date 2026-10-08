# TRACKGUARD evaluation — WAYMO data

*Data source: **WAYMO** · detections: yolo image detector · split: all segments · 5 sequences, 991 frames.*

> REAL Waymo Open Dataset data: 5 segment(s) — [WAYMO] 10203656353524179475_7625_000_7645_000: 198 frames @ 10.00 Hz (19.8 s), 71 labelled objects, camera FRONT 1920x1280; [WAYMO] 9265793588137545201_2981_960_3001_960: 198 frames @ 10.00 Hz (19.8 s), 28 labelled objects, camera FRONT 1920x1280; [WAYMO] 12374656037744638388_1412_711_1432_711: 199 frames @ 9.99 Hz (19.9 s), 40 labelled objects, camera FRONT 1920x1280; [WAYMO] 13941626351027979229_3363_930_3383_930: 199 frames @ 10.00 Hz (19.9 s), 24 labelled objects, camera FRONT 1920x1280; [WAYMO] 11387395026864348975_3820_000_3840_000: 197 frames @ 10.00 Hz (19.7 s), 42 labelled objects, camera FRONT 1920x1280.
> GT boxes shorter than 12 px are excluded (0 = all labels kept).
> No parameter was tuned on Waymo: tracker settings come from the synthetic experiments unchanged, and PreMortem is the SYNTHETIC-trained model with its synthetic-validation threshold applied to real data (synthetic-to-real transfer test; not trained on Waymo).

## Detector quality (before tracking)

- precision 0.571, recall 0.497 at IoU 0.5 (13419 detections, 15424 GT boxes); median score TP 0.66 / FP 0.19
- recall by GT box height: 12-25px: 0.18 (n=4760), 25-50px: 0.46 (n=5275), 100-infpx: 0.89 (n=2489), 50-100px: 0.75 (n=2900)

## Per-segment results

Variants: bytetrack = `bytetrack_baseline`, baseline+MG = `baseline_plus_motionguard`, strong = `bytetrack_3s_buffer_plus_motionguard`, full = `trackguard_full`.

| segment | det P | det R | bytetrack MOTA | bytetrack IDF1 | bytetrack IDSW | baseline+MG MOTA | baseline+MG IDF1 | baseline+MG IDSW | strong MOTA | strong IDF1 | strong IDSW | full MOTA | full IDF1 | full IDSW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10203656353524179475_7625_000_7645_000 | 0.345 | 0.355 | 0.104 | 0.216 | 12 | 0.107 | 0.253 | 8 | 0.108 | 0.254 | 8 | 0.117 | 0.250 | 5 |
| 9265793588137545201_2981_960_3001_960 | 0.665 | 0.671 | 0.393 | 0.452 | 16 | 0.480 | 0.589 | 6 | 0.481 | 0.608 | 5 | 0.474 | 0.611 | 9 |
| 12374656037744638388_1412_711_1432_711 | 0.711 | 0.504 | 0.315 | 0.463 | 3 | 0.354 | 0.503 | 2 | 0.354 | 0.503 | 2 | 0.357 | 0.523 | 1 |
| 13941626351027979229_3363_930_3383_930 | 0.742 | 0.858 | 0.606 | 0.755 | 2 | 0.615 | 0.763 | 1 | 0.624 | 0.737 | 2 | 0.613 | 0.759 | 4 |
| 11387395026864348975_3820_000_3840_000 | 0.506 | 0.264 | 0.104 | 0.199 | 0 | 0.105 | 0.200 | 0 | 0.109 | 0.208 | 0 | 0.100 | 0.198 | 1 |

Mean ± std across segments (unweighted per-segment values; NOT the pooled result):

- bytetrack_baseline: MOTA 0.304 ± 0.212, IDF1 0.417 ± 0.227, IDSW 6.6 ± 7.0
- baseline_plus_motionguard: MOTA 0.332 ± 0.226, IDF1 0.462 ± 0.235, IDSW 3.4 ± 3.4
- bytetrack_3s_buffer_plus_motionguard: MOTA 0.335 ± 0.228, IDF1 0.462 ± 0.227, IDSW 3.4 ± 3.1
- trackguard_full: MOTA 0.332 ± 0.223, IDF1 0.468 ± 0.239, IDSW 4.0 ± 3.3

## Tracking (all variants, POOLED: counts summed over sequences, then metrics computed)

| variant | MOTA | IDF1 | HOTA | AssA | DetA | IDSW | IDSW_swap_type | Frag | FP | FN | MT | ML | IdentityContinuity | IDsPerGTObject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.275 | 0.419 | 0.378 | 0.598 | 0.241 | 33 | 2 | 61 | 255 | 10890 | 22 | 134 | 0.936 | 1.367 |
| bytetrack_3s_buffer | 0.276 | 0.420 | 0.379 | 0.600 | 0.242 | 33 | 2 | 62 | 263 | 10870 | 22 | 134 | 0.936 | 1.367 |
| baseline_plus_motionguard | 0.296 | 0.457 | 0.400 | 0.617 | 0.261 | 17 | 0 | 52 | 319 | 10520 | 28 | 131 | 0.970 | 1.172 |
| bytetrack_3s_buffer_plus_motionguard | 0.299 | 0.456 | 0.396 | 0.601 | 0.264 | 17 | 1 | 53 | 328 | 10462 | 29 | 130 | 0.970 | 1.168 |
| baseline_plus_ghosttrack | 0.275 | 0.425 | 0.381 | 0.603 | 0.244 | 43 | 11 | 67 | 311 | 10832 | 22 | 132 | 0.932 | 1.451 |
| ghosttrack_plus_motionguard | 0.296 | 0.455 | 0.397 | 0.603 | 0.263 | 19 | 1 | 56 | 370 | 10476 | 28 | 131 | 0.970 | 1.190 |
| trackguard_full | 0.297 | 0.461 | 0.400 | 0.618 | 0.260 | 20 | 1 | 70 | 307 | 10523 | 24 | 129 | 0.977 | 1.200 |

### Paired per-sequence differences (main variant − baseline)

- trackguard_full_vs_bytetrack_baseline/MOTA: mean +0.0278 ± 0.0346 (improved 4/5, worse 1, tied 0)
- trackguard_full_vs_bytetrack_baseline/IDF1: mean +0.0509 ± 0.0652 (improved 4/5, worse 1, tied 0)
- trackguard_full_vs_bytetrack_baseline/IDSW: mean -2.6000 ± 4.2778 (improved 3/5, worse 2, tied 0)
- trackguard_full_vs_bytetrack_3s_buffer_plus_motionguard/MOTA: mean -0.0028 ± 0.0090 (improved 2/5, worse 3, tied 0)
- trackguard_full_vs_bytetrack_3s_buffer_plus_motionguard/IDF1: mean +0.0061 ± 0.0142 (improved 3/5, worse 2, tied 0)
- trackguard_full_vs_bytetrack_3s_buffer_plus_motionguard/IDSW: mean +0.6000 ± 2.7019 (improved 2/5, worse 3, tied 0)

## GhostTrack — identity recovery by gap length

| variant | 1-2 | 3-5 | 6-10 | 11-20 | 21-30 | >30 | all | reconnection precision |
|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.83 (n=29) | 0.54 (n=13) | 0.40 (n=5) | 0.20 (n=5) | 0.00 (n=5) | 0.00 (n=4) | 0.56 (n=61) | 0.769 |
| bytetrack_3s_buffer | 0.83 (n=29) | 0.54 (n=13) | 0.40 (n=5) | 0.33 (n=6) | 0.00 (n=5) | 0.00 (n=4) | 0.56 (n=62) | 0.733 |
| baseline_plus_motionguard | 0.91 (n=22) | 0.67 (n=15) | 1.00 (n=5) | 0.00 (n=4) | 0.00 (n=3) | 0.00 (n=3) | 0.67 (n=52) | 0.917 |
| bytetrack_3s_buffer_plus_motionguard | 0.91 (n=22) | 0.67 (n=15) | 1.00 (n=5) | 0.20 (n=5) | 0.33 (n=3) | 0.00 (n=3) | 0.70 (n=53) | 0.867 |
| baseline_plus_ghosttrack | 0.81 (n=31) | 0.53 (n=15) | 0.17 (n=6) | 0.29 (n=7) | 0.25 (n=4) | 0.00 (n=4) | 0.55 (n=67) | 0.538 |
| ghosttrack_plus_motionguard | 0.88 (n=25) | 0.62 (n=16) | 0.80 (n=5) | 0.20 (n=5) | 0.50 (n=2) | 0.00 (n=3) | 0.68 (n=56) | 0.765 |
| trackguard_full | 0.84 (n=37) | 0.60 (n=15) | 0.71 (n=7) | 0.50 (n=6) | 0.50 (n=2) | 0.33 (n=3) | 0.71 (n=70) | 0.829 |

Ghost reconnections made by the tracker, checked against GT (correct object / wrong object / unverifiable):
- bytetrack_baseline: 10 / 3 / 11
- bytetrack_3s_buffer: 11 / 4 / 14
- baseline_plus_motionguard: 11 / 1 / 13
- bytetrack_3s_buffer_plus_motionguard: 13 / 2 / 16
- baseline_plus_ghosttrack: 14 / 12 / 39
- ghosttrack_plus_motionguard: 13 / 4 / 30
- trackguard_full: 29 / 6 / 24

## SwapRadar (heuristic early warning)

- swap-type identity switches warned BEFORE they happened: 0.000 (of 1)
- all identity switches warned before: 0.000 (of 20)
- median lead time: nan frames
- warning-episode precision: 0.000 (18 episodes)
- pair-frame AUROC / PR-AUC: 0.612 / 0.002 (proximity-only baseline 0.861 / 0.007; positive rate 0.0019)
- **only 1 swap-type and 20 total identity switches — too few events for strong conclusions.**

## PreMortem (ML: gradient_boosting, trained on SYNTHETIC train split) — SYNTHETIC-TO-REAL TRANSFER (not trained on Waymo)

- samples 4693, positives 491
- AUROC 0.432, PR-AUC 0.097 (positive rate 0.105)
- at threshold 0.218: precision 0.099, recall 0.332, F1 0.152
- Brier 0.1435 (constant-rate baseline 0.0937)
- failure events warned before they happened: 0.621 of 66 (by type {'track_loss': 0.6190476190476191, 'identity_switch': 0.6666666666666666}), median lead 6.0 frames
- non-ML baselines (AUROC / PR-AUC): swapradar_risk_only 0.642 / 0.184, low_detection_confidence 0.581 / 0.177
- per segment (samples / positives / positive rate / mean predicted p / AUROC): 102036563535… 577 / 64 / 0.111 / 0.246 / 0.698; 926579358813… 1085 / 171 / 0.158 / 0.234 / 0.309; 123746560377… 723 / 28 / 0.039 / 0.292 / 0.455; 139416263510… 1856 / 109 / 0.059 / 0.183 / 0.518; 113873950268… 452 / 119 / 0.263 / 0.195 / 0.381

## LinkLens

- decisions explained: 5187 ({'stage1_high': 4631, 'stage2_low': 425, 'stage3_tentative': 105, 'ghost_reid': 26})
- max |sum of contributions - recorded cost|: 1.11e-16
- replay consistency (recomputed decision == tracker decision): 1.000
- decisions changed by removing at least one cue: 0.066; at identity-switch decisions: 1.000 (n=1)
- decisions with margin < 0.1: 0.003
- counterfactual flip rate per stage/cue: ghost_reid/motion 0.192, ghost_reid/size 0.000, stage1_high/detection_confidence 0.002, stage1_high/iou 0.048, stage1_high/motion 0.001, stage1_high/size 0.006, stage2_low/iou 0.167, stage2_low/motion 0.019, stage2_low/size 0.049, stage3_tentative/detection_confidence 0.000, stage3_tentative/iou 0.105, stage3_tentative/motion 0.000, stage3_tentative/size 0.105
