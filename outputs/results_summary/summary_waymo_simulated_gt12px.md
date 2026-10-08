# TRACKGUARD evaluation — WAYMO data

*Data source: **WAYMO** · detections: simulated (GT-derived noisy detections) · split: all segments · 1 sequences, 198 frames.*

> REAL Waymo Open Dataset data: 1 segment(s) — [WAYMO] 10203656353524179475_7625_000_7645_000: 198 frames @ 10.00 Hz (19.8 s), 71 labelled objects, camera FRONT 1920x1280.
> GT boxes shorter than 12 px are excluded (0 = all labels kept).
> With a single segment there is no train/test split on Waymo: tracker settings come from the synthetic experiments unchanged, and PreMortem is the SYNTHETIC-trained model applied to real data (cross-domain transfer test). Rare-event statistics rest on very few events.

## Detector quality (before tracking)

- precision 0.973, recall 0.578 at IoU 0.5 (2251 detections, 3792 GT boxes); median score TP 0.90 / FP 0.37
- recall by GT box height: 12-25px: 0.23 (n=1665), 25-50px: 0.80 (n=1216), 100-infpx: 0.91 (n=393), 50-100px: 0.92 (n=518)

## Tracking (all variants)

| variant | MOTA | IDF1 | HOTA | AssA | DetA | IDSW | IDSW_swap_type | Frag | FP | FN | MT | ML | IdentityContinuity | IDsPerGTObject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.400 | 0.480 | 0.393 | 0.442 | 0.351 | 85 | 17 | 203 | 44 | 2148 | 14 | 31 | 0.781 | 2.439 |
| bytetrack_3s_buffer | 0.400 | 0.472 | 0.386 | 0.420 | 0.356 | 98 | 32 | 217 | 51 | 2128 | 14 | 30 | 0.762 | 2.614 |
| baseline_plus_motionguard | 0.468 | 0.557 | 0.428 | 0.453 | 0.405 | 73 | 19 | 250 | 32 | 1912 | 14 | 20 | 0.849 | 2.079 |
| bytetrack_3s_buffer_plus_motionguard | 0.462 | 0.556 | 0.427 | 0.451 | 0.405 | 95 | 34 | 257 | 32 | 1912 | 14 | 20 | 0.841 | 2.333 |
| baseline_plus_ghosttrack | 0.400 | 0.469 | 0.386 | 0.418 | 0.358 | 103 | 34 | 221 | 50 | 2122 | 14 | 30 | 0.750 | 2.684 |
| ghosttrack_plus_motionguard | 0.469 | 0.560 | 0.427 | 0.448 | 0.409 | 86 | 33 | 259 | 32 | 1894 | 14 | 20 | 0.846 | 2.206 |
| trackguard_full | 0.480 | 0.558 | 0.433 | 0.454 | 0.414 | 83 | 35 | 263 | 23 | 1866 | 13 | 18 | 0.835 | 2.222 |

### Paired per-sequence IDF1 differences

- trackguard_full_vs_bytetrack_baseline: mean +0.0785 ± nan (improved 1/1, worse 0)
- trackguard_full_vs_bytetrack_3s_buffer_plus_motionguard: mean +0.0023 ± nan (improved 1/1, worse 0)

## GhostTrack — identity recovery by gap length

| variant | 1-2 | 3-5 | 6-10 | 11-20 | 21-30 | >30 | all | reconnection precision |
|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.90 (n=102) | 0.56 (n=55) | 0.12 (n=26) | 0.06 (n=16) | 0.00 (n=3) | 0.00 (n=7) | 0.61 (n=209) | 0.878 |
| bytetrack_3s_buffer | 0.90 (n=106) | 0.55 (n=56) | 0.10 (n=31) | 0.14 (n=22) | 0.00 (n=3) | 0.00 (n=5) | 0.59 (n=223) | 0.811 |
| baseline_plus_motionguard | 0.89 (n=137) | 0.84 (n=70) | 0.56 (n=36) | 0.00 (n=10) | 0.12 (n=8) | 0.00 (n=6) | 0.76 (n=267) | 0.932 |
| bytetrack_3s_buffer_plus_motionguard | 0.85 (n=141) | 0.82 (n=72) | 0.49 (n=35) | 0.07 (n=14) | 0.17 (n=6) | 0.00 (n=6) | 0.72 (n=274) | 0.878 |
| baseline_plus_ghosttrack | 0.90 (n=108) | 0.51 (n=57) | 0.10 (n=31) | 0.12 (n=24) | 0.00 (n=3) | 0.00 (n=5) | 0.58 (n=228) | 0.783 |
| ghosttrack_plus_motionguard | 0.87 (n=141) | 0.81 (n=74) | 0.49 (n=35) | 0.20 (n=15) | 0.17 (n=6) | 0.00 (n=5) | 0.74 (n=276) | 0.869 |
| trackguard_full | 0.90 (n=143) | 0.80 (n=80) | 0.50 (n=38) | 0.42 (n=12) | 0.00 (n=7) | 0.00 (n=4) | 0.76 (n=284) | 0.853 |

## SwapRadar (heuristic early warning)

- swap-type identity switches warned BEFORE they happened: 0.543 (of 35)
- all identity switches warned before: 0.253 (of 83)
- median lead time: 6.0 frames
- warning-episode precision: 0.312 (64 episodes)
- pair-frame AUROC / PR-AUC: 0.813 / 0.279 (proximity-only baseline 0.625 / 0.121; positive rate 0.0480)

## PreMortem (ML: gradient_boosting, trained on SYNTHETIC train split)

- samples 1868, positives 586
- AUROC 0.775, PR-AUC 0.668 (positive rate 0.314)
- at threshold 0.218: precision 0.553, recall 0.679, F1 0.609
- Brier 0.1680 (constant-rate baseline 0.2153)
- failure events warned before they happened: 0.887 of 160 (by type {'track_loss': 0.8870967741935484, 'identity_switch': 0.8888888888888888}), median lead 7.0 frames
- non-ML baselines (AUROC / PR-AUC): swapradar_risk_only 0.505 / 0.366, low_detection_confidence 0.508 / 0.330

## LinkLens

- decisions explained: 1940 ({'stage1_high': 1853, 'stage3_tentative': 87})
- max |sum of contributions - recorded cost|: 1.11e-16
- replay consistency (recomputed decision == tracker decision): 1.000
- decisions changed by removing at least one cue: 0.190; at identity-switch decisions: 0.703 (n=37)
- decisions with margin < 0.1: 0.048
- counterfactual flip rate per stage/cue: stage1_high/detection_confidence 0.002, stage1_high/iou 0.166, stage1_high/motion 0.016, stage1_high/size 0.029, stage3_tentative/detection_confidence 0.000, stage3_tentative/iou 0.184, stage3_tentative/motion 0.023, stage3_tentative/size 0.126
