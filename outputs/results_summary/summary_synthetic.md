# TRACKGUARD evaluation — SYNTHETIC data

*Data source: **SYNTHETIC** · detections: simulated (GT-derived noisy detections) · split: test · 12 sequences, 2400 frames.*

> These numbers come from the synthetic world generator, NOT from the Waymo Open Dataset.

## Tracking (all variants)

| variant | MOTA | IDF1 | HOTA | AssA | DetA | IDSW | IDSW_swap_type | Frag | FP | FN | MT | ML | IdentityContinuity | IDsPerGTObject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.595 | 0.675 | 0.553 | 0.572 | 0.535 | 182 | 23 | 1504 | 139 | 12154 | 147 | 136 | 0.922 | 1.404 |
| bytetrack_3s_buffer | 0.601 | 0.713 | 0.576 | 0.616 | 0.539 | 152 | 33 | 1540 | 138 | 12017 | 148 | 133 | 0.940 | 1.336 |
| baseline_plus_motionguard | 0.605 | 0.689 | 0.565 | 0.584 | 0.547 | 157 | 14 | 1573 | 157 | 11851 | 151 | 133 | 0.932 | 1.347 |
| bytetrack_3s_buffer_plus_motionguard | 0.613 | 0.735 | 0.592 | 0.636 | 0.552 | 106 | 15 | 1615 | 153 | 11676 | 153 | 130 | 0.960 | 1.233 |
| baseline_plus_ghosttrack | 0.610 | 0.716 | 0.579 | 0.613 | 0.547 | 147 | 42 | 1633 | 137 | 11733 | 150 | 129 | 0.942 | 1.322 |
| ghosttrack_plus_motionguard | 0.624 | 0.743 | 0.597 | 0.637 | 0.561 | 102 | 20 | 1735 | 155 | 11335 | 157 | 126 | 0.960 | 1.220 |
| trackguard_full | 0.625 | 0.741 | 0.597 | 0.635 | 0.561 | 104 | 24 | 1742 | 138 | 11327 | 158 | 125 | 0.963 | 1.222 |

### Paired per-sequence IDF1 differences

- trackguard_full_vs_bytetrack_baseline: mean +0.0674 ± 0.0475 (improved 12/12, worse 0)
- trackguard_full_vs_bytetrack_3s_buffer_plus_motionguard: mean +0.0061 ± 0.0091 (improved 11/12, worse 1)

## GhostTrack — identity recovery by gap length

| variant | 1-2 | 3-5 | 6-10 | 11-20 | 21-30 | >30 | all | reconnection precision |
|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.99 (n=958) | 0.96 (n=334) | 0.80 (n=96) | 0.00 (n=49) | 0.00 (n=24) | 0.00 (n=61) | 0.88 (n=1522) | 0.976 |
| bytetrack_3s_buffer | 0.99 (n=975) | 0.96 (n=341) | 0.81 (n=106) | 0.63 (n=59) | 0.29 (n=21) | 0.00 (n=57) | 0.91 (n=1559) | 0.965 |
| baseline_plus_motionguard | 0.99 (n=994) | 0.99 (n=357) | 0.92 (n=106) | 0.02 (n=48) | 0.00 (n=24) | 0.00 (n=64) | 0.90 (n=1593) | 0.987 |
| bytetrack_3s_buffer_plus_motionguard | 1.00 (n=1012) | 0.99 (n=363) | 0.90 (n=119) | 0.76 (n=62) | 0.67 (n=21) | 0.00 (n=59) | 0.94 (n=1636) | 0.983 |
| baseline_plus_ghosttrack | 0.99 (n=1068) | 0.96 (n=361) | 0.85 (n=101) | 0.62 (n=55) | 0.31 (n=26) | 0.00 (n=55) | 0.92 (n=1666) | 0.953 |
| ghosttrack_plus_motionguard | 1.00 (n=1133) | 0.99 (n=394) | 0.92 (n=108) | 0.77 (n=64) | 0.70 (n=20) | 0.00 (n=59) | 0.95 (n=1778) | 0.971 |
| trackguard_full | 1.00 (n=1134) | 0.99 (n=391) | 0.91 (n=112) | 0.79 (n=66) | 0.71 (n=21) | 0.05 (n=61) | 0.95 (n=1785) | 0.966 |

## SwapRadar (heuristic early warning)

- swap-type identity switches warned BEFORE they happened: 0.583 (of 24)
- all identity switches warned before: 0.163 (of 104)
- median lead time: 6.0 frames
- warning-episode precision: 0.107 (112 episodes)
- pair-frame AUROC / PR-AUC: 0.853 / 0.096 (proximity-only baseline 0.724 / 0.048; positive rate 0.0048)

## PreMortem (ML: gradient_boosting)

- samples 18555, positives 2603
- AUROC 0.709, PR-AUC 0.383 (positive rate 0.140)
- at threshold 0.218: precision 0.376, recall 0.402, F1 0.389
- Brier 0.1062 (constant-rate baseline 0.1206)
- failure events warned before they happened: 0.644 of 533 (by type {'track_loss': 0.6402439024390244, 'identity_switch': 0.6829268292682927}), median lead 8.0 frames
- non-ML baselines (AUROC / PR-AUC): swapradar_risk_only 0.530 / 0.161, low_detection_confidence 0.642 / 0.255

## LinkLens

- decisions explained: 19523 ({'stage1_high': 18475, 'stage2_low': 451, 'stage3_tentative': 386, 'ghost_reid': 211})
- max |sum of contributions - recorded cost|: 1.11e-16
- replay consistency (recomputed decision == tracker decision): 1.000
- decisions changed by removing at least one cue: 0.037; at identity-switch decisions: 0.571 (n=28)
- decisions with margin < 0.1: 0.003
- counterfactual flip rate per stage/cue: ghost_reid/motion 0.057, ghost_reid/size 0.066, stage1_high/detection_confidence 0.001, stage1_high/iou 0.033, stage1_high/motion 0.001, stage1_high/size 0.002, stage2_low/iou 0.033, stage2_low/motion 0.000, stage2_low/size 0.002, stage3_tentative/detection_confidence 0.000, stage3_tentative/iou 0.047, stage3_tentative/motion 0.003, stage3_tentative/size 0.013
