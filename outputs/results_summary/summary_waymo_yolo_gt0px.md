# TRACKGUARD evaluation — WAYMO data

*Data source: **WAYMO** · detections: yolo image detector · split: all segments · 1 sequences, 198 frames.*

> REAL Waymo Open Dataset data: 1 segment(s) — [WAYMO] 10203656353524179475_7625_000_7645_000: 198 frames @ 10.00 Hz (19.8 s), 71 labelled objects, camera FRONT 1920x1280.
> GT boxes shorter than 0.0 px are excluded (0 = all labels kept).
> With a single segment there is no train/test split on Waymo: tracker settings come from the synthetic experiments unchanged, and PreMortem is the SYNTHETIC-trained model applied to real data (cross-domain transfer test). Rare-event statistics rest on very few events.

## Detector quality (before tracking)

- precision 0.345, recall 0.329 at IoU 0.5 (3905 detections, 4097 GT boxes); median score TP 0.53 / FP 0.20
- recall by GT box height: 12-25px: 0.17 (n=1665), 0-12px: 0.01 (n=305), 25-50px: 0.46 (n=1216), 100-infpx: 0.47 (n=393), 50-100px: 0.61 (n=518)

## Tracking (all variants)

| variant | MOTA | IDF1 | HOTA | AssA | DetA | IDSW | IDSW_swap_type | Frag | FP | FN | MT | ML | IdentityContinuity | IDsPerGTObject |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.096 | 0.202 | 0.177 | 0.328 | 0.097 | 12 | 1 | 24 | 114 | 3577 | 3 | 55 | 0.928 | 1.414 |
| bytetrack_3s_buffer | 0.095 | 0.201 | 0.177 | 0.329 | 0.097 | 12 | 1 | 24 | 116 | 3578 | 3 | 55 | 0.928 | 1.414 |
| baseline_plus_motionguard | 0.099 | 0.237 | 0.191 | 0.331 | 0.112 | 8 | 0 | 19 | 187 | 3497 | 4 | 53 | 0.970 | 1.229 |
| bytetrack_3s_buffer_plus_motionguard | 0.100 | 0.238 | 0.191 | 0.330 | 0.113 | 8 | 0 | 19 | 187 | 3494 | 4 | 53 | 0.971 | 1.222 |
| baseline_plus_ghosttrack | 0.092 | 0.203 | 0.178 | 0.328 | 0.098 | 17 | 4 | 27 | 134 | 3568 | 3 | 54 | 0.928 | 1.500 |
| ghosttrack_plus_motionguard | 0.094 | 0.221 | 0.189 | 0.324 | 0.113 | 10 | 0 | 21 | 208 | 3493 | 4 | 53 | 0.961 | 1.278 |
| trackguard_full | 0.109 | 0.234 | 0.186 | 0.311 | 0.114 | 5 | 0 | 22 | 167 | 3480 | 3 | 51 | 0.982 | 1.132 |

### Paired per-sequence IDF1 differences

- trackguard_full_vs_bytetrack_baseline: mean +0.0319 ± nan (improved 1/1, worse 0)
- trackguard_full_vs_bytetrack_3s_buffer_plus_motionguard: mean -0.0038 ± nan (improved 0/1, worse 1)

## GhostTrack — identity recovery by gap length

| variant | 1-2 | 3-5 | 6-10 | 11-20 | 21-30 | >30 | all | reconnection precision |
|---|---|---|---|---|---|---|---|---|
| bytetrack_baseline | 0.83 (n=12) | 0.00 (n=4) | 0.50 (n=4) | 0.00 (n=1) | nan (n=0) | 0.00 (n=3) | 0.50 (n=24) | 1.000 |
| bytetrack_3s_buffer | 0.83 (n=12) | 0.00 (n=4) | 0.50 (n=4) | 0.00 (n=1) | nan (n=0) | 0.00 (n=3) | 0.50 (n=24) | 0.857 |
| baseline_plus_motionguard | 0.86 (n=7) | 0.40 (n=5) | 1.00 (n=3) | 0.00 (n=1) | 0.00 (n=1) | 0.00 (n=2) | 0.58 (n=19) | 1.000 |
| bytetrack_3s_buffer_plus_motionguard | 0.86 (n=7) | 0.40 (n=5) | 1.00 (n=3) | 0.00 (n=1) | 0.00 (n=1) | 0.00 (n=2) | 0.58 (n=19) | 0.857 |
| baseline_plus_ghosttrack | 0.77 (n=13) | 0.00 (n=4) | 0.20 (n=5) | 0.00 (n=2) | nan (n=0) | 0.00 (n=3) | 0.41 (n=27) | 0.636 |
| ghosttrack_plus_motionguard | 0.78 (n=9) | 0.40 (n=5) | 0.67 (n=3) | 0.00 (n=1) | 0.00 (n=1) | 0.00 (n=2) | 0.52 (n=21) | 0.750 |
| trackguard_full | 1.00 (n=11) | 0.50 (n=4) | 0.75 (n=4) | 1.00 (n=1) | nan (n=0) | 0.00 (n=2) | 0.77 (n=22) | 0.812 |

## SwapRadar (heuristic early warning)

- swap-type identity switches warned BEFORE they happened: nan (of 0)
- all identity switches warned before: 0.000 (of 5)
- median lead time: nan frames
- warning-episode precision: 0.000 (6 episodes)
- pair-frame AUROC / PR-AUC: nan / nan (proximity-only baseline nan / nan; positive rate 0.0000)

## PreMortem (ML: gradient_boosting, trained on SYNTHETIC train split)

- samples 577, positives 64
- AUROC 0.698, PR-AUC 0.256 (positive rate 0.111)
- at threshold 0.218: precision 0.176, recall 0.703, F1 0.282
- Brier 0.1258 (constant-rate baseline 0.0986)
- failure events warned before they happened: 1.000 of 14 (by type {'track_loss': 1.0, 'identity_switch': 1.0}), median lead 4.5 frames
- non-ML baselines (AUROC / PR-AUC): swapradar_risk_only 0.482 / 0.110, low_detection_confidence 0.666 / 0.188

## LinkLens

- decisions explained: 778 ({'stage1_high': 646, 'stage2_low': 79, 'stage3_tentative': 43, 'ghost_reid': 10})
- max |sum of contributions - recorded cost|: 1.11e-16
- replay consistency (recomputed decision == tracker decision): 1.000
- decisions changed by removing at least one cue: 0.114; at identity-switch decisions: nan (n=0)
- decisions with margin < 0.1: 0.003
- counterfactual flip rate per stage/cue: ghost_reid/motion 0.100, ghost_reid/size 0.000, stage1_high/detection_confidence 0.002, stage1_high/iou 0.076, stage1_high/motion 0.002, stage1_high/size 0.026, stage2_low/iou 0.177, stage2_low/motion 0.076, stage2_low/size 0.101, stage3_tentative/detection_confidence 0.000, stage3_tentative/iou 0.163, stage3_tentative/motion 0.000, stage3_tentative/size 0.209
