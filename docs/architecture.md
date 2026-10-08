# TRACKGUARD architecture

## Design principle: four separated kinds of information

| Kind | Types | Who may read it |
|---|---|---|
| **INPUT DATA** | `SensorFrame` (frame index, timestamp, ego pose, lazy image), `CameraCalibration`, `Detections` (boxes, scores, classes — no IDs) | detector, tracker, all features |
| **TRACKER STATE** | `Track`, `TrackSnapshot`, `AssociationRecord`, `GhostEvent`, `PairAssessment`, PreMortem probabilities | tracker, GhostTrack, SwapRadar, PreMortem inference, LinkLens, renderer |
| **GROUND TRUTH** | `GroundTruthFrame` (boxes, object IDs, classes, synthetic visibility) | evaluation, PreMortem label builder, simulated detector (sensor model) |
| **EVALUATION** | `SequenceMatching`, `TrackingCounts`, feature-evaluation reports | scripts / reports only |

`SequenceData` keeps `inputs` and `ground_truth` in separate fields. `pipeline.run_inference` has **no ground-truth
parameter**, so GT cannot reach GhostTrack, SwapRadar, PreMortem inference or LinkLens. Tests enforce this:
`test_tracker_api_has_no_ground_truth_parameter`, AST import checks on `feature_builder` and `linklens`, and
`test_inference_is_unaffected_by_ground_truth_corruption` (inference is bit-identical after deleting all GT).

## Per-frame processing

```
SensorFrame + Detections
   │
   ▼  TrackGuardTracker.update
   0. MotionGuard.begin_frame(pose)            -> relative ego pose
   1. predict all tracks (Kalman) ; warp by ego motion (MotionGuard)
   2. split detections: high (>=0.5) / low (0.1–0.5)
   3. stage1_high      confirmed + ghosts  vs high      cost = cues (+score fusion)      -> AssociationRecord
   4. stage2_low       remaining confirmed vs low       no score fusion                  -> AssociationRecord
                       unmatched confirmed -> GHOST
   5. ghost_reid       ghosts vs leftover high+low      Mahalanobis-gated motion + size  -> AssociationRecord
   6. stage3_tentative tentative vs leftover high ; confirm after 2 hits
   7. new tentative tracks from leftover detections with score >= 0.6
   8. expire ghosts (3 s / left image), remove duplicates
   │
   ▼  FrameOutput(tracks, snapshots, records, ego pose)
   ├── SwapRadar.assess          -> [PairAssessment]
   ├── PreMortemPredictor.step   -> {track_id: P(failure in next 10 frames)}
   └── LinkLens.explain_frame    -> [AssociationExplanation]  (on demand, e.g. renderer)
```

## Modules

| Module | Responsibility |
|---|---|
| `data/frame.py` | camera model (Waymo convention), sensor frame, sequence container |
| `data/synthetic.py` | 3D driving world, projection, occlusion, schematic images |
| `data/waymo_loader.py` | Waymo v2 Parquet reader with schema validation |
| `data/video.py` | plain video as SAMPLE sequence |
| `detection/*` | detection interface, simulated sensor model, YOLO wrapper |
| `tracking/motion_model.py` | Kalman filter (xyah, constant velocity), Mahalanobis distance |
| `tracking/association.py` | cue matrices, weighted cost, gates, thresholded Hungarian, margin |
| `tracking/ego_motion.py` | MotionGuard |
| `tracking/tracker.py` | ByteTrack stages + feature hooks, snapshots and records |
| `ghosttrack/*` | ghost life-cycle and events, re-identification weights, uncertainty ellipse |
| `swapradar/*` | pair signals and heuristic risk score |
| `premortem/*` | features (no GT), labels (GT), model + online predictor |
| `linklens/*` | cost decomposition, runner-up, counterfactuals, replay |
| `evaluation/*` | CLEAR-MOT matching, metrics, feature evaluations |
| `visualization/*` | overlays, frame renderer, charts |
| `pipeline.py`, `experiment.py` | inference entry point, configs/splits/variants |

## Configuration
* `configs/dataset.yaml` — data source, synthetic generator, Waymo paths (`${WAYMO_DATA_ROOT}`), detector.
* `configs/tracker.yaml` — the full TRACKGUARD configuration.
* `configs/experiment.yaml` — ablation variants (overrides), splits, evaluation windows.
