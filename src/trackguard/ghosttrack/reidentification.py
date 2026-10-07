"""Re-identification cost used to reconnect a reappearing detection to a ghost.

A ghost's box is a *prediction* with growing uncertainty, so IoU (used by
ByteTrack for lost tracks) is a poor cue: after a few frames the predicted box
and the reappearing detection often do not overlap even when the prediction is
statistically consistent. GhostTrack therefore uses

  * motion : squared Mahalanobis distance under the ghost's grown covariance,
             hard-gated at a chi-square quantile (the detection must lie inside
             the ghost's uncertainty region), and
  * size   : the reappearing object must have a consistent size,

combined with the same cue machinery as normal association (so LinkLens can
explain ghost reconnections too). No ground truth is involved.
"""

from __future__ import annotations

from trackguard.tracking.association import CueWeights


def ghost_cue_weights(motion_weight: float, size_weight: float, gate_probability: float) -> CueWeights:
    return CueWeights(iou=0.0, motion=motion_weight, size=size_weight, fuse_score=False,
                      motion_gate=True, class_gate=True, gate_probability=gate_probability)
