"""Frame-by-frame matching of tracker output to ground truth (CLEAR-MOT protocol).

This is the single place where tracker output meets ground truth. Its result
(``SequenceMatching``) feeds every evaluation metric and the PreMortem
training labels. Nothing in the inference path imports this module.

Matching rule per frame (Bernardin & Stiefelhagen 2008, as in py-motmetrics):
  1. keep last frame's (gt, track) correspondences if both are present and
     IoU >= threshold;
  2. match the remaining pairs with the Hungarian algorithm on 1 - IoU,
     accepting IoU >= threshold;
  3. a GT object whose matched track ID differs from its previous matched ID
     produces an IDENTITY SWITCH.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackguard.data.annotations import GroundTruthFrame
from trackguard.tracking.tracker import FrameOutput
from trackguard.utils.geometry import iou_matrix


@dataclass
class IdentitySwitch:
    frame_index: int
    gt_id: str
    previous_track_id: int
    new_track_id: int
    # True if the new track already existed and had been following a different
    # GT object (identities exchanged), False for a fresh track (fragmentation-type).
    swap_type: bool


@dataclass
class FrameMatch:
    frame_index: int
    pairs: list[tuple[str, int, float]]  # (gt_id, track_id, IoU)
    unmatched_gt: list[str]
    unmatched_tracks: list[int]
    switches: list[IdentitySwitch] = field(default_factory=list)

    def track_to_gt(self) -> dict[int, str]:
        return {track_id: gt_id for gt_id, track_id, _ in self.pairs}

    def gt_to_track(self) -> dict[str, int]:
        return {gt_id: track_id for gt_id, track_id, _ in self.pairs}


@dataclass
class SequenceMatching:
    frames: list[FrameMatch]
    gt_frames: list[GroundTruthFrame]
    outputs: list[FrameOutput]
    iou_threshold: float

    @property
    def switches(self) -> list[IdentitySwitch]:
        return [s for frame in self.frames for s in frame.switches]


def match_sequence(gt_frames: list[GroundTruthFrame], outputs: list[FrameOutput],
                   iou_threshold: float = 0.5) -> SequenceMatching:
    if len(gt_frames) != len(outputs):
        raise ValueError("ground truth and tracker output must cover the same frames")
    last_match: dict[str, int] = {}  # gt -> last matched track id (for switch detection)
    track_history: dict[int, set[str]] = {}  # track -> gt ids it has followed
    frames: list[FrameMatch] = []

    for gt, output in zip(gt_frames, outputs):
        gt_ids = list(gt.object_ids)
        track_ids = [t.track_id for t in output.tracks]
        track_boxes = np.array([t.box for t in output.tracks]).reshape(-1, 4)
        ious = iou_matrix(gt.boxes, track_boxes)
        pairs: list[tuple[int, int]] = []
        used_gt: set[int] = set()
        used_tracks: set[int] = set()

        # 1. keep previous correspondences where still valid
        for gi, gt_id in enumerate(gt_ids):
            if gt_id in last_match and last_match[gt_id] in track_ids:
                ti = track_ids.index(last_match[gt_id])
                if ious[gi, ti] >= iou_threshold and ti not in used_tracks:
                    pairs.append((gi, ti))
                    used_gt.add(gi)
                    used_tracks.add(ti)

        # 2. Hungarian on the rest
        free_gt = [i for i in range(len(gt_ids)) if i not in used_gt]
        free_tracks = [j for j in range(len(track_ids)) if j not in used_tracks]
        if free_gt and free_tracks:
            sub = ious[np.ix_(free_gt, free_tracks)]
            cost = np.where(sub >= iou_threshold, 1.0 - sub, 1e6)
            for r, c in zip(*linear_sum_assignment(cost)):
                if sub[r, c] >= iou_threshold:
                    pairs.append((free_gt[r], free_tracks[c]))

        # 3. identity switches
        switches = []
        for gi, ti in pairs:
            gt_id, track_id = gt_ids[gi], track_ids[ti]
            previous = last_match.get(gt_id)
            if previous is not None and previous != track_id:
                followed_other = bool(track_history.get(track_id, set()) - {gt_id})
                switches.append(IdentitySwitch(gt.frame_index, gt_id, previous, track_id, followed_other))
            last_match[gt_id] = track_id
            track_history.setdefault(track_id, set()).add(gt_id)

        matched_gt = {gi for gi, _ in pairs}
        matched_tracks = {ti for _, ti in pairs}
        frames.append(FrameMatch(
            frame_index=gt.frame_index,
            pairs=[(gt_ids[gi], track_ids[ti], float(ious[gi, ti])) for gi, ti in pairs],
            unmatched_gt=[gt_ids[i] for i in range(len(gt_ids)) if i not in matched_gt],
            unmatched_tracks=[track_ids[j] for j in range(len(track_ids)) if j not in matched_tracks],
            switches=switches,
        ))
    return SequenceMatching(frames, gt_frames, outputs, iou_threshold)
