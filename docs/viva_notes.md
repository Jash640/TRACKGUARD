# Viva notes — TRACKGUARD in plain language

**What is object tracking?** Finding the objects in every video frame *and* giving each one a stable ID over time,
so "pedestrian 7" in frame 10 is the same person as "pedestrian 7" in frame 50.

**Why is detection alone insufficient?** A detector looks at one frame at a time. It says "there are 5 people", not
"this is the person who was here a second ago". Driving needs identity over time to know how each object moves.

**Why does identity switching happen?** The tracker links each new detection to the existing track that fits best.
When two objects cross, overlap, are the same size, or one is hidden and another appears nearby, the "best fit" can
be the wrong one. Missed detections and the camera's own movement make predictions worse.

**Baseline.** ByteTrack: a Kalman filter predicts where each track will be; detections are matched by box overlap
(IoU) with the Hungarian algorithm; confident detections first, then weak ones; lost tracks are kept for 1 second.

**How does GhostTrack work?** When a tracked object disappears we don't delete it: it becomes a *ghost*. We keep
predicting where it goes (with ego-motion compensation) and let its uncertainty region grow. When a detection
appears inside that region with a consistent size, we give it the old ID back. Ghosts are tried only after visible
tracks have taken their detections, and they die after 3 s or when they leave the image. Result (synthetic): after an
11–20 frame disappearance, the same ID came back 79 % of the time vs 0 % for default ByteTrack. Honest note: a simple
3 s ByteTrack buffer + MotionGuard gets 76 %, so most of this gain comes from longer memory and better prediction.

**How does SwapRadar work?** For every pair of nearby tracks of the same class it asks: will their predicted boxes
overlap in the next second? Was the tracker almost unsure which detection belongs to which? Are they the same size?
These combine into a risk score; above 0.5 we warn. It is a rule, not a learned model. On synthetic data it warned before 58 % of
real identity exchanges, about 0.6 s early, but most warnings do not end in a swap (precision 11 %).

**How does PreMortem work?** A machine-learning classifier (gradient-boosted trees) that looks at a track's current
internal signals — how confident its detections are, how surprising its last match was, how uncertain it is, how
crowded it is, SwapRadar risk, ego speed, … — and outputs the probability that the track will fail (swap or be lost)
in the next second. Trained on train sequences, tuned on validation, tested on unseen sequences: AUROC 0.71, and
64 % of failures were warned before they happened — on SYNTHETIC data. On real Waymo data the synthetic-trained model
did not transfer (AUROC 0.43), and SwapRadar could not be evaluated (too few identity exchanges); see below.

**How does LinkLens work?** Every time a detection is linked to a track, the tracker stores the numbers it used.
LinkLens splits the cost into each cue's share (overlap, motion, size, confidence), names the runner-up track, and
asks "what if": remove one cue, redo the matching with the same function — does the decision change? The shares add
up exactly to the real cost, so the explanation cannot be invented.

**Why is ego-motion compensation useful?** The camera is on a moving car. A parked car appears to move in the image;
when the car turns, everything slides sideways. MotionGuard uses the car's pose to move each track's prediction the
way a static object would appear to move, so the Kalman filter only has to model the object's own motion.

**Where is ground truth used?** Only (1) to simulate the detector's boxes (a sensor model; no IDs pass through),
(2) to create PreMortem's training labels, and (3) to evaluate. Never inside the tracker or the features at inference.

**How did we avoid data leakage?** Separate types for inputs and ground truth; the inference function has no GT
parameter; tests check that the feature and explanation code never imports GT code and that deleting all GT gives
bit-identical inference; PreMortem split by sequence; all choices made on validation; the test set is used once.

**What metrics are used?** MOTA (overall accuracy), IDF1 (identity consistency), HOTA/AssA (association accuracy),
ID switches, fragmentation, MT/ML, identity recovery by gap length, SwapRadar recall/lead time/precision/AUROC,
PreMortem AUROC/PR-AUC/precision/recall/Brier/lead time, LinkLens fidelity and counterfactual statistics.

**What are the limitations?** Real Waymo validation covers only five 20-second segments (FRONT camera); TRACKGUARD
did not beat the strong MotionGuard baseline there; PreMortem trained on synthetic data does not transfer to real data;
SwapRadar could not be evaluated on real data; the synthetic world and simulated detector are simplifications; no appearance features; SwapRadar is heuristic with low precision; PreMortem must be retrained for a
new detector; MotionGuard assumes flat ground; small number of rare events in the test set.

**What happened on real Waymo data?** We ran the identical configuration on five real 20-second Waymo segments
(four picked at random with a fixed seed, before looking at them). The pipeline works end to end. Accuracy depends
mostly on the detector (YOLOv8m recall 26–86 % per segment). MotionGuard improved MOTA and IDF1 on all five segments.
TRACKGUARD beat plain ByteTrack on 4 of 5 segments, but not the stronger "3-second buffer + MotionGuard" baseline —
so on real data the gain comes from MotionGuard, not from GhostTrack. SwapRadar could not be evaluated (only one
identity exchange happened). PreMortem, trained only on synthetic data, did NOT transfer (AUROC 0.43, worse than
simple baselines); one segment had looked promising (0.70), which shows why one segment is not enough. LinkLens was
exact everywhere. We report these negative results rather than hide them.

**Key numbers (synthetic test set).** IDF1 0.741 vs 0.675 (ByteTrack) and 0.735 (strong baseline, better on 11/12
sequences); MOTA 0.625 vs 0.595; ID switches 104 vs 182.
