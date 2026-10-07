"""TRACKGUARD — a self-aware 2D multi-object tracker for autonomous driving.

Sub-packages are organised so that the separation between
INPUT DATA (data, detection), TRACKER STATE (tracking, ghosttrack, swapradar,
premortem, linklens), GROUND TRUTH and EVALUATION (evaluation) is explicit.
Nothing under ``tracking``/``ghosttrack``/``swapradar``/``linklens`` or the
inference half of ``premortem`` imports ground-truth types.
"""

__version__ = "0.1.0"
