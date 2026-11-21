"""Finite temporal action contract shared by training, reranking and audits."""
from __future__ import annotations

import math
from typing import Iterable


def clip_interval(interval, duration: float):
    if interval is None:
        return None
    start, end = (float(interval[0]), float(interval[1]))
    start = max(0.0, min(float(duration), start))
    end = max(0.0, min(float(duration), end))
    return (start, end) if math.isfinite(start) and math.isfinite(end) and end > start else None


def _put(out, action: str, interval, duration: float):
    value = clip_interval(interval, duration)
    # A collapsed perturbation is not an empty-event action.  Skip it so the
    # explicit `empty` candidate remains the sole null action.
    if value is None and action not in ("baseline", "empty"):
        return
    key = None if value is None else tuple(round(x, 6) for x in value)
    # First insertion wins, so the baseline remains the canonical label for a
    # geometrically duplicated candidate.
    out.setdefault(key, action)


def candidate_map(
    baseline,
    duration: float,
    boundary_offsets: Iterable[float] = (0.5, 1.0, 2.0, 4.0),
    joint_offsets: Iterable[float] = (0.5, 1.0, 2.0, 4.0),
    scale_factors: Iterable[float] = (0.625, 0.875, 1.25, 1.75),
    allow_empty: bool = True,
):
    """Generate parser-equivalent, clipped candidates.

    The interval itself is the only deployment action.  Scale candidates keep
    the center fixed; boundary and joint candidates expose local timing error
    at several resolutions without adding model parameters.
    """
    dedup = {}
    _put(dedup, "baseline", baseline, duration)
    if baseline is not None:
        start, end = baseline
        for raw in boundary_offsets:
            amount = abs(float(raw))
            for sign in (-1.0, 1.0):
                delta = sign * amount
                _put(dedup, f"left_{delta:+g}s", (start + delta, end), duration)
                _put(dedup, f"right_{delta:+g}s", (start, end + delta), duration)
        for raw in joint_offsets:
            amount = abs(float(raw))
            _put(dedup, f"joint_shrink_{amount:g}s", (start + amount, end - amount), duration)
            _put(dedup, f"joint_expand_{amount:g}s", (start - amount, end + amount), duration)
        center = (start + end) / 2.0
        width = end - start
        for factor in scale_factors:
            factor = float(factor)
            if factor <= 0 or not math.isfinite(factor):
                continue
            half = width * factor / 2.0
            _put(dedup, f"center_scale_{factor:g}x", (center - half, center + half), duration)
    if allow_empty:
        _put(dedup, "empty", None, duration)
    return {action: key for key, action in dedup.items()}


def action_info(action: str, baseline=None, interval=None):
    """Return geometry used by confidence gates and post-processing reports."""
    if action in ("baseline", "empty") or baseline is None or interval is None:
        return {"kind": action, "direction": "none", "distance": 0.0}
    b0, b1 = baseline
    a0, a1 = interval
    ds, de = a0 - b0, a1 - b1
    if action.startswith("joint_shrink"):
        kind = "shrink"
    elif action.startswith("joint_expand") or action.startswith("center_scale"):
        kind = "expand" if (a1 - a0) > (b1 - b0) else "shrink"
    elif action.startswith("left_") or action.startswith("right_"):
        kind = "boundary"
    else:
        kind = "other"
    direction = "earlier" if ds < -1e-6 or de < -1e-6 else "later" if ds > 1e-6 or de > 1e-6 else "none"
    return {"kind": kind, "direction": direction, "distance": abs(ds) + abs(de), "start_delta": ds, "end_delta": de}


def action_text(interval):
    if interval is None:
        return "<answer> empty </answer>"
    return f"<answer> {interval[0]:.3f} to {interval[1]:.3f} </answer>"
