"""Parameter-free temporal post-processing utilities.

The module consumes decoded timestamps and optional shot/motion signals.  It
has no trainable weights and therefore does not change inference parameter
count.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def clip_interval(interval, duration):
    if interval is None:
        return None
    start = max(0.0, min(float(duration), float(interval[0])))
    end = max(0.0, min(float(duration), float(interval[1])))
    return (start, end) if end > start else None


def _nearest(value, points, tolerance):
    points = [float(x) for x in points if math.isfinite(float(x))]
    if not points:
        return value
    candidate = min(points, key=lambda point: abs(point - value))
    return candidate if abs(candidate - value) <= tolerance else value


def _peak_near(value, times, scores, radius):
    pairs = [(float(t), float(s)) for t, s in zip(times, scores) if abs(float(t) - value) <= radius]
    if not pairs:
        return value
    return max(pairs, key=lambda pair: (pair[1], -abs(pair[0] - value)))[0]


def postprocess_interval(
    interval,
    duration,
    shot_boundaries=None,
    motion_times=None,
    motion_scores=None,
    snap_tolerance=1.0,
    motion_radius=2.0,
    min_duration=0.5,
):
    """Snap boundaries to observed structure and preserve legal geometry."""
    value = clip_interval(interval, duration)
    if value is None:
        return None, {"changed": False, "reason": "empty_or_invalid"}
    start, end = value
    original = value
    if shot_boundaries:
        start = _nearest(start, shot_boundaries, snap_tolerance)
        end = _nearest(end, shot_boundaries, snap_tolerance)
    if motion_times and motion_scores and len(motion_times) == len(motion_scores):
        start = _peak_near(start, motion_times, motion_scores, motion_radius)
        end = _peak_near(end, motion_times, motion_scores, motion_radius)
    value = clip_interval((start, end), duration)
    if value is None:
        return original, {"changed": False, "reason": "snap_collapsed"}
    start, end = value
    if end - start < min_duration:
        center = (start + end) / 2.0
        half = min(min_duration, float(duration)) / 2.0
        value = clip_interval((center - half, center + half), duration) or original
    return value, {
        "changed": value != original,
        "original": original,
        "final": value,
        "shot_snap": bool(shot_boundaries),
        "motion_snap": bool(motion_times and motion_scores),
    }


def smooth_sequence(intervals, duration, alpha=0.35):
    """EMA boundary smoothing for a sequence of adjacent windows."""
    output = []
    previous = None
    for interval in intervals:
        value = clip_interval(interval, duration)
        if value is None:
            output.append(None)
            continue
        if previous is None:
            smoothed = value
        else:
            smoothed = (
                alpha * value[0] + (1 - alpha) * previous[0],
                alpha * value[1] + (1 - alpha) * previous[1],
            )
            smoothed = clip_interval(smoothed, duration) or value
        output.append(smoothed)
        previous = smoothed
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSONL rows with interval/start/end and duration")
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap-tolerance", type=float, default=1.0)
    ap.add_argument("--motion-radius", type=float, default=2.0)
    ap.add_argument("--min-duration", type=float, default=0.5)
    args = ap.parse_args()
    output_rows = []
    for line in Path(args.input).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        interval = row.get("interval")
        if interval is None and row.get("start") is not None and row.get("end") is not None:
            interval = (row["start"], row["end"])
        signals = row.get("signals") or {}
        value, audit = postprocess_interval(
            interval, row["duration"], signals.get("shot_boundaries"),
            signals.get("motion_times"), signals.get("motion_scores"),
            args.snap_tolerance, args.motion_radius, args.min_duration,
        )
        output_rows.append({**row, "interval": value, "postprocess": audit})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in output_rows) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(output_rows), "changed": sum(bool(row["postprocess"].get("changed")) for row in output_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
