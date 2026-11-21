"""Offline RL quality gate for reward, gradient scale, and output collapse.

Input can be the smoke ``metrics.json`` (with a ``records`` list) or one JSON
record per line. The gate never decides model quality from non-zero gradients;
it reports size changes and emits pause flags for reproducible training control.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _load(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("{"):
        obj = json.loads(text)
        rows = obj.get("records") if isinstance(obj, dict) else None
        return rows if isinstance(rows, list) else [obj]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _values(rows, key):
    return [float(r[key]) for r in rows if _finite(r.get(key))]


def _median(values, default=None):
    return statistics.median(values) if values else default


def inspect(rows):
    if not rows:
        return {"status": "empty", "flags": ["no_records"], "steps": 0}
    rewards = _values(rows, "mean_reward")
    grads = _values(rows, "grad_norm")
    updates = _values(rows, "param_delta_relative")
    kls = _values(rows, "kl_loss")
    valids = _values(rows, "valid_rate")
    reward_ref = _median(rewards[: min(5, len(rewards))], 0.0)
    grad_ref = _median(grads[: min(5, len(grads))], 0.0)
    recent = rows[-3:]
    flags = []
    if any(v < 0.98 for v in valids[-3:]):
        flags.append("valid_rate_low")
    if any(v > 0.10 for v in kls[-3:]):
        flags.append("kl_high")
    if grad_ref and any(v > 10 * grad_ref or v < 0.1 * grad_ref for v in grads[-3:]):
        flags.append("gradient_scale_jump_or_collapse")
    if any(v > 1e-3 for v in updates[-3:]):
        flags.append("parameter_update_large")
    # Rollouts cycle through source groups, so three raw decreases can be a
    # normal source effect. Require a sustained window drop relative to the
    # initial reward level before pausing.
    if len(rewards) >= 8 and rewards[-1] < rewards[-2] < rewards[-3]:
        first_window = statistics.mean(rewards[: min(8, len(rewards))])
        last_window = statistics.mean(rewards[-min(8, len(rewards)):])
        if last_window < first_window - 0.05:
            flags.append("reward_sustained_downtrend")
    # The normalized JSON/answer template is intentionally identical for every
    # valid response. It is recorded, but must not by itself trigger collapse.
    mode_values = []
    unique_values = []
    for row in recent:
        stats = row.get("output_stats") or {}
        for mode_key in ("raw_mode_fraction", "interval_mode_fraction"):
            if _finite(stats.get(mode_key)):
                mode_values.append(float(stats[mode_key]))
        for unique_key in ("raw_unique_rate", "interval_unique_rate"):
            if _finite(stats.get(unique_key)):
                unique_values.append(float(stats[unique_key]))
    if mode_values and max(mode_values) > 0.75 and unique_values and min(unique_values) < 0.25:
        flags.append("output_homogenization")
    status = "pause" if flags else "continue"
    return {
        "status": status,
        "flags": sorted(set(flags)),
        "steps": len(rows),
        "reward": {"first_median": reward_ref, "last": rewards[-1] if rewards else None,
                   "delta_last_first": (rewards[-1] - reward_ref) if rewards else None,
                   "min": min(rewards) if rewards else None, "max": max(rewards) if rewards else None},
        "gradient": {"reference_median": grad_ref, "last": grads[-1] if grads else None,
                     "last_over_reference": (grads[-1] / grad_ref) if grads and grad_ref else None},
        "parameter_update": {"last": updates[-1] if updates else None,
                              "max": max(updates) if updates else None},
        "valid_rate_last": valids[-1] if valids else None,
        "kl_last": kls[-1] if kls else None,
        "output_mode_max_recent": max(mode_values) if mode_values else None,
        "output_unique_min_recent": min(unique_values) if unique_values else None,
        "control_action": "restore_last_checkpoint_and_reduce_lr" if flags else "continue",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = inspect(_load(args.metrics))
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(2 if report["status"] == "pause" else 0)


if __name__ == "__main__":
    main()
