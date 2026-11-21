"""Dataset-aware reward contract for temporal candidate experiments.

The functions here make weak supervision explicit: PHD2 unselected frames are
unknown, TVSum uses continuous rater preference, and only manual candidate
rows receive complete binary F1/IoU treatment.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def candidate_times(metadata_path: str | Path):
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    mapping = metadata["mapping"]
    t0 = float(mapping[0]["source_timestamp_sec"])
    return {
        int(item["original_frame_id"]): float(item["source_timestamp_sec"]) - t0
        for item in mapping
    }


def tvsum_scores(source: str, label_dir: str | Path | None):
    if label_dir is None:
        return None
    path = Path(label_dir) / f"{source}.proxy-v2.npz"
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    return {
        int(frame): float(label)
        for frame, label, valid in zip(data["frame_indices"], data["labels"], data["mask"])
        if bool(valid)
    }


def score_interval(interval, row: dict, duration: float, frame_times: dict[int, float], votes=None):
    ids = [int(x) for x in row.get("candidate_frame_ids", [])]
    gt = {int(x) for x in row.get("gt_frame_ids", [])}
    predicted = {
        frame_id for frame_id in ids
        if interval is not None and frame_id in frame_times
        and interval[0] <= frame_times[frame_id] < interval[1]
    }
    dataset = row.get("dataset")
    if dataset == "manual":
        tp = len(predicted & gt)
        n_pred, n_gt = len(predicted), len(gt)
        f1 = 1.0 if n_pred == 0 and n_gt == 0 else 2.0 * tp / max(1, n_pred + n_gt)
        iou = 1.0 if n_pred == 0 and n_gt == 0 else tp / max(1, n_pred + n_gt - tp)
        length = 0.0 if interval is None else (interval[1] - interval[0]) / max(duration, 1e-6)
        return 0.70 * f1 + 0.20 * iou - 0.10 * length, {
            "kind": "manual_complete_f1", "f1": f1, "iou": iou,
            "tp": tp, "pred_count": n_pred, "gt_count": n_gt, "length": length,
        }
    if dataset == "TVSum":
        observed = {frame_id: votes[frame_id] for frame_id in ids if votes and frame_id in votes}
        selected = [value for frame_id, value in observed.items() if frame_id in predicted]
        rest = [value for frame_id, value in observed.items() if frame_id not in predicted]
        # Empty or all-selected sets are neutral: there is no pair to compare.
        margin = float(np.mean(selected) - np.mean(rest)) if selected and rest else 0.0
        return margin, {
            "kind": "tvsum_pairwise_vote_margin", "margin": margin,
            "selected_count": len(selected), "unselected_count": len(rest),
        }
    # PHD2 and similar selection logs expose positives only.  Unknown frames
    # are never counted as false negatives or true negatives.
    positive_times = [frame_times[frame_id] for frame_id in gt if frame_id in frame_times]
    coverage = 0.0 if not positive_times else sum(
        interval is not None and interval[0] <= time < interval[1] for time in positive_times
    ) / len(positive_times)
    length = 0.0 if interval is None else (interval[1] - interval[0]) / max(duration, 1e-6)
    return 0.75 * coverage - 0.20 * length, {
        "kind": "phd2_observed_positive", "coverage": coverage,
        "positive_count": len(positive_times), "length": length,
    }


def score_candidate_set(row, duration, candidates, metadata_path, label_dir=None):
    frame_times = candidate_times(metadata_path)
    votes = tvsum_scores(row.get("source_group", ""), label_dir) if row.get("dataset") == "TVSum" else None
    output = []
    for candidate in candidates:
        reward, detail = score_interval(candidate.get("interval"), row, duration, frame_times, votes)
        output.append({**candidate, "reward": float(reward), "detail": detail})
    return output


def bootstrap_ci(values, seed=20261021, draws=10000):
    values = np.asarray(list(values), dtype=np.float64)
    if not len(values):
        return [None, None]
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def source_macro(rows, reward_key="reward", baseline_key="baseline_reward"):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_group"]].append(row)
    source_rows = []
    for source, values in sorted(groups.items()):
        selected = float(np.mean([x[reward_key] for x in values]))
        baseline = float(np.mean([x[baseline_key] for x in values]))
        source_rows.append({"source_group": source, "baseline": baseline, "selected": selected, "delta": selected - baseline})
    deltas = [x["delta"] for x in source_rows]
    return {
        "source_groups": len(source_rows),
        "baseline": float(np.mean([x["baseline"] for x in source_rows])) if source_rows else None,
        "selected": float(np.mean([x["selected"] for x in source_rows])) if source_rows else None,
        "delta": float(np.mean(deltas)) if deltas else None,
        "bootstrap95": bootstrap_ci(deltas),
        "source_rows": source_rows,
    }
