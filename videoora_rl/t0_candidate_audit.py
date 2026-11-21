"""T0 audit for Video-ORA temporal candidate headroom.

This audit keeps the public weak-label contract explicit.  It runs the frozen
compact baseline on every complete row in ``dev_full`` and scores a finite
candidate set using the same interval parser and duration clipping that the
later policy will use.  It never reads the 426-video test set or any official
score.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


NUMBER_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"


def parse_answer(text: str, duration: float):
    match = re.search(
        rf"<answer>\s*({NUMBER_RE})\s+to\s+({NUMBER_RE})",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    start, end = float(match.group(1)), float(match.group(2))
    if not all(math.isfinite(x) for x in (start, end)):
        return None
    start = max(0.0, min(duration, start))
    end = max(0.0, min(duration, end))
    return (start, end) if end > start else None


def resolve_path(row: dict, context_dirs: list[Path], suffix: str) -> Path | None:
    raw = row.get(suffix, "")
    candidates = []
    if raw:
        candidates.append(Path(raw))
        candidates.extend(d / Path(raw).name for d in context_dirs)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_rows(manifest: Path, context_dirs: list[Path], limit: int, split: str = "dev"):
    rows = []
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != split:
            continue
        key = row.get("request_id") or row.get("video_id")
        if key in seen:
            continue
        context_path = resolve_path(row, context_dirs, "context_path")
        if context_path is None:
            continue
        metadata_path = resolve_path(row, context_dirs, "context_metadata_path")
        if metadata_path is None:
            metadata_path = context_path.with_suffix(".json")
        if not metadata_path.is_file():
            continue
        row["_context_path"] = str(context_path)
        row["_metadata_path"] = str(metadata_path)
        rows.append(row)
        seen.add(key)
        if len(rows) >= limit:
            break
    if not rows:
        raise RuntimeError("no complete dev rows")
    return rows


def load_tvsum_scores(row: dict, label_dir: Path | None):
    """Load the public 20-rater TVSum scores when available.

    TVSum is a ranking signal here.  We keep its continuous vote information
    instead of treating the published threshold as a hard negative label.
    """
    if row.get("dataset") != "TVSum" or label_dir is None:
        return None
    path = label_dir / f"{row['source_group']}.proxy-v2.npz"
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    return {
        int(frame): float(label)
        for frame, label, mask in zip(
            data["frame_indices"], data["labels"], data["mask"]
        )
        if bool(mask)
    }


def context_batch(processor, row: dict, device: str):
    """Build the exact baseline prompt/media batch, retaining empty labels."""
    from PIL import Image

    meta = json.loads(Path(row["_metadata_path"]).read_text(encoding="utf-8"))
    frames = np.load(row["_context_path"], allow_pickle=False)["rgb"]
    height, width = frames.shape[1:3]
    scale = 640.0 / max(width, height)
    resized_w = max(32, round(width * scale / 32) * 32)
    resized_h = max(32, round(height * scale / 32) * 32)
    if (resized_w, resized_h) != (width, height):
        frames = np.stack(
            [
                np.asarray(
                    Image.fromarray(frame).resize(
                        (resized_w, resized_h), Image.Resampling.BILINEAR
                    )
                )
                for frame in frames
            ]
        )
    mapping = meta["mapping"]
    t0 = float(mapping[0]["source_timestamp_sec"])
    times = [float(item["source_timestamp_sec"]) - t0 for item in mapping]
    duration = max(1.0, float(times[-1] - times[0] + 1.0))
    video_metadata = {
        "total_num_frames": max(1, round(duration * 1000)),
        "fps": 1000.0,
        "frames_indices": [round(t * 1000) for t in times],
        "duration": duration,
        "video_backend": "pyav_pts_ms",
    }
    prompt = (
        f"This video window is {duration:.3f} seconds long. Identify the single "
        "most memorable, meaningful event worth retaining in a short video summary. "
        "Preserve the complete essential action and omit routine preparation or repetition. "
        "Provide start and end times in seconds relative to this window, in the format "
        "<answer> start to end </answer>."
    )
    messages = [
        {
            "role": "user",
            "content": [{"type": "video"}, {"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    batch = processor(
        text=[text],
        videos=[frames],
        video_metadata=[video_metadata],
        do_sample_frames=False,
        do_resize=False,
        return_tensors="pt",
    ).to(device)
    wanted = {int(value) for value in (row.get("gt_frame_ids") or [])}
    positives = [
        t
        for item, t in zip(mapping, times)
        if int(item["original_frame_id"]) in wanted
    ]
    candidate_times = {
        int(item["original_frame_id"]): t for item, t in zip(mapping, times)
    }
    return batch, duration, sorted(positives), candidate_times


def clipped(interval, duration):
    if interval is None:
        return None
    start, end = interval
    start = max(0.0, min(duration, float(start)))
    end = max(0.0, min(duration, float(end)))
    return (start, end) if end > start else None


def candidate_intervals(interval, duration, allow_empty=True):
    """Return action-name -> interval after parser-equivalent clipping."""
    candidates = {"baseline": clipped(interval, duration)}
    if interval is not None:
        start, end = interval
        for delta in (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0):
            candidates[f"left_{delta:+g}s"] = clipped((start + delta, end), duration)
            candidates[f"right_{delta:+g}s"] = clipped((start, end + delta), duration)
        for delta in (-4.0, -2.0, 2.0, 4.0):
            amount = abs(delta)
            if delta < 0:
                pair = (start + amount, end - amount)
                name = f"joint_shrink_{amount:g}s"
            else:
                pair = (start - amount, end + amount)
                name = f"joint_expand_{amount:g}s"
            candidates[name] = clipped(pair, duration)
    if allow_empty:
        candidates["empty"] = None
    dedup = {}
    for name, value in candidates.items():
        key = None if value is None else tuple(round(x, 6) for x in value)
        dedup.setdefault(key, name)
    return {name: key for key, name in dedup.items()}


def score_interval(interval, row, duration, candidate_times, tvsum_scores=None):
    """Score with complete manual F1 or observed-positive weak coverage."""
    ids = [int(x) for x in (row.get("candidate_frame_ids") or [])]
    gt_ids = {int(x) for x in (row.get("gt_frame_ids") or [])}
    predicted_ids = {
        frame_id
        for frame_id in ids
        if interval is not None
        and frame_id in candidate_times
        and interval[0] <= candidate_times[frame_id] < interval[1]
    }
    if row.get("dataset") == "manual":
        tp = len(predicted_ids & gt_ids)
        pred_count = len(predicted_ids)
        gt_count = len(gt_ids)
        if pred_count == 0 and gt_count == 0:
            f1 = 1.0
            iou = 1.0
        else:
            f1 = 2.0 * tp / max(1, pred_count + gt_count)
            iou = tp / max(1, pred_count + gt_count - tp)
        length = 0.0 if interval is None else (interval[1] - interval[0]) / max(duration, 1e-6)
        reward = 0.70 * f1 + 0.20 * iou - 0.10 * length
        return reward, {"kind": "manual_complete_f1", "f1": f1, "iou": iou, "tp": tp, "pred_count": pred_count, "gt_count": gt_count, "length": length, "valid": True}

    if row.get("dataset") == "TVSum":
        # Pairwise vote margin among the sampled candidate frames.  An empty
        # action is neutral (zero), and no frame is converted into a hard
        # negative.  Positive or negative values only express relative voter
        # preference among observed frames.
        observed = {
            frame_id: tvsum_scores[frame_id]
            for frame_id in ids
            if tvsum_scores is not None and frame_id in tvsum_scores
        }
        selected_ids = {
            frame_id
            for frame_id in observed
            if interval is not None
            and frame_id in candidate_times
            and interval[0] <= candidate_times[frame_id] < interval[1]
        }
        selected = [score for frame_id, score in observed.items() if frame_id in selected_ids]
        unselected = [score for frame_id, score in observed.items() if frame_id not in selected_ids]
        if not selected:
            margin = 0.0
        elif unselected:
            margin = float(np.mean(selected) - np.mean(unselected))
        else:
            margin = 0.0
        return margin, {
            "kind": "tvsum_pairwise_vote_margin",
            "margin": margin,
            "selected_mean": None if not selected else float(np.mean(selected)),
            "unselected_mean": None if not unselected else float(np.mean(unselected)),
            "selected_count": len(selected),
            "observed_count": len(observed),
            "valid": True,
        }

    positive_times = [candidate_times[x] for x in gt_ids if x in candidate_times]
    coverage = 0.0 if not positive_times else sum(interval is not None and interval[0] <= t < interval[1] for t in positive_times) / len(positive_times)
    length = 0.0 if interval is None else (interval[1] - interval[0]) / max(duration, 1e-6)
    reward = 0.75 * coverage - 0.20 * length
    kind = "phd2_observed_positive" if row.get("dataset") == "PHD2" else "tvsum_weak_observed_positive"
    return reward, {"kind": kind, "coverage": coverage, "length": length, "positive_count": len(positive_times), "valid": True}


def bootstrap_ci(values, seed=20261021, draws=10000):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--context-dir", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tvsum-label-dir")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--split", default="dev")
    args = parser.parse_args()

    import torch

    sys.path.insert(0, str(Path(args.package_root) / "method"))
    from compact_model import load_compact
    from transformers import AutoProcessor

    context_dirs = [Path(x) for x in args.context_dir]
    tvsum_label_dir = Path(args.tvsum_label_dir) if args.tvsum_label_dir else None
    rows = load_rows(Path(args.manifest), context_dirs, args.limit, split=args.split)
    device = "cuda:0"
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = load_compact(args.model)
    model.eval()
    results = []
    for index, row in enumerate(rows, start=1):
        batch, duration, _, candidate_times = context_batch(processor, row, device)
        tvsum_scores = load_tvsum_scores(row, tvsum_label_dir)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(
                **batch, do_sample=False, max_new_tokens=48, use_cache=True
            )
        raw = processor.batch_decode(
            generated[:, batch.input_ids.shape[1] :], skip_special_tokens=True
        )[0]
        baseline = parse_answer(raw, duration)
        candidates = []
        for action, interval in candidate_intervals(baseline, duration).items():
            text = (
                "<answer> empty </answer>"
                if interval is None
                else f"<answer> {interval[0]:.3f} to {interval[1]:.3f} </answer>"
            )
            reparsed = parse_answer(text, duration)
            reward, detail = score_interval(reparsed, row, duration, candidate_times, tvsum_scores)
            candidates.append({"action": action, "interval": reparsed, "reward": reward, "detail": detail})
        baseline_item = next(item for item in candidates if item["action"] == "baseline")
        best = max(candidates, key=lambda item: (item["reward"], item["action"] == "baseline"))
        results.append(
            {
                "request_id": row.get("request_id"),
                "source_group": row.get("source_group"),
                "dataset": row.get("dataset"),
                "context_path": row["_context_path"],
                "metadata_path": row["_metadata_path"],
                "candidate_frame_ids": row.get("candidate_frame_ids") or [],
                "gt_frame_ids": row.get("gt_frame_ids") or [],
                "duration": duration,
                "raw": raw,
                "baseline_interval": baseline,
                "baseline_reward": baseline_item["reward"],
                "best_action": best["action"],
                "best_reward": best["reward"],
                "headroom": best["reward"] - baseline_item["reward"],
                "candidates": candidates,
            }
        )
        print("T0_ROW", json.dumps({"n": index, "request_id": row.get("request_id"), "source": row.get("source_group"), "baseline": baseline_item["reward"], "oracle": best["reward"], "action": best["action"]}, ensure_ascii=False), flush=True)

    by_source = defaultdict(list)
    by_dataset = defaultdict(list)
    for item in results:
        by_source[item["source_group"]].append(item)
        by_dataset[item["dataset"]].append(item)
    source_rows = []
    for source, items in sorted(by_source.items()):
        baseline = float(np.mean([x["baseline_reward"] for x in items]))
        oracle = float(np.mean([x["best_reward"] for x in items]))
        source_rows.append({"source_group": source, "dataset": items[0]["dataset"], "rows": len(items), "baseline": baseline, "oracle": oracle, "headroom": oracle - baseline})
    source_deltas = [x["headroom"] for x in source_rows]
    dataset_summary = {}
    for dataset, items in sorted(by_dataset.items()):
        dataset_summary[dataset] = {"rows": len(items), "source_groups": len({x["source_group"] for x in items}), "baseline_mean": float(np.mean([x["baseline_reward"] for x in items])), "oracle_mean": float(np.mean([x["best_reward"] for x in items])), "headroom_mean": float(np.mean([x["headroom"] for x in items])), "positive_action_rate": float(np.mean([x["headroom"] > 1e-9 for x in items]))}
    summary = {
        "protocol": "T0_DEV_FULL_CANDIDATE_HEADROOM_V1",
        "official_score": None,
        "rows": len(results),
        "source_groups": len(source_rows),
        "datasets": Counter(x["dataset"] for x in results),
        "baseline_row_mean": float(np.mean([x["baseline_reward"] for x in results])),
        "oracle_row_mean": float(np.mean([x["best_reward"] for x in results])),
        "row_headroom_mean": float(np.mean([x["headroom"] for x in results])),
        "source_macro_baseline": float(np.mean([x["baseline"] for x in source_rows])),
        "source_macro_oracle": float(np.mean([x["oracle"] for x in source_rows])),
        "source_macro_headroom": float(np.mean(source_deltas)),
        "source_macro_headroom_bootstrap95": bootstrap_ci(source_deltas),
        "candidate_action_recall": float(np.mean([x["best_action"] != "baseline" and x["headroom"] > 1e-9 for x in results])),
        "best_action_counts": Counter(x["best_action"] for x in results),
        "dataset_summary": dataset_summary,
        "source_summary": source_rows,
        "results": results,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "source_groups", "baseline_row_mean", "oracle_row_mean", "source_macro_baseline", "source_macro_oracle", "source_macro_headroom", "source_macro_headroom_bootstrap95", "candidate_action_recall")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
