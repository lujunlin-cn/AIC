"""Deterministic finite-candidate evaluation for a temporal LoRA."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def action_text(interval):
    if interval is None:
        return "<answer> empty </answer>"
    return f"<answer> {interval[0]:.3f} to {interval[1]:.3f} </answer>"


def bootstrap(values, seed=20261021, draws=10000):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return [None, None]
    rng = np.random.default_rng(seed)
    sample = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(sample, 0.025)), float(np.quantile(sample, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", default="0,0.005,0.01,0.02,0.05")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor

    sys.path.insert(0, str(Path(args.package_root) / "method"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compact_model import load_compact
    import temporal_rl_smoke as tr
    import t0_candidate_audit as t0

    tr.torch = torch
    data = json.loads(Path(args.cache).read_text(encoding="utf-8"))
    rows = data["results"]
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    base = load_compact(args.model)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model.eval()
    all_rows = []
    for index, row in enumerate(rows, start=1):
        context_row = {
            "_context_path": row["context_path"],
            "_metadata_path": row["metadata_path"],
            "gt_frame_ids": row.get("gt_frame_ids") or [],
        }
        batch, duration, _, _ = t0.context_batch(processor, context_row, "cuda:0")
        candidates = row["candidates"]
        texts = [action_text(item["interval"]) for item in candidates]
        values, counts = tr.response_logprobs_batch(
            model, processor, batch,
            [text + processor.tokenizer.eos_token for text in texts],
            "cuda:0", False, max_batch=16,
        )
        scores = [float(value / max(1, count)) for value, count in zip(values, counts)]
        baseline_index = next(i for i, item in enumerate(candidates) if item["action"] == "baseline")
        best_index = max(range(len(candidates)), key=lambda i: (scores[i], i == baseline_index))
        all_rows.append({
            "request_id": row.get("request_id"),
            "source_group": row.get("source_group"),
            "dataset": row.get("dataset"),
            "duration": duration,
            "candidates": candidates,
            "scores": scores,
            "baseline_index": baseline_index,
            "score_margin": scores[best_index] - scores[baseline_index],
            "unthresholded_action": candidates[best_index]["action"],
        })
        print("RERANK_ROW", json.dumps({"n": index, "request_id": row.get("request_id"), "action": candidates[best_index]["action"], "margin": scores[best_index] - scores[baseline_index]}, ensure_ascii=False), flush=True)

    def evaluate(threshold):
        selected = []
        for row in all_rows:
            baseline_index = row["baseline_index"]
            best_index = max(range(len(row["candidates"])), key=lambda i: (row["scores"][i], i == baseline_index))
            if row["scores"][best_index] - row["scores"][baseline_index] > threshold:
                index = best_index
            else:
                index = baseline_index
            item = row["candidates"][index]
            baseline_item = row["candidates"][baseline_index]
            selected.append({
                "source_group": row["source_group"],
                "dataset": row["dataset"],
                "action": item["action"],
                "baseline_action": baseline_item["action"],
                "reward": float(item["reward"]),
                "baseline_reward": float(baseline_item["reward"]),
                "delta": float(item["reward"] - baseline_item["reward"]),
                "score_margin": float(row["scores"][best_index] - row["scores"][baseline_index]),
            })
        by_source = defaultdict(list)
        for item in selected:
            by_source[item["source_group"]].append(item)
        source = []
        for name, items in sorted(by_source.items()):
            source.append({
                "source_group": name,
                "dataset": items[0]["dataset"],
                "baseline": float(np.mean([x["baseline_reward"] for x in items])),
                "selected": float(np.mean([x["reward"] for x in items])),
                "delta": float(np.mean([x["delta"] for x in items])),
            })
        deltas = [x["delta"] for x in source]
        return {
            "threshold": threshold,
            "rows": len(selected),
            "source_groups": len(source),
            "source_macro_baseline": float(np.mean([x["baseline"] for x in source])),
            "source_macro_selected": float(np.mean([x["selected"] for x in source])),
            "source_macro_delta": float(np.mean(deltas)),
            "source_macro_delta_bootstrap95": bootstrap(deltas),
            "action_flip_rate": float(np.mean([x["action"] != x["baseline_action"] for x in selected])),
            "action_counts": Counter(x["action"] for x in selected),
            "dataset": {
                dataset: {
                    "rows": sum(x["dataset"] == dataset for x in selected),
                    "delta_mean": float(np.mean([x["delta"] for x in selected if x["dataset"] == dataset])),
                    "flip_rate": float(np.mean([x["action"] != x["baseline_action"] for x in selected if x["dataset"] == dataset])),
                }
                for dataset in sorted({x["dataset"] for x in selected})
            },
            "source_rows": source,
            "selected_rows": selected,
        }

    summary = {
        "protocol": "T1_DETERMINISTIC_CANDIDATE_RERANK_V1",
        "official_score": None,
        "cache": args.cache,
        "adapter": args.adapter,
        "rows": all_rows,
        "unthresholded_flip_rate": float(np.mean([x["unthresholded_action"] != "baseline" for x in all_rows])),
        "evaluations": [evaluate(threshold) for threshold in thresholds],
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "unthresholded_flip_rate": summary["unthresholded_flip_rate"],
        "evaluations": [
            {k: item[k] for k in ("threshold", "source_macro_delta", "source_macro_delta_bootstrap95", "action_flip_rate")}
            for item in summary["evaluations"]
        ],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
