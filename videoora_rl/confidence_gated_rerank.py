"""Confidence-gated deterministic candidate reranking.

Selection uses only policy scores.  Public rewards are consumed after the
selection as an audit metric, so this tool cannot accidentally tune an
inference action from labels.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from candidate_contract_v2 import action_info
from reward_alignment import bootstrap_ci, source_macro


def choose(rows, margin=0.01, top_gap=0.0, z=0.0, max_distance=float("inf"), max_direction_fraction=1.0):
    pending = []
    for row in rows:
        candidates = row["candidates"]
        scores = [float(x) for x in row["scores"]]
        baseline = next(i for i, item in enumerate(candidates) if item["action"] == "baseline")
        order = sorted(range(len(candidates)), key=lambda i: (scores[i], i == baseline), reverse=True)
        best, second = order[0], order[1] if len(order) > 1 else order[0]
        score_margin = scores[best] - scores[baseline]
        top_gap_value = scores[best] - scores[second]
        scale = float(np.std(scores))
        normalized = score_margin / max(scale, 1e-6)
        info = action_info(candidates[best]["action"], candidates[baseline].get("interval"), candidates[best].get("interval"))
        accepted = (
            best != baseline
            and score_margin > margin
            and top_gap_value >= top_gap
            and normalized >= z
            and info["distance"] <= max_distance
        )
        index = best if accepted else baseline
        pending.append({
            "source_group": row.get("source_group"), "dataset": row.get("dataset"),
            "request_id": row.get("request_id"), "action": candidates[index]["action"],
            "baseline_action": candidates[baseline]["action"],
            "interval": candidates[index].get("interval"),
            "baseline_interval": candidates[baseline].get("interval"),
            "reward": float(candidates[index].get("reward", 0.0)),
            "baseline_reward": float(candidates[baseline].get("reward", 0.0)),
            "score_margin": score_margin, "top_gap": top_gap_value,
            "normalized_margin": normalized, "accepted": accepted,
            "action_info": info,
        })
    # A global one-sided flip guard prevents a policy with a small calibration
    # bias from turning every event into expansion or contraction.
    flips = [x for x in pending if x["accepted"]]
    direction_groups = {}
    for item in flips:
        direction_groups.setdefault(item["action_info"]["kind"], []).append(item)
    max_flips = math.floor(max_direction_fraction * max(1, len(flips)))
    for kind, items in direction_groups.items():
        if len(items) <= max_flips:
            continue
        for item in sorted(items, key=lambda x: (x["score_margin"], x["normalized_margin"]))[: len(items) - max_flips]:
            item["action"] = item["baseline_action"]
            item["interval"] = item["baseline_interval"]
            item["accepted"] = False
            item["global_direction_guard"] = True
    return pending


def evaluate(selected):
    audit = source_macro(selected)
    deltas = [x["reward"] - x["baseline_reward"] for x in selected]
    return {
        **audit,
        "row_delta_mean": float(np.mean(deltas)) if deltas else None,
        "row_delta_bootstrap95": bootstrap_ci(deltas),
        "flip_rate": float(np.mean([x["action"] != x["baseline_action"] for x in selected])) if selected else 0.0,
        "action_counts": Counter(x["action"] for x in selected),
        "accepted_count": sum(x["accepted"] for x in selected),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", required=True, help="candidate_rerank_eval output with rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--top-gap", type=float, default=0.0)
    ap.add_argument("--z", type=float, default=0.0)
    ap.add_argument("--max-distance", type=float, default=float("inf"))
    ap.add_argument("--max-direction-fraction", type=float, default=0.75)
    args = ap.parse_args()
    data = json.loads(Path(args.rerank).read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise SystemExit("rerank file must contain raw `rows`; rerun candidate_rerank_eval after the contract update")
    selected = choose(rows, args.margin, args.top_gap, args.z, args.max_distance, args.max_direction_fraction)
    result = {
        "protocol": "CONFIDENCE_GATED_CANDIDATE_RERANK_V1",
        "official_score": None,
        "config": vars(args),
        "evaluation": evaluate(selected),
        "rows": selected,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result["evaluation"][k] for k in ("delta", "bootstrap95", "flip_rate", "accepted_count")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
