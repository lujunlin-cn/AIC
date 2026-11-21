"""Expand a baseline cache to the multi-scale candidate contract.

This is a label audit/cache builder only.  It does not run the model and never
touches official test videos.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from candidate_contract_v2 import candidate_map
from reward_alignment import score_candidate_set, source_macro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="T0 cache with baseline_interval and context paths")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tvsum-label-dir")
    ap.add_argument("--boundary-offsets", default="0.5,1,2,4")
    ap.add_argument("--joint-offsets", default="0.5,1,2,4")
    ap.add_argument("--scale-factors", default="0.625,0.875,1.25,1.75")
    args = ap.parse_args()
    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    boundaries = tuple(float(x) for x in args.boundary_offsets.split(",") if x)
    joints = tuple(float(x) for x in args.joint_offsets.split(",") if x)
    scales = tuple(float(x) for x in args.scale_factors.split(",") if x)
    rows = []
    for row in source["results"]:
        candidates = [
            {"action": action, "interval": interval}
            for action, interval in candidate_map(
                row.get("baseline_interval"), row["duration"], boundaries, joints, scales
            ).items()
        ]
        candidates = score_candidate_set(
            row, row["duration"], candidates, row["metadata_path"], args.tvsum_label_dir
        )
        baseline = next(x for x in candidates if x["action"] == "baseline")
        best = max(candidates, key=lambda x: (x["reward"], x["action"] == "baseline"))
        rows.append({
            **{key: row.get(key) for key in (
                "request_id", "source_group", "dataset", "duration", "raw",
                "baseline_interval", "context_path", "metadata_path",
                "candidate_frame_ids", "gt_frame_ids",
            )},
            "baseline_reward": baseline["reward"],
            "best_action": best["action"],
            "best_reward": best["reward"],
            "headroom": best["reward"] - baseline["reward"],
            "candidates": candidates,
        })
    summary_rows = [
        {"source_group": row["source_group"], "reward": row["best_reward"], "baseline_reward": row["baseline_reward"]}
        for row in rows
    ]
    result = {
        "protocol": "MULTISCALE_CANDIDATE_REWARD_CACHE_V1",
        "official_score": None,
        "input": args.input,
        "contract": {"boundary_offsets": boundaries, "joint_offsets": joints, "scale_factors": scales, "allow_empty": True},
        "rows": len(rows),
        "source_groups": len({row["source_group"] for row in rows}),
        "source_macro": source_macro(summary_rows),
        "results": rows,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": result["rows"], "source_groups": result["source_groups"], "source_macro": result["source_macro"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
