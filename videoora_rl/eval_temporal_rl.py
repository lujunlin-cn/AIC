"""Deterministic source-held-out evaluation for the temporal RL candidate."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--context-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    args = ap.parse_args()
    root = Path(args.package_root)
    sys.path.insert(0, str(root / "method"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import temporal_rl_smoke as tr
    tr.torch = torch
    from compact_model import load_compact
    from peft import PeftModel
    from transformers import AutoProcessor
    device = "cuda:0"
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    base = load_compact(args.model)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False) if args.adapter else base
    model.eval()
    rows = tr.load_rows(Path(args.manifest), Path(args.context_dir), args.limit, split="dev")
    results = []
    for row in rows:
        batch, duration, positives = tr.context_batch(processor, row, device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**batch, do_sample=False, max_new_tokens=48, use_cache=True)
        raw = processor.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)[0]
        reward, detail = tr.make_reward(raw, duration, positives)
        results.append({"request_id": row.get("request_id"), "source_group": row.get("source_group"), "raw": raw, "reward": reward, "detail": detail})
    summary = {"rows": len(results), "source_groups": sorted({x["source_group"] for x in results}), "mean_reward": sum(x["reward"] for x in results) / max(1, len(results)), "valid_rate": sum(x["detail"]["valid"] for x in results) / max(1, len(results)), "official_score": None, "results": results}
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: summary[k] for k in ("rows", "source_groups", "mean_reward", "valid_rate")}))


if __name__ == "__main__":
    main()
