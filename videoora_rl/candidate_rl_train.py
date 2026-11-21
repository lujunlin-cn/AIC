"""Candidate-contract LoRA training for Video-ORA temporal decisions.

The policy is trained and later evaluated over the same finite interval
candidate set.  ``warmstart`` uses source-balanced pairwise preferences;
``rloo`` samples actions from the candidate policy and uses within-row RLOO
advantages.  No free-form rollout is used as the deployed action.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


def action_text(interval):
    if interval is None:
        return "<answer> empty </answer>"
    return f"<answer> {interval[0]:.3f} to {interval[1]:.3f} </answer>"


def load_cache(path: Path, min_gain: float):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in data["results"]:
        candidates = row["candidates"]
        baseline = next(x for x in candidates if x["action"] == "baseline")
        best = max(candidates, key=lambda x: (x["reward"], x["action"] == "baseline"))
        # Preserve a baseline anchor for rows with no strictly better action;
        # such rows still provide CE stability during RLOO.
        row["baseline_candidate"] = baseline
        row["best_candidate"] = best
        row["has_preference"] = bool(best["reward"] > baseline["reward"] + min_gain)
        rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("source_group") or row.get("request_id")].append(row)
    schedule = []
    for offset in range(max(len(v) for v in groups.values())):
        for source in sorted(groups):
            if offset < len(groups[source]):
                schedule.append(groups[source][offset])
    return data, schedule, groups


def normalized(values, counts):
    return [value / max(1, count) for value, count in zip(values, counts)]


def make_model(args, torch):
    sys.path.insert(0, str(Path(args.package_root) / "method"))
    from compact_model import load_compact
    from peft import LoraConfig, PeftModel, get_peft_model

    base = load_compact(args.model)
    targets = [
        f"model.language_model.layers.{layer}.self_attn.{projection}"
        for layer in LAYERS
        for projection in ("q_proj", "o_proj")
    ]
    if args.init_adapter:
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=args.rank,
                lora_alpha=2 * args.rank,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=targets,
            ),
        )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_" in name)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def score(model, processor, batch, texts, tr, torch, grad, max_batch=16):
    values, counts = tr.response_logprobs_batch(
        model, processor, batch, [x + processor.tokenizer.eos_token for x in texts],
        "cuda:0", grad, max_batch=max_batch,
    )
    return normalized(values, counts), counts


def update_stats(model, trainable, before, grad_norm, loss, chosen, rejected, baseline, reward, step, elapsed):
    after = [p.detach() for p in trainable]
    before_l2 = math.sqrt(sum(float((p.float() * p.float()).sum()) for p in before))
    delta_l2 = math.sqrt(sum(float(((p.float() - q.float()) ** 2).sum()) for p, q in zip(after, before)))
    return {
        "step": step,
        "loss": float(loss.detach()),
        "grad_norm": float(grad_norm),
        "param_delta_l2": delta_l2,
        "param_delta_relative": delta_l2 / max(before_l2, 1e-12),
        "chosen_logp": chosen,
        "rejected_logp": rejected,
        "baseline_logp": baseline,
        "margin": chosen - rejected,
        "reward": reward,
        "seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("warmstart", "rloo"), required=True)
    parser.add_argument("--package-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-adapter")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--anchor-coef", type=float, default=0.10)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--min-gain", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=20261021)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=False, exist_ok=False)

    import torch
    from transformers import AutoProcessor

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import temporal_rl_smoke as tr

    tr.torch = torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    data, schedule, groups = load_cache(Path(args.cache), args.min_gain)
    (out / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))
    (out / "input_summary.json").write_text(json.dumps({
        "cache": str(args.cache), "cache_protocol": data.get("protocol"),
        "rows": len(schedule), "source_groups": len(groups),
        "preference_rows": sum(r["has_preference"] for r in schedule),
        "official_score": None,
    }, ensure_ascii=False, indent=2))
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = make_model(args, torch).to("cuda:0")
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    records = []
    start_time = time.monotonic()
    first_grad = None

    for step in range(1, args.steps + 1):
        row = schedule[(step - 1) % len(schedule)]
        context_path = Path(row["context_path"])
        metadata_path = Path(row["metadata_path"])
        # t0 cache paths are resolved on the training host.  Keep the check
        # explicit so an incomplete cross-instance clone fails loudly.
        if not context_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"missing context for {row['request_id']}")
        row_for_context = {
            "_context_path": str(context_path),
            "_metadata_path": str(metadata_path),
            "gt_frame_ids": row.get("gt_frame_ids") or [],
        }
        batch, duration, _, _ = __import__("t0_candidate_audit").context_batch(
            processor, row_for_context, "cuda:0"
        )
        baseline_text = action_text(row["baseline_candidate"]["interval"])
        best_text = action_text(row["best_candidate"]["interval"])

        if args.phase == "warmstart":
            texts = [best_text, baseline_text, baseline_text]
            with torch.no_grad():
                model.eval()
                ref_values, counts = score(model, processor, batch, texts, tr, torch, False)
                model.train()
            before = [p.detach().clone() for p in trainable]
            new_values, counts = score(model, processor, batch, texts, tr, torch, True)
            chosen, rejected, anchor = new_values
            ref_chosen, ref_rejected, _ = ref_values
            margin_loss = -torch.nn.functional.logsigmoid(5.0 * (new_values[0] - new_values[1]))
            anchor_loss = -new_values[2]
            drift_loss = ((new_values[0] - ref_chosen) ** 2 + (new_values[1] - ref_rejected) ** 2) / 2.0
            loss = margin_loss + args.anchor_coef * anchor_loss + args.kl_coef * drift_loss
            reward = float(row["best_candidate"]["reward"] - row["baseline_candidate"]["reward"])
            sampled_count = 1
        else:
            candidates = row["candidates"]
            texts = [action_text(item["interval"]) for item in candidates]
            with torch.no_grad():
                model.eval()
                old_values, counts = score(model, processor, batch, texts, tr, torch, False)
                model.train()
            rewards = torch.tensor([float(item["reward"]) for item in candidates], device="cuda:0")
            logits = torch.tensor(old_values, device="cuda:0")
            probs = torch.softmax((logits - logits.max()) / max(args.temperature, 1e-4), dim=0)
            sample_count = min(args.samples, max(2, len(candidates)))
            indices = torch.multinomial(probs, sample_count, replacement=True)
            sampled_rewards = rewards[indices]
            if sample_count > 1:
                advantages = torch.stack([
                    sampled_rewards[i] - torch.cat((sampled_rewards[:i], sampled_rewards[i + 1 :])).mean()
                    for i in range(sample_count)
                ])
                std = advantages.std(unbiased=False)
                if float(std) > 1e-6:
                    advantages = torch.clamp(advantages / (std + 1e-4), -3.0, 3.0)
                else:
                    advantages = torch.zeros_like(advantages)
            else:
                advantages = torch.zeros_like(sampled_rewards)
            sampled_texts = [texts[int(i)] for i in indices.tolist()]
            before = [p.detach().clone() for p in trainable]
            new_values, counts = score(model, processor, batch, sampled_texts, tr, torch, True)
            pg_loss = -torch.stack([
                advantages[i].detach() * new_values[i] for i in range(sample_count)
            ]).mean()
            baseline_idx = next(i for i, item in enumerate(candidates) if item["action"] == "baseline")
            anchor_text_value = texts[baseline_idx]
            anchor_value, _ = score(model, processor, batch, [anchor_text_value], tr, torch, True)
            with torch.no_grad():
                ref_value, _ = score(model, processor, batch, sampled_texts, tr, torch, False)
            drift_loss = torch.stack([
                (new_values[i] - old_values[int(indices[i])]) ** 2 for i in range(sample_count)
            ]).mean()
            loss = pg_loss + args.anchor_coef * (-anchor_value[0]) + args.kl_coef * drift_loss
            chosen_index = int(indices[0])
            chosen = new_values[0]
            rejected = float(old_values[baseline_idx])
            anchor = anchor_value[0]
            reward = float(sampled_rewards.mean())
            sampled_count = sample_count

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
        grad_norm = float(grad_norm_tensor.detach())
        optimizer.step()
        if first_grad is None:
            first_grad = grad_norm
        record = update_stats(
            model, trainable, before, grad_norm, loss,
            float(chosen.detach()) if hasattr(chosen, "detach") else float(chosen),
            float(rejected.detach()) if hasattr(rejected, "detach") else float(rejected),
            float(anchor.detach()) if hasattr(anchor, "detach") else float(anchor),
            reward, step, time.monotonic() - start_time,
        )
        record.update({
            "phase": args.phase,
            "request_id": row.get("request_id"),
            "source_group": row.get("source_group"),
            "dataset": row.get("dataset"),
            "best_action": row["best_candidate"]["action"],
            "sampled_count": sampled_count,
            "grad_relative_first": grad_norm / max(first_grad, 1e-12),
        })
        records.append(record)
        (out / "progress.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
        (out / "metrics.json").write_text(json.dumps({
            "phase": args.phase, "steps": step, "records": records,
            "official_score": None,
        }, ensure_ascii=False, indent=2))
        if step % 25 == 0:
            model.save_pretrained(out / f"checkpoint_{step}" / "adapter", safe_serialization=True, save_embedding_layers=False, selected_adapters=["default"])
        print("CANDIDATE_RL", json.dumps({
            "step": step, "phase": args.phase, "source": row.get("source_group"),
            "reward": reward, "margin": record["margin"], "grad": grad_norm,
            "grad_rel": record["grad_relative_first"], "update": record["param_delta_relative"],
        }), flush=True)

    model.save_pretrained(out / "adapter", safe_serialization=True, save_embedding_layers=False, selected_adapters=["default"])


if __name__ == "__main__":
    main()
