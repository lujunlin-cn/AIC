"""Auditable temporal RLOO/PPO qualification run for the Video-ORA base.

This file deliberately treats the manual/context annotations as observed
positive evidence. It never converts unobserved frames into hard negatives.
The important output of this run is the trajectory of reward, gradient scale,
and policy output concentration; a non-zero gradient alone is not a success
criterion.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np


LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
NUMBER_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"


def parse_answer(text: str, duration: float):
    m = re.search(rf"<answer>\s*({NUMBER_RE})\s+to\s+({NUMBER_RE})", text, flags=re.IGNORECASE)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    if not all(math.isfinite(x) for x in (a, b)):
        return None
    a, b = max(0.0, min(duration, a)), max(0.0, min(duration, b))
    return (a, b) if b > a else None


def make_reward(text: str, duration: float, positives: list[float]):
    interval = parse_answer(text, duration)
    if interval is None:
        return -0.25, {"valid": False, "coverage": 0.0, "length": 0.0, "start": None, "end": None}
    a, b = interval
    coverage = sum(a <= t < b for t in positives) / max(1, len(positives))
    length = (b - a) / max(duration, 1e-6)
    reward = 0.75 * coverage - 0.20 * length
    return reward, {"valid": True, "coverage": coverage, "length": length, "start": a, "end": b}


def interval_anchor(positives: list[float], duration: float):
    if not positives:
        return None
    a = max(0.0, min(positives) - 1.0)
    b = min(duration, max(positives) + 1.0)
    return (a, b) if b > a else None


def anchor_text(positives: list[float], duration: float):
    interval = interval_anchor(positives, duration)
    if interval is None:
        return None
    a, b = interval
    return f"<answer> {a:.3f} to {b:.3f} </answer>"


def load_rows(path: Path, context_dir: Path, limit: int, split: str = "train"):
    rows, seen = [], set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != split or not row.get("gt_frame_ids"):
            continue
        key = row.get("request_id") or row.get("video_id")
        if key in seen:
            continue
        seen.add(key)
        p = Path(row.get("context_path", ""))
        if not p.is_file():
            p = context_dir / Path(row["context_path"]).name
        if p.is_file():
            row["_context_path"] = str(p)
            rows.append(row)
        if len(rows) >= limit:
            break
    if not rows:
        raise RuntimeError("no complete observed-positive context rows")
    return rows


def balanced_row_schedule(rows):
    """Make deterministic one-row-per-source cycles.

    The old run consumed manifest order and overrepresented a few sources,
    which made reward drift and template collapse hard to interpret.
    """
    groups = OrderedDict()
    for row in rows:
        groups.setdefault(row.get("source_group") or row.get("video_id"), []).append(row)
    names = sorted(groups)
    schedule = []
    for offset in range(max(len(v) for v in groups.values())):
        for name in names:
            if offset < len(groups[name]):
                schedule.append(groups[name][offset])
    return schedule, groups


def context_batch(processor, row, device):
    from PIL import Image

    meta_path = Path(row["_context_path"]).with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    frames = np.load(row["_context_path"], allow_pickle=False)["rgb"]
    h, w = frames.shape[1:3]
    scale = 640.0 / max(w, h)
    rw = max(32, round(w * scale / 32) * 32)
    rh = max(32, round(h * scale / 32) * 32)
    if (rw, rh) != (w, h):
        frames = np.stack([np.asarray(Image.fromarray(x).resize((rw, rh), Image.Resampling.BILINEAR)) for x in frames])
    mapping = meta["mapping"]
    t0 = float(mapping[0]["source_timestamp_sec"])
    times = [float(x["source_timestamp_sec"]) - t0 for x in mapping]
    duration = max(1.0, float(times[-1] - times[0] + 1.0))
    vm = {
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
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    batch = processor(text=[text], videos=[frames], video_metadata=[vm], do_sample_frames=False, do_resize=False, return_tensors="pt")
    batch = batch.to(device)
    wanted = set(int(x) for x in row["gt_frame_ids"])
    positives = [t for item, t in zip(mapping, times) if int(item["original_frame_id"]) in wanted]
    if not positives:
        raise RuntimeError(f"frame-id mapping lost all positives for {row.get('request_id')}")
    return batch, duration, sorted(positives)


def expand_media_batch(batch, n):
    """Expand one processed video into n parallel rows.

    Qwen's video tensor is flattened over patches, so media tensors need a
    concatenated copy while token and mask tensors get a batch dimension. The
    model still performs the visual tower n times, but one batched CUDA call
    replaces n serialized calls and keeps the policy exactly identical.
    """
    out = {}
    for key, value in batch.items():
        if key == "pixel_values_videos":
            out[key] = value.repeat((n, 1))
        elif key == "video_grid_thw":
            out[key] = value.repeat((n, 1))
        elif value.ndim > 0 and value.shape[0] == 1:
            out[key] = value.expand((n,) + tuple(value.shape[1:])).contiguous()
        else:
            out[key] = value
    return out


def response_logprobs_batch(model, processor, batch, texts, device, grad, max_batch=8):
    """Score variable-length responses in parallel, preserving per-row sums."""
    if not texts:
        return [], []
    result, token_counts = [], []
    prompt_ids = batch["input_ids"][0]
    prompt_len = int(prompt_ids.shape[0])
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    for start in range(0, len(texts), max_batch):
        part = texts[start:start + max_batch]
        encoded = [processor.tokenizer(t, add_special_tokens=False, return_tensors="pt").input_ids[0].to(device) for t in part]
        max_len = max(int(x.numel()) for x in encoded)
        n = len(encoded)
        values = expand_media_batch(batch, n)
        full = torch.full((n, prompt_len + max_len), int(pad_id), dtype=prompt_ids.dtype, device=device)
        full[:, :prompt_len] = prompt_ids.unsqueeze(0)
        attention = torch.zeros_like(full)
        attention[:, :prompt_len] = 1
        mm_types = torch.zeros_like(full)
        if "mm_token_type_ids" in batch:
            mm_types[:, :prompt_len] = batch["mm_token_type_ids"][0].unsqueeze(0)
        for i, ids in enumerate(encoded):
            length = int(ids.numel())
            full[i, prompt_len:prompt_len + length] = ids
            attention[i, :prompt_len + length] = 1
        values["input_ids"] = full
        values["attention_mask"] = attention
        if "mm_token_type_ids" in batch:
            values["mm_token_type_ids"] = mm_types
        cm = torch.enable_grad() if grad else torch.no_grad()
        with cm, torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**values, use_cache=False, logits_to_keep=max_len + 1)
            logits = out.logits[:, :-1, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            for i, ids in enumerate(encoded):
                length = int(ids.numel())
                values_i = logp[i, :length].gather(-1, ids.unsqueeze(-1)).squeeze(-1).sum()
                result.append(values_i)
                token_counts.append(length)
    return result, token_counts


def generate_texts(model, processor, batch, n, do_sample):
    values = expand_media_batch(batch, n)
    kwargs = {"do_sample": do_sample, "max_new_tokens": 48, "use_cache": True}
    if do_sample:
        kwargs.update({"temperature": 0.7, "top_p": 0.9})
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_ids = model.generate(**values, **kwargs)
    prompt_len = batch["input_ids"].shape[1]
    return processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)


def safe_mean(values):
    return float(np.mean(values)) if values else None


def safe_std(values):
    return float(np.std(values)) if values else None


def mode_fraction(values):
    if not values:
        return None
    counts = {}
    for value in values:
        key = json.dumps(value, sort_keys=True) if isinstance(value, (tuple, list, dict)) else str(value)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values()) / len(values)


def normalize_template(raw):
    return re.sub(r"\s+", " ", re.sub(NUMBER_RE, "<NUM>", raw.lower())).strip()


def output_stats(samples):
    raws = [x["raw"] for x in samples]
    intervals = [(round(x["detail"]["start"], 2), round(x["detail"]["end"], 2)) for x in samples if x["detail"]["valid"]]
    templates = [normalize_template(x) for x in raws]
    lengths = [x["detail"]["length"] for x in samples]
    coverage = [x["detail"]["coverage"] for x in samples]
    return {
        "raw_unique_rate": len(set(raws)) / max(1, len(raws)),
        "raw_mode_fraction": mode_fraction(raws),
        "template_unique_rate": len(set(templates)) / max(1, len(templates)),
        "template_mode_fraction": mode_fraction(templates),
        "interval_unique_rate": len(set(intervals)) / max(1, len(intervals)),
        "interval_mode_fraction": mode_fraction(intervals),
        "start_mean": safe_mean([x[0] for x in intervals]),
        "start_std": safe_std([x[0] for x in intervals]),
        "end_mean": safe_mean([x[1] for x in intervals]),
        "end_std": safe_std([x[1] for x in intervals]),
        "length_mean": safe_mean(lengths),
        "length_std": safe_std(lengths),
        "coverage_mean": safe_mean(coverage),
        "coverage_std": safe_std(coverage),
    }


def main():
    global torch
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--package-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--context-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=96)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--forward-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261021)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--ce-coef", type=float, default=0.25)
    args = ap.parse_args()
    root, out = Path(args.package_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "method"))
    from compact_model import load_compact

    device = "cuda:0"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    base = load_compact(args.model)
    targets = [f"model.language_model.layers.{i}.self_attn.{p}" for i in LAYERS for p in ("q_proj", "o_proj")]
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=targets))
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    rows = load_rows(Path(args.manifest), Path(args.context_dir), args.rows)
    schedule, groups = balanced_row_schedule(rows)
    (out / "split_manifest.json").write_text(json.dumps({"split": "train", "rows": len(rows), "source_groups": {k: [r.get("request_id") for r in v] for k, v in groups.items()}, "source_group_count": len(groups), "previously_consumed_development": True}, ensure_ascii=False, indent=2))
    (out / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))
    records = []
    start = time.monotonic()
    first_reward = previous_reward = None
    first_grad = previous_grad = None
    recent_intervals = deque(maxlen=64)
    recent_raws = deque(maxlen=64)
    for step in range(1, args.steps + 1):
        row = schedule[(step - 1) % len(schedule)]
        batch, duration, positives = context_batch(processor, row, device)
        gt_raw = anchor_text(positives, duration)
        model.eval()
        with model.disable_adapter():
            greedy_raw = generate_texts(model, processor, batch, 1, do_sample=False)[0]
        greedy_reward, greedy_detail = make_reward(greedy_raw, duration, positives)

        # One batched rollout replaces K serialized generate calls.  The
        # generated text is the same policy and sampling distribution.
        raws = generate_texts(model, processor, batch, args.samples, do_sample=True)
        response_texts = [raw + processor.tokenizer.eos_token for raw in raws]
        old_values, token_counts = response_logprobs_batch(
            model, processor, batch, response_texts, device, False, args.forward_batch
        )
        with model.disable_adapter():
            ref_values, _ = response_logprobs_batch(
                model, processor, batch, response_texts, device, False, args.forward_batch
            )
        samples = []
        for raw, old, ref, tok in zip(raws, old_values, ref_values, token_counts):
            reward, detail = make_reward(raw, duration, positives)
            samples.append({"kind": "sample", "raw": raw, "reward": reward, "detail": detail,
                            "old_logp": float(old.detach()), "ref_logp": float(ref.detach()), "tokens": tok})

        controls = [{"kind": "greedy", "raw": greedy_raw, "reward": greedy_reward, "detail": greedy_detail}]
        if gt_raw is not None:
            gt_reward, gt_detail = make_reward(gt_raw, duration, positives)
            controls.append({"kind": "gt_anchor", "raw": gt_raw, "reward": gt_reward, "detail": gt_detail})
        all_rewards = [x["reward"] for x in samples] + [x["reward"] for x in controls]
        rewards = torch.tensor(all_rewards, device=device, dtype=torch.float32)
        reward_std = float(rewards.std(unbiased=False).detach())
        if reward_std > 1e-6:
            adv_values = torch.clamp((rewards[:len(samples)] - rewards.mean()) / (reward_std + 1e-4), -3.0, 3.0)
        else:
            adv_values = torch.zeros(len(samples), device=device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        before = [p.detach().clone() for p in trainable]
        pg_losses, kl_terms = [], []
        new_texts = response_texts + ([gt_raw + processor.tokenizer.eos_token] if gt_raw is not None else [])
        new_values, new_token_counts = response_logprobs_batch(
            model, processor, batch, new_texts, device, True, args.forward_batch
        )
        new_sample_values = new_values[:len(samples)]
        for advantage, item, new, tok in zip(adv_values, samples, new_sample_values, token_counts):
            ratio = torch.exp(torch.clamp(new - item["old_logp"], -20.0, 20.0))
            clipped = torch.clamp(ratio, 0.8, 1.2)
            pg_losses.append(-torch.minimum(ratio * advantage.detach(), clipped * advantage.detach()) / max(1, tok))
            kl_terms.append((new - item["ref_logp"]) / max(1, tok))
        pg_loss = torch.stack(pg_losses).mean() if pg_losses else torch.zeros((), device=device)
        kl_loss = torch.stack(kl_terms).mean() if kl_terms else torch.zeros((), device=device)
        ce_loss = torch.zeros((), device=device)
        ce_tokens = 0
        if gt_raw is not None:
            gt_new = new_values[-1]
            ce_tokens = new_token_counts[-1]
            ce_loss = -gt_new / max(1, ce_tokens)
        loss = pg_loss + args.kl_coef * kl_loss + args.ce_coef * ce_loss
        loss.backward()
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
        grad_norm = float(grad_norm_tensor.detach())
        grad_sq = grad_abs = 0.0
        grad_max = 0.0
        grad_numel = grad_nonzero = 0
        for p in trainable:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            grad_sq += float((g * g).sum())
            grad_abs += float(g.abs().sum())
            grad_max = max(grad_max, float(g.abs().max()))
            grad_numel += g.numel()
            grad_nonzero += int((g != 0).sum())
        optimizer.step()
        after = [p.detach() for p in trainable]
        before_l2 = math.sqrt(sum(float((p.float() * p.float()).sum()) for p in before))
        delta_l2 = math.sqrt(sum(float(((p.float() - q.float()) ** 2).sum()) for p, q in zip(after, before)))
        param_l2 = math.sqrt(sum(float((p.float() * p.float()).sum()) for p in after))

        sample_stats = output_stats(samples)
        reward_values = [x["reward"] for x in samples]
        mean_reward = safe_mean(reward_values)
        greedy_coverage = greedy_detail["coverage"]
        recent_intervals.extend(
            (round(x["detail"]["start"], 2), round(x["detail"]["end"], 2))
            for x in samples if x["detail"]["valid"]
        )
        recent_raws.extend(x["raw"] for x in samples)
        recent_interval_mode = mode_fraction(list(recent_intervals))
        recent_raw_mode = mode_fraction(list(recent_raws))
        record = {
            "step": step, "request_id": row.get("request_id"), "source_group": row.get("source_group"),
            "positive_times": positives, "duration": duration, "mean_reward": mean_reward,
            "reward_std": safe_std(reward_values), "reward_min": min(reward_values), "reward_max": max(reward_values),
            "reward_group_with_controls_std": reward_std,
            "reward_delta_prev": None if previous_reward is None else mean_reward - previous_reward,
            "reward_delta_first": None if first_reward is None else mean_reward - first_reward,
            "reward_delta_vs_greedy": mean_reward - greedy_reward,
            "reward_ratio_vs_greedy": mean_reward / max(abs(greedy_reward), 1e-6),
            "advantage_std": float(adv_values.std(unbiased=False).detach()), "greedy_reward": greedy_reward,
            "gt_anchor_reward": controls[-1]["reward"] if gt_raw is not None else None,
            "greedy_coverage": greedy_coverage,
            "coverage_delta_vs_greedy": (sample_stats["coverage_mean"] or 0.0) - greedy_coverage,
            "valid_rate": float(np.mean([x["detail"]["valid"] for x in samples])), "loss": float(loss.detach()),
            "pg_loss": float(pg_loss.detach()), "kl_loss": float(kl_loss.detach()), "ce_loss": float(ce_loss.detach()),
            "grad_norm": grad_norm, "grad_norm_relative_first": None if first_grad is None else grad_norm / max(first_grad, 1e-12),
            "grad_norm_delta_prev": None if previous_grad is None else grad_norm - previous_grad,
            "grad_l2_after_clip": math.sqrt(grad_sq), "grad_abs_mean": grad_abs / max(1, grad_numel),
            "grad_max": grad_max, "grad_nonzero_rate": grad_nonzero / max(1, grad_numel),
            "param_l2": param_l2, "param_delta_l2": delta_l2, "param_delta_relative": delta_l2 / max(before_l2, 1e-12),
            "ce_anchor_tokens": ce_tokens, "seconds": time.monotonic() - start, "output_stats": sample_stats,
            "recent_interval_mode_fraction": recent_interval_mode,
            "recent_raw_mode_fraction": recent_raw_mode,
            "recent_interval_unique_rate": len(set(recent_intervals)) / max(1, len(recent_intervals)),
            "recent_raw_unique_rate": len(set(recent_raws)) / max(1, len(recent_raws)),
            "controls": controls, "samples": samples,
        }
        records.append(record)
        if first_reward is None:
            first_reward = mean_reward
        previous_reward = mean_reward
        if first_grad is None:
            first_grad = grad_norm
        previous_grad = grad_norm
        (out / "progress.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
        (out / "metrics.json").write_text(json.dumps({"rows": len(rows), "source_groups": len(groups), "steps": step, "samples": args.samples, "records": records, "official_score": None}, ensure_ascii=False, indent=2))
        if step % 16 == 0:
            ck = out / f"checkpoint_{step}" / "adapter"
            ck.parent.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ck, safe_serialization=True, save_embedding_layers=False, selected_adapters=["default"])
        print("RL_MONITOR", json.dumps({"step": step, "source": row.get("source_group"), "reward": mean_reward, "reward_vs_greedy": record["reward_delta_vs_greedy"], "reward_delta": record["reward_delta_prev"], "grad": grad_norm, "grad_rel": record["grad_norm_relative_first"], "interval_unique": sample_stats["interval_unique_rate"], "interval_mode": sample_stats["interval_mode_fraction"], "recent_interval_mode": recent_interval_mode, "raw_mode": sample_stats["raw_mode_fraction"], "coverage": sample_stats["coverage_mean"]}), flush=True)

    model.save_pretrained(out / "adapter", safe_serialization=True, save_embedding_layers=False, selected_adapters=["default"])


if __name__ == "__main__":
    main()
