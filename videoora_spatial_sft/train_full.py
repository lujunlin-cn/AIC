"""Full-data retrain of one geometry adapter (arm a or b).

Derived from portrait_fix_20261021/train.py with:
- data root supplied at runtime (full LIVE-YT-VC build),
- configurable batch (per-sample accumulation, same math as the original /4),
- deterministic online augmentation: horizontal flip (label-preserving) +
  photometric jitter (brightness/contrast/saturation +-10%, geometry untouched),
- arm b trains on the TRANSPOSED view (PIL TRANSPOSE); its y label equals the
  original x center per-mille, so no label math changes beyond the stored response,
- warmup proportion preserved from the original recipe (a: 10/240, b: 20/210),
- checkpoints at [steps//2, steps].
"""
from pathlib import Path
import argparse, hashlib, json, math, os, random, re, sys, time
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'method'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', choices=['a', 'b'], required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--verify-base', action='store_true')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--steps', type=int, default=0,
                    help='truncate schedule to steps*batch (default: full schedule)')
    ap.add_argument('--seed', type=int, default=20261023)
    ap.add_argument('--bench', type=int, default=0, help='run N steps then exit')
    ap.add_argument('--no-cpu-offload', action='store_true',
                    help='keep checkpointed activations on GPU (48GB card)')
    ap.add_argument('--no-grad-ckpt', action='store_true',
                    help='disable gradient checkpointing (48GB card)')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--init-a', default=None,
                    help='arm a only: initialize the default LoRA from this '
                         'saved adapter dir (e.g. RAFT continue-from)')
    args = ap.parse_args()
    out = Path(args.out)
    if not args.bench:
        assert not out.exists(), 'Use a fresh training directory'
    out.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    import numpy as np
    from PIL import Image, ImageEnhance
    from torch.nn import functional as F
    from transformers import AutoProcessor
    from model_io import load_bundle, audit_base, sha
    from generation import prompt
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.94)
    if args.verify_base:
        audit_base(args.model)
    model = load_bundle(args.model, train_arm=args.arm)
    if args.init_a:
        assert args.arm == 'a'
        from safetensors.torch import load_file
        sd = load_file(str(Path(args.init_a) / 'adapter_model.safetensors'))
        sd = {k.replace('lora_A.weight', 'lora_A.default.weight')
                 .replace('lora_B.weight', 'lora_B.default.weight'): v
              for k, v in sd.items()}
        state = dict(model.named_parameters())
        assert all(k in state for k in sd), \
            [k for k in sd if k not in state][:5]
        model.load_state_dict(sd, strict=False)
        for k, v in sd.items():
            assert torch.equal(state[k], v.to(device=state[k].device)), k
        print('INIT_A', args.init_a, len(sd), 'tensors verified', flush=True)
    if args.no_grad_ckpt:
        model.gradient_checkpointing_disable()
    model.train()
    model.get_base_model().model.visual.eval()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    data_root = Path(args.data_root)
    examples = json.loads((data_root / ('train_' + args.arm + '.json')).read_text(encoding='utf-8'))
    byid = {v['id']: v for v in examples}
    schedule = json.loads((data_root / ('schedule_' + args.arm + '.json')).read_text())
    batch = args.batch
    if args.steps:
        schedule = schedule[:args.steps * batch]
    steps = len(schedule) // batch
    assert len(schedule) % batch == 0
    warm = max(1, round(steps * (10 / 240 if args.arm == 'a' else 20 / 210)))
    checkpoints = sorted({steps // 2, steps})
    params = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    retained = set(model.get_base_model().lm_head.original_token_ids)

    def portrait_digest():
        h = hashlib.sha256()
        for name, p in model.named_parameters():
            if '.default.' in name:
                h.update(name.encode())
                h.update(p.detach().cpu().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    original = portrait_digest() if args.arm == 'b' else None

    def augment(image, response, ident, pos):
        rng = random.Random(f'{args.seed}:{ident}:{pos}')
        if rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if args.arm == 'a':
                c = json.loads(response)
                c['crop_center'][0] = 1000 - c['crop_center'][0]
                response = json.dumps(c, separators=(',', ':'))
            # arm b: hflip of the transposed view leaves the y label unchanged
        image = ImageEnhance.Brightness(image).enhance(1 + rng.uniform(-.1, .1))
        image = ImageEnhance.Contrast(image).enhance(1 + rng.uniform(-.1, .1))
        image = ImageEnhance.Color(image).enhance(1 + rng.uniform(-.1, .1))
        return image, response

    start = time.monotonic()
    log = (out / 'loss_log.jsonl').open('a', encoding='utf-8')
    run_steps = args.bench or steps
    for step in range(1, run_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for j, ident in enumerate(schedule[(step - 1) * batch:step * batch]):
            pos = (step - 1) * batch + j
            row = byid[ident]
            image_path = data_root / row['image']
            assert sha(image_path) == row['image_sha256'], str(image_path)
            image = Image.open(image_path).convert('RGB')
            if args.arm == 'b':
                image = image.transpose(Image.Transpose.TRANSPOSE)
            W, H = image.size
            image = image.resize((max(32, round(W * 640 / max(W, H) / 32) * 32),
                                  max(32, round(H * 640 / max(W, H) / 32) * 32)))
            image, response = augment(image, row['response'], ident, pos)
            messages = [{'role': 'user', 'content': [{'type': 'image'},
                         {'type': 'text', 'text': prompt(row['ratio'])}]}]
            text = processor.apply_chat_template(messages, tokenize=False,
                     add_generation_prompt=True, enable_thinking=False)
            values = processor(text=[text], images=[image], do_resize=False, return_tensors='pt')
            target = processor.tokenizer(response + processor.tokenizer.eos_token,
                      add_special_tokens=False, return_tensors='pt').input_ids
            assert set(target.flatten().tolist()) <= retained
            for key in ['attention_mask', 'mm_token_type_ids', 'token_type_ids']:
                if key in values:
                    tail = torch.ones_like(target) if key == 'attention_mask' else torch.zeros_like(target)
                    values[key] = torch.cat([values[key], tail], dim=1)
            values['input_ids'] = torch.cat([values['input_ids'], target], dim=1)
            values = values.to('cuda:0')
            target = target.to('cuda:0')
            import contextlib
            off = contextlib.nullcontext() if args.no_cpu_offload else \
                torch.autograd.graph.save_on_cpu(pin_memory=True)
            with off, torch.autocast('cuda', dtype=torch.bfloat16):
                result = model(**values, use_cache=False, logits_to_keep=target.shape[1] + 1)
                loss = F.cross_entropy(result.logits[:, :-1, :].float().flatten(0, 1), target.flatten())
            assert torch.isfinite(loss)
            (loss / batch).backward()
            losses.append(loss.item())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        assert torch.isfinite(norm) and norm > 0
        if step == 1:
            before = [v.detach().cpu().clone() for v in params]
            active = [name for name, p in model.named_parameters() if p.requires_grad
                      and 'lora_B' in name and p.grad is not None and p.grad.abs().sum().item() > 0]
            layers = sorted({int(re.search(r'\.layers\.(\d+)\.', name).group(1)) for name in active})
            assert len(layers) == (32 if args.arm == 'a' else 8), layers
        scale = step / warm if step <= warm else .5 * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))
        for group in optimizer.param_groups:
            group['lr'] = args.lr * scale
        optimizer.step()
        if step == 1:
            changed = sum(not torch.equal(a, b.detach().cpu()) for a, b in zip(before, params))
            assert changed > 0
            (out / 'qualification.json').write_text(json.dumps({
                'passed': True, 'actual_elements': sum(p.numel() for p in model.parameters()) +
                    sum(p.numel() for p in model.buffers()),
                'covered_layers': layers, 'changed_tensors': changed,
                'real_nonzero_gradient': True, 'gradient_norm': norm.item()}, indent=2))
        elapsed = time.monotonic() - start
        print('SFT', args.arm, step, steps, float(np.mean(losses)), flush=True)
        log.write(json.dumps({'step': step, 'loss': float(np.mean(losses)),
                              'seconds': elapsed}) + '\n')
        log.flush()
        (out / 'progress.json').write_text(json.dumps({'step': step, 'total_steps': steps,
                'loss': float(np.mean(losses)), 'seconds': elapsed}))
        if args.bench and step >= args.bench:
            (out / 'bench.json').write_text(json.dumps({
                'steps': step, 'batch': batch, 'seconds': elapsed,
                'seconds_per_sample': elapsed / (step * batch)}, indent=2))
            print('BENCH', elapsed / (step * batch), 's/sample')
            return
        if step in checkpoints:
            folder = out / ('checkpoint_' + str(step))
            if args.arm == 'a':
                folder = folder / 'adapter'
            model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False) \
                if args.arm == 'a' else \
                model.save_pretrained(folder, safe_serialization=True,
                                      save_embedding_layers=False, selected_adapters=['other_geometry'])
            print('CKPT', step, flush=True)
    log.close()
    if original is not None:
        assert portrait_digest() == original
    (out / 'complete.json').write_text(json.dumps({'steps': steps,
        'portrait_adapter_unchanged': args.arm == 'b', 'new_checkpoint_not_officially_scored': True,
        'official_score': None}, indent=2))


if __name__ == '__main__':
    main()
