"""Merge one selected temporal LoRA into a fresh compact-base directory."""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-root", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(args.package_root) / "method"))
    from compact_model import load_compact
    from peft import PeftModel
    base = load_compact(args.base)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model = model.merge_and_unload()
    assert not any("lora_" in n for n, _ in model.named_parameters())
    out = Path(args.out)
    out.mkdir(parents=False, exist_ok=False)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
    # ``save_pretrained`` writes model config and shards but does not reliably
    # carry the processor/tokenizer sidecars from a local compact directory.
    # Copy them explicitly so the merged directory is directly loadable by
    # AutoProcessor in a fresh offline inference process.
    for name in (
        "BASE_SOURCE.json", "LICENSE", "NOTICE", "REVISION", "chat_template.jinja",
        "generation_config.json", "processor_config.json", "tokenizer.json",
        "tokenizer_config.json",
    ):
        source = Path(args.base) / name
        target = out / name
        if source.is_file() and not target.exists():
            target.write_bytes(source.read_bytes())
    params = sum(p.numel() for p in model.parameters())
    buffers = sum(p.numel() for p in model.buffers())
    (out / "MERGE_METADATA.json").write_text(json.dumps({
        "base": str(args.base), "adapter": str(args.adapter),
        "parameters": params, "buffers": buffers,
        "merged_no_lora_parameters": True, "official_score": None,
    }, indent=2))
    print(json.dumps({"parameters": params, "buffers": buffers, "total": params + buffers}))


if __name__ == "__main__":
    main()
