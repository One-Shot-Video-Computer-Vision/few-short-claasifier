#!/usr/bin/env python
"""Export a trainable DoRA checkpoint as a clean backbone (Task 1, role B).

Role B's last job in CLAUDE.md section 6 is "export weights". A DoRA
`checkpoint.pth` is not what the rest of the team wants:

  * it is ~350 MB, because it carries student *and* teacher *and* the AdamW
    optimizer state, the DINO loss centre and the fp16 scaler;
  * both networks are the DDP-wrapped MultiCropWrapper, so every key is
    `module.backbone.*` or `module.head.*`;
  * it does not say which epoch or which settings produced it, unless you
    know to look inside.

This writes an ~85 MB file holding the ViT weights alone, under plain keys, and
**verifies it loads into a fresh ViT-S/16 with zero missing tensors before
writing it**. A file this script produced is known-good; a file it refused is
one you would otherwise have discovered was broken on someone else's machine.

Teacher or student? The teacher by default. It is the EMA of the student, so it
is smoother and is what DINO and DoRA evaluate; the student is there if you
want to compare.

  python scripts/export_backbone.py --checkpoint checkpoints/C_run1/checkpoint.pth \\
      --out checkpoints/C_dora_wildlife.pth
  python scripts/export_backbone.py --checkpoint ... --out ... --which student
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def clean_keys(state):
    """module.backbone.blocks.0.x -> blocks.0.x, and drop the DINO head."""
    out = {}
    for k, v in state.items():
        name = k
        for prefix in ("module.", "backbone.", "encoder.", "0."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if name.startswith("head.") or name.startswith("last_layer."):
            continue
        out[name] = v
    return out


def describe_args(saved):
    """Pull the settings worth recording from the argparse Namespace."""
    if saved is None:
        return {}
    keep = ("arch", "patch_size", "epochs", "batch_size_per_gpu", "lr",
            "frame_per_clip", "step_between_clips", "windows_per_clip",
            "local_crops_number", "out_dim", "pretrained_weights", "cuts_csv",
            "data_path", "warmup_epochs", "use_fp16", "optimizer",
            "weight_decay", "momentum_teacher", "teacher_temp")
    d = {}
    for k in keep:
        v = getattr(saved, k, None)
        if v is not None:
            d[k] = v
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", default="teacher", choices=["teacher", "student"])
    ap.add_argument("--arch", default="vit_small")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--force", action="store_true",
                    help="write even if verification finds missing weights")
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"no such checkpoint: {args.checkpoint}")

    size_in = os.path.getsize(args.checkpoint) / 1024 ** 2
    print(f"reading {args.checkpoint} ({size_in:.0f} MB)")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    if not isinstance(ckpt, dict) or args.which not in ckpt:
        keys = list(ckpt.keys())[:8] if isinstance(ckpt, dict) else type(ckpt)
        sys.exit(f"no '{args.which}' in the checkpoint. Top-level keys: {keys}")

    epoch = ckpt.get("epoch", "unknown")
    settings = describe_args(ckpt.get("args"))
    print(f"  epoch {epoch}, taking the {args.which} weights")
    if settings:
        print("  run settings recorded in the file:")
        for k in sorted(settings):
            print(f"    {k} = {settings[k]}")

    state = clean_keys(ckpt[args.which])
    print(f"  {len(ckpt[args.which])} tensors -> {len(state)} after dropping "
          "the DINO head and stripping prefixes")

    # ---- verify before writing, not after -------------------------------
    from cvdora.third_party.vision_transformer import __dict__ as vit_dict
    model = vit_dict[args.arch](patch_size=args.patch_size)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing
               if not (m.startswith("head.") or m.startswith("last_layer."))]
    if missing:
        msg = (f"{len(missing)} weights missing from the export, e.g. "
               f"{missing[:5]}. The file would load a partly random model.")
        if not args.force:
            sys.exit("REFUSING TO WRITE: " + msg
                     + "\nPass --force only if you understand why.")
        print("WARNING: " + msg)
    if unexpected:
        print(f"  note: {len(unexpected)} unexpected keys ignored, "
              f"e.g. {unexpected[:3]}")
    print(f"  verified: loads into a fresh {args.arch}/{args.patch_size} "
          f"with {len(missing)} missing tensors")

    payload = {
        "state_dict": state,
        "arch": args.arch,
        "patch_size": args.patch_size,
        "source_checkpoint": os.path.basename(args.checkpoint),
        "which": args.which,
        "epoch": epoch,
        "train_args": settings,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    torch.save(payload, args.out)
    size_out = os.path.getsize(args.out) / 1024 ** 2
    print(f"wrote {args.out} ({size_out:.0f} MB, was {size_in:.0f} MB)")
    print()
    print("Hand this file to person 4:")
    print(f"  .venv/bin/python src/extract.py --ext C --ckpt {args.out}")
    print("Their loader reads 'state_dict', strips module./backbone. and drops "
          "head.*, so this file drops straight in.")


if __name__ == "__main__":
    main()
