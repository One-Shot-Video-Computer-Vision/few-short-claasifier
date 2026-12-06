"""Helpers the DoRA fine-tuning patch needs, kept out of main.py.

Copied into a DoRA checkout as `dora_finetune_utils.py` by scripts/patch_dora.py.
"""
from __future__ import annotations

import torch


def strip_backbone_state(sd: dict) -> dict:
    """Extract a plain ViT backbone state dict from any DINO/DoRA checkpoint."""
    for key in ("teacher", "student", "state_dict", "model"):
        if key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    out = {}
    for k, v in sd.items():
        for prefix in ("module.", "backbone.", "0.", "encoder."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        if k.startswith("head.") or k.startswith("last_layer."):
            continue        # projection heads are re-initialised on purpose
        out[k] = v
    return out


def init_from_backbone(student_vit, teacher_vit, path: str, verbose: bool = True):
    """Initialise student and teacher ViTs from a released backbone checkpoint.

    DoRA's main.py has no --pretrained_weights: it only auto-resumes from
    <output_dir>/checkpoint.pth, which must be a FULL checkpoint. The released
    DoRA/DINO weights are backbone-only, so fine-tuning from them needs this.

    The DINO/DoRA projection heads are deliberately NOT loaded (the releases do
    not contain them); they start fresh, which is why a warmup is still needed.
    """
    sd = strip_backbone_state(torch.load(path, map_location="cpu", weights_only=False))
    report = {}
    for name, model in (("student", student_vit), ("teacher", teacher_vit)):
        missing, unexpected = model.load_state_dict(sd, strict=False)
        real_missing = [k for k in missing if not k.startswith("head.")]
        report[name] = (real_missing, unexpected)
        if real_missing:
            raise RuntimeError(
                f"init_from_backbone: {len(real_missing)} weights missing for "
                f"{name}; refusing to train from a partly-random backbone. "
                f"First few: {real_missing[:6]}")
    if verbose:
        un = report["student"][1]
        print(f"[init_from_backbone] loaded {path} into student+teacher "
              f"({len(sd)} tensors, {len(un)} ignored)", flush=True)
    return report
