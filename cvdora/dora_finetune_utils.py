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


def init_from_full(student, teacher, dino_loss, path: str, verbose: bool = True):
    """Load student, teacher and the DINO centre from a FULL checkpoint.

    This is stage 2 of a head-warmup (LP-FT) run. Stage 1 trains only the
    projection head on a completely frozen backbone; stage 2 continues from it
    with part of the backbone unfrozen.

    Neither existing path can do that:
      * --pretrained_weights is backbone-only by design (strip_backbone_state
        drops head.*), so it would throw the warmed-up head away;
      * auto-resume would also restore the optimizer, the epoch counter and
        hence stage 1's schedules, so stage 2 would finish immediately.

    Keys are normalised for DDP, because main.py saves student.state_dict()
    through a DistributedDataParallel wrapper ("module." prefix) and
    teacher.state_dict() without one.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for which, model in (("student", student), ("teacher", teacher)):
        if not isinstance(ck.get(which), dict):
            raise RuntimeError(
                f"init_from_full: {path} has no '{which}' state dict; it is not "
                f"a DoRA training checkpoint (keys: {sorted(ck)[:8]})")
        sd = {(k[len("module."):] if k.startswith("module.") else k): v
              for k, v in ck[which].items()}
        target = model.module if hasattr(model, "module") else model
        missing, unexpected = target.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(
                f"init_from_full: {len(missing)} weights missing for {which}; "
                f"refusing to continue from a partly-random model. First few: "
                f"{list(missing)[:6]}")
        if verbose:
            print(f"[init_from_full] {which}: {len(sd)} tensors loaded, "
                  f"{len(unexpected)} ignored", flush=True)
    if dino_loss is not None and isinstance(ck.get("dino_loss"), dict):
        dino_loss.load_state_dict(ck["dino_loss"])
        if verbose:
            print("[init_from_full] dino_loss centre carried over", flush=True)
    if verbose:
        print(f"[init_from_full] {path}: stage 1 ended after epoch "
              f"{ck.get('epoch', '?')}; optimizer, epoch and schedules are "
              f"fresh", flush=True)
