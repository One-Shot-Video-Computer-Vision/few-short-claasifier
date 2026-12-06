"""Backbone loading and feature extraction. Shared by Tasks 1, 2, 3 and 4.

All four compared models are ViT-S/16, and DoRA uses DINO's vision_transformer.py
verbatim, so ONE architecture and one flexible state-dict loader covers:

  A  = DINO, ImageNet                 (download)
  B  = DoRA, WT-Venice                (download, the main baseline)
  A' = DINO fine-tuned on our frames  (we train)
  C  = DoRA fine-tuned on our clips   (we train, our method)
"""
from __future__ import annotations

import os
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .registry import EMBED_DIM, MODELS
from .third_party import vision_transformer as vits

# DINO's standard evaluation transform. Must be identical for references and
# queries, and for every model, or the comparison is invalid.
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def _clean_state_dict(sd: dict) -> dict:
    """Pull a backbone state dict out of whatever checkpoint shape we were given."""
    for key in ("teacher", "student", "state_dict", "model"):
        if key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    out = {}
    for k, v in sd.items():
        for prefix in ("module.", "backbone.", "0.", "encoder."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        # DINO/DoRA projection heads are not part of the backbone.
        if k.startswith("head.") or k.startswith("last_layer."):
            continue
        out[k] = v
    return out


def load_backbone(spec: str, arch: str = "vit_small", patch_size: int = 16,
                  ckpt_dir: str = "checkpoints", device: str | None = None,
                  verbose: bool = True) -> nn.Module:
    """Load a frozen ViT-S/16.

    `spec` is either a key of MODELS or a path to a .pth checkpoint.
    Returns the model in eval mode with gradients disabled.
    """
    if spec in MODELS:
        cfg = MODELS[spec]
        arch, patch_size = cfg["arch"], cfg["patch_size"]
        path = os.path.join(ckpt_dir, spec + ".pth")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{spec} not downloaded. Run:\n"
                f"  python -I scripts/fetch_checkpoints.py --models {spec}")
    else:
        path = spec
        if not os.path.exists(path):
            raise FileNotFoundError(f"no checkpoint at {path}")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = vits.__dict__[arch](patch_size=patch_size, num_classes=0)

    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = _clean_state_dict(sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)

    real_missing = [k for k in missing if not k.startswith("head.")]
    if real_missing:
        raise RuntimeError(
            f"{spec}: {len(real_missing)} backbone weights missing, refusing to "
            f"run with a partly-random model. First few: {real_missing[:6]}")
    if verbose:
        print(f"loaded {spec}  arch={arch}/{patch_size}  dim={EMBED_DIM[arch]}  "
              f"ignored={len(unexpected)} tensors  device={device}")

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class _ImageList(Dataset):
    def __init__(self, paths: Sequence[str], transform):
        self.paths, self.transform = list(paths), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            return self.transform(im), i


@torch.no_grad()
def extract_features(model: nn.Module, paths: Iterable[str], batch_size: int = 32,
                     num_workers: int = 0, device: str | None = None,
                     transform=None, l2_normalise: bool = True,
                     progress_every: int = 0) -> np.ndarray:
    """Features for `paths`, as float32 [N, 384]. Row order matches `paths`.

    L2-normalised by default, so a dot product IS cosine similarity.
    """
    paths = list(paths)
    if not paths:
        return np.zeros((0, 384), dtype=np.float32)
    device = device or next(model.parameters()).device
    loader = DataLoader(_ImageList(paths, transform or EVAL_TRANSFORM),
                        batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=False)

    feats = None
    seen = 0
    for batch, idx in loader:
        out = model(batch.to(device, non_blocking=True))
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = out.float().cpu()
        if feats is None:
            feats = torch.zeros(len(paths), out.shape[1], dtype=torch.float32)
        feats[idx] = out
        seen += len(idx)
        if progress_every and seen % progress_every < len(idx):
            print(f"  {seen}/{len(paths)}", flush=True)

    if l2_normalise:
        feats = torch.nn.functional.normalize(feats, dim=1, eps=1e-8)
    return feats.numpy().astype(np.float32)
