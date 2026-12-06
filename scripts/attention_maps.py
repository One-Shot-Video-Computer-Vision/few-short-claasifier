#!/usr/bin/env python
"""[CLS] attention-map figures (Task 1, role A).

CLAUDE.md section 6 gives role A "attention-map figures". These are the
qualitative half of the report: a number says model C scores higher, an
attention map shows *why* -- whether fine-tuning on video moved the model's
attention onto the animal instead of the background.

This is not decoration. Person 4's REPORT.md finding 1 is that ~90% of nearest
neighbours share the query's camera, i.e. these features describe the
background. If video fine-tuning works at all, it should be visible here as
attention moving off the vegetation and onto the animal. If model C's maps look
identical to model A's, that is a real result and belongs in the report.

Why the heads are shown separately: DoRA finds objects from the [CLS] attention
of its k best heads (the paper's k=3), so the per-head panels are the thing its
method actually operates on. Different heads specialise, and the mean over
heads can wash that out.

  # one model, a few validation images
  python scripts/attention_maps.py --models A_dino_imagenet --names A --n 4

  # the before/after pair for the report
  python scripts/attention_maps.py \
      --models A_dino_imagenet checkpoints/C_run1/checkpoint.pth \
      --names A C --n 6
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvdora.features import load_backbone

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def pick_images(args):
    """Explicit paths, a directory, or one image per species from a split."""
    if args.images:
        out = []
        for item in args.images:
            if os.path.isdir(item):
                out.extend(sorted(
                    os.path.join(item, f) for f in os.listdir(item)
                    if f.lower().endswith(IMG_EXT)))
            else:
                out.append(item)
        return out[:args.n] if args.n else out

    # Default: one image per species from the manifest, so the figure covers
    # the classes rather than whatever happened to sort first. Validation
    # split, to keep the test set untouched even for a picture.
    rows = [r for r in csv.DictReader(open(args.manifest, encoding="utf-8"))
            if r["split"] == args.split]
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (r["species"], r["image_id"])):
        if r["species"] in seen:
            continue
        p = os.path.join(args.image_root, r["split"], r["species"],
                         r["file_name"].replace("/", "_"))
        if os.path.exists(p):
            seen.add(r["species"])
            out.append(p)
    return out[:args.n] if args.n else out


def build_transform(image_size, patch_size):
    from torchvision import transforms
    size = (image_size // patch_size) * patch_size      # must tile exactly
    return size, transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


@torch.no_grad()
def cls_attention(model, tensor, patch_size):
    """[CLS] attention of the last block, one map per head, upsampled to pixels.

    Returns float32 [heads, H, W], each map normalised to [0, 1] on its own so
    heads stay comparable in the figure.
    """
    device = next(model.parameters()).device
    x = tensor.unsqueeze(0).to(device)
    attn = model.get_last_selfattention(x)              # [1, heads, N+1, N+1]
    n_heads = attn.shape[1]
    h = x.shape[-2] // patch_size
    w = x.shape[-1] // patch_size

    # row 0 is the [CLS] query; drop its self-attention column, keep the patches
    maps = attn[0, :, 0, 1:].reshape(n_heads, h, w)
    maps = F.interpolate(maps.unsqueeze(0), scale_factor=patch_size,
                         mode="nearest")[0]
    maps = maps.float().cpu().numpy()
    for i in range(n_heads):
        lo, hi = maps[i].min(), maps[i].max()
        maps[i] = (maps[i] - lo) / (hi - lo + 1e-8)
    return maps


def denormalise(tensor):
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]
    return np.clip(tensor.numpy() * std + mean, 0, 1).transpose(1, 2, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--images", nargs="*", default=None,
                    help="image files or a directory; default picks one "
                         "validation image per species")
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--image-root", default="data/cct_images")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=6, help="0 = all")
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--out-dir", default="outputs/figures")
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = pick_images(args)
    if not paths:
        sys.exit("no images found -- pass --images, or run "
                 "scripts/download_cct_images.py for the default selection")
    size, transform = build_transform(args.image_size, args.patch_size)
    tensors = [transform(Image.open(p).convert("RGB")) for p in paths]
    labels = [os.path.basename(os.path.dirname(p)) for p in paths]
    print(f"{len(paths)} images at {size}x{size} "
          f"({size // args.patch_size}x{size // args.patch_size} patches)")

    os.makedirs(args.out_dir, exist_ok=True)
    names = args.names or [os.path.splitext(os.path.basename(m))[0]
                           for m in args.models]
    means = {}

    for spec, name in zip(args.models, names):
        model = load_backbone(spec, patch_size=args.patch_size)
        model.eval()
        all_maps = [cls_attention(model, t, args.patch_size) for t in tensors]
        n_heads = all_maps[0].shape[0]
        means[name] = [m.mean(0) for m in all_maps]

        # rows = images, cols = original + mean over heads + each head
        ncol = 2 + n_heads
        fig, axes = plt.subplots(len(paths), ncol,
                                 figsize=(1.7 * ncol, 1.75 * len(paths)),
                                 squeeze=False)
        for i, (t, maps) in enumerate(zip(tensors, all_maps)):
            axes[i][0].imshow(denormalise(t))
            axes[i][0].set_ylabel(labels[i], fontsize=8)
            axes[i][1].imshow(maps.mean(0), cmap="inferno")
            for j in range(n_heads):
                axes[i][2 + j].imshow(maps[j], cmap="inferno")
            for ax in axes[i]:
                ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                axes[i][0].set_title("image", fontsize=8)
                axes[i][1].set_title("mean", fontsize=8)
                for j in range(n_heads):
                    axes[i][2 + j].set_title(f"head {j}", fontsize=8)
        fig.suptitle(f"[CLS] attention, last block -- {name}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        dest = os.path.join(args.out_dir, f"attention_{name}.png")
        fig.savefig(dest, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {dest}  ({n_heads} heads)")

        del model
        torch.cuda.empty_cache()

    # The figure the report needs: the same images, one column per model.
    if len(names) > 1:
        ncol = 1 + len(names)
        fig, axes = plt.subplots(len(paths), ncol,
                                 figsize=(2.1 * ncol, 2.0 * len(paths)),
                                 squeeze=False)
        for i, t in enumerate(tensors):
            axes[i][0].imshow(denormalise(t))
            axes[i][0].set_ylabel(labels[i], fontsize=9)
            for j, name in enumerate(names):
                axes[i][1 + j].imshow(means[name][i], cmap="inferno")
            for ax in axes[i]:
                ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                axes[i][0].set_title("image", fontsize=9)
                for j, name in enumerate(names):
                    axes[i][1 + j].set_title(name, fontsize=9)
        fig.suptitle("[CLS] attention, mean over heads", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        dest = os.path.join(args.out_dir, "attention_compare.png")
        fig.savefig(dest, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {dest}")

    print("Read these against REPORT.md finding 1: if fine-tuning helped, "
          "attention should sit on the animal, not the background.")


if __name__ == "__main__":
    main()
