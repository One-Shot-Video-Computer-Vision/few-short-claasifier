"""Features for the ENA24 reference library, in person 4's pipeline.

The demo's Caltech features come from `src/extract.py`, whose transform is a
plain Resize((224,224)) with ImageNet normalisation -- NOT DINO's
Resize(256)+CenterCrop(224).  A reference computed under a different transform
is not comparable with the queries it would be matched against, so this script
uses person 4's transform exactly and nothing else.

Writes one .npz per model, in the same shape as runs/main/features/feats_*.npz,
so build_demo.py can read both with the same code.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvdora.features import extract_features, load_backbone   # noqa: E402

# person 4's transform, copied from src/extract.py lines 27-29
P4 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=checkpoint, e.g. A=checkpoints/A_dino_imagenet.pth")
    ap.add_argument("--refs-csv", default="outputs/testset/ena24_refs.csv")
    ap.add_argument("--image-dir", default="data/ena24/refs/full")
    ap.add_argument("--out-dir", default="outputs/features")
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.refs_csv, encoding="utf-8")))
    paths, labels, ids = [], [], []
    for r in rows:
        p = os.path.join(a.image_dir, r["file_name"])
        if not os.path.exists(p):
            sys.exit("missing image: %s" % p)
        paths.append(p)
        labels.append(r["species"])
        ids.append(r["image_id"])
    print("%d reference images, %d species, from %s"
          % (len(paths), len(set(labels)), a.image_dir))

    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for spec in a.models:
        name, ckpt = spec.split("=", 1)
        model = load_backbone(ckpt, device=dev)
        f = extract_features(model, paths, batch_size=a.batch_size,
                             device=dev, transform=P4, l2_normalise=True,
                             progress_every=128)
        out = os.path.join(a.out_dir, "ena24_%s.npz" % name)
        np.savez(out, feats=f.astype(np.float32),
                 paths=np.array(paths), labels=np.array(labels),
                 ids=np.array(ids))
        # a sanity check that is cheap and catches a wrong checkpoint: the mean
        # within-species similarity must beat the mean between-species one
        L = np.array(labels)
        same = other = 0.0
        ns = no = 0
        for i in range(0, len(paths), 7):
            s = f @ f[i]
            m = L == L[i]
            m[i] = False
            same += s[m].sum(); ns += m.sum()
            other += s[~m].sum(); no += (~m).sum()
        print("  %-4s -> %s   within-species cos %.3f, across %.3f"
              % (name, out, same / ns, other / no))


if __name__ == "__main__":
    main()
