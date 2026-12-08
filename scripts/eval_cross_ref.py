#!/usr/bin/env python
"""Cross-dataset one-shot: register species from ENA24, classify Caltech queries.

Every number in the project so far registers a species from a Caltech photo and
queries other Caltech cameras, so the shift is camera-to-camera inside one
project in California. This measures the deployment case instead: the reference
library comes from somewhere else entirely -- ENA24, the same eleven species
photographed in eastern North America by a different group, with different
cameras, vegetation and infrared hardware.

ENA24 also ships bounding boxes, which Caltech's label file does not, so the
reference can be cropped to the animal. That matters because person 4's E4
measured near -> near at 39.3% against 25.8-28.0% for the other three cells at
k=5: a reference in which the animal is large is worth about 11 pp. Cropping
makes every reference "near" by construction, and this script separates that
gain from the cost of crossing datasets by building both styles.

Reference styles:
  full  the whole ENA24 frame, like a Caltech reference
  crop  the bounding box with --pad margin, a clean portrait of the animal

Queries, prototype rule and episode structure are person 4's, the pipeline of
record: their test_candidate images, l2n(mean(l2n(f))), and their transform.

  python scripts/eval_cross_ref.py --models A= C=ckpt/C_backbone.pth
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))       # person 4's modules


def build_variants(manifest, img_dir, out_dir, pad):
    """Write the two reference styles as JPEGs. Returns rows with their paths."""
    rows = [r for r in csv.DictReader(open(manifest, encoding="utf-8"))]
    for style in ("full", "crop"):
        os.makedirs(os.path.join(out_dir, style), exist_ok=True)
    kept, missing = [], 0
    for r in rows:
        src = os.path.join(img_dir, r["file_name"])
        if not os.path.exists(src):
            missing += 1
            continue
        with Image.open(src) as im:
            im = im.convert("RGB")
            full = os.path.join(out_dir, "full", r["file_name"])
            if not os.path.exists(full):
                im.save(full, "JPEG", quality=92)
            x, y = float(r["bbox_x"]), float(r["bbox_y"])
            bw, bh = float(r["bbox_w"]), float(r["bbox_h"])
            # Pad the box by a fraction of its longer side, so the crop keeps a
            # little context instead of cutting the animal at the fur line.
            m = pad * max(bw, bh)
            box = (max(0, x - m), max(0, y - m),
                   min(im.width, x + bw + m), min(im.height, y + bh + m))
            crop = os.path.join(out_dir, "crop", r["file_name"])
            if not os.path.exists(crop):
                im.crop(tuple(int(v) for v in box)).save(crop, "JPEG", quality=92)
        r["path_full"] = full
        r["path_crop"] = crop
        kept.append(r)
    if missing:
        print("  !! %d reference images not downloaded, skipped" % missing)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="NAME=  for model A (torch.hub), NAME=path for a "
                         "checkpoint, e.g. C=/content/C_backbone.pth")
    ap.add_argument("--manifest", default="outputs/testset/ena24_refs.csv")
    ap.add_argument("--ena24-images", default="data/ena24/images")
    ap.add_argument("--work", default="data/ena24/refs")
    ap.add_argument("--p4-run", default="main")
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="outputs/results/cross_ref.csv")
    a = ap.parse_args()

    from common import CLASSES, l2n, load_index, feat_path       # noqa: E402
    from extract import extract_paths, load_extractor            # noqa: E402
    from protonet import build_prototypes, predict               # noqa: E402

    print("building the two reference styles ...")
    refs = build_variants(a.manifest, a.ena24_images, a.work, a.pad)
    classes = sorted(set(r["species"] for r in refs))
    if set(classes) != set(CLASSES):
        print("  note: ENA24 pool covers %d of the %d project classes"
              % (len(classes), len(CLASSES)))
    print("  %d references over %d classes" % (len(refs), len(classes)))

    index = load_index(a.p4_run)
    qmask = index.test_candidate.astype(str) == "True"
    qlab = list(index.label[qmask])
    qrow = np.where(qmask.values)[0]
    print("  %d Caltech queries (person 4's test_candidate split)" % len(qrow))

    # Fixed episodes, shared by every model and every reference style, so all
    # the comparisons below are paired.
    rng = np.random.default_rng(a.seed)
    by_cls = {c: [i for i, r in enumerate(refs) if r["species"] == c]
              for c in classes}
    kmax = max(a.k)
    short = {c: len(v) for c, v in by_cls.items() if len(v) < kmax}
    if short:
        sys.exit("fewer than k=%d references for: %s" % (kmax, short))
    episodes = [{c: rng.permutation(by_cls[c])[:kmax] for c in classes}
                for _ in range(a.episodes)]

    out = []
    for spec in a.models:
        name, _, ckpt = spec.partition("=")
        ext = "A" if not ckpt else "C"      # any checkpoint slot builds a ViT-S/16
        print("\n=== %s ===" % name)
        model, device = load_extractor(ext, ckpt or None)

        # Caltech query features: reuse what src/extract.py already wrote when
        # it is there, so this script cannot disagree with the main table.
        cache = feat_path(a.p4_run, {"A": "A"}.get(name, name))
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            QF = l2n(z["feats"].astype(np.float32))[qrow]
            print("  queries from the existing cache %s" % os.path.basename(cache))
        else:
            QF = extract_paths([os.path.join("data", "images", f)
                                for f in index.file_name[qmask]],
                               model, device, a.batch, a.workers, "queries")
            print("  queries extracted fresh (no cache for %s)" % name)

        for style in ("full", "crop"):
            RF = extract_paths([r["path_" + style] for r in refs],
                               model, device, a.batch, a.workers,
                               "refs/" + style)
            for k in a.k:
                accs = []
                for ep in episodes:
                    ids = [i for c in classes for i in ep[c][:k]]
                    S = RF[ids]
                    S_lab = [refs[i]["species"] for i in ids]
                    P = build_prototypes(S, S_lab, classes)
                    pred = predict(QF, P, classes, topk=1)[0][:, 0]
                    accs.append(float(np.mean(pred == np.array(qlab))))
                m, s = 100 * np.mean(accs), 100 * np.std(accs)
                out.append(dict(model=name, ref=style, k=k,
                                acc_mean=round(m, 2), acc_std=round(s, 2),
                                n_query=len(qrow), n_ref_per_class=k))
                print("  %-4s ref=%-4s k=%-2d  %5.1f +/- %.1f" % (name, style, k, m, s))
        del model

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("\nwrote " + a.out)

    print("\nENA24 reference vs the project's own Caltech reference")
    print("(Caltech-reference numbers, person 4's table: A 20.5 / 34.7 / 38.1)")
    hdr = "%-5s %-5s" % ("model", "ref") + "".join("%9s" % ("k=%d" % k) for k in a.k)
    print(hdr)
    for name in [s.partition("=")[0] for s in a.models]:
        for style in ("full", "crop"):
            row = "%-5s %-5s" % (name, style)
            for k in a.k:
                v = [r for r in out if r["model"] == name and r["ref"] == style
                     and r["k"] == k]
                row += "%9.1f" % (v[0]["acc_mean"] if v else float("nan"))
            print(row)


if __name__ == "__main__":
    main()
