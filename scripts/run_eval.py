#!/usr/bin/env python
"""Run the one-shot evaluation for one or more backbones (Task 4).

Features are cached per model under outputs/features/, so adding a model later
does not re-extract the others.

  python run_eval.py --models A_dino_imagenet B_dora_venice_300ep
  python run_eval.py --models checkpoints/C_dora_wildlife.pth --name C
"""
import argparse, csv, json, os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvdora.features import load_backbone, extract_features
from cvdora.oneshot import repeated_oneshot, format_report, SPECIES_GROUP


def load_manifest(path, image_root):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        p = os.path.join(image_root, r["split"], r["species"],
                         r["file_name"].replace("/", "_"))
        if os.path.exists(p):
            r["path"] = p
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--image-root", default="data/cct_images")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--out-dir", default="outputs/results")
    ap.add_argument("--feature-dir", default="outputs/features")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    # JPEG decode of full-size camera-trap images is the bottleneck, not the
    # GPU: with num_workers=0 the 3050 sat at 0% while the main process
    # decoded 2048x1494 images serially. Default to parallel decoding.
    ap.add_argument("--num-workers", type=int,
                    default=min(8, (os.cpu_count() or 2)))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.feature_dir, exist_ok=True)

    rows = load_manifest(args.manifest, args.image_root)
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    print("available images: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_split.items())))

    ref = by_split["reference_candidate"]
    qry = by_split["query"]
    if not ref or not qry:
        sys.exit("missing reference or query images -- run download_cct_images.py first")

    paths = [r["path"] for r in rows]
    names = args.names or [os.path.splitext(os.path.basename(m))[0] for m in args.models]

    summary = {}
    for spec, name in zip(args.models, names):
        cache = os.path.join(args.feature_dir, f"{name}.npz")
        if os.path.exists(cache) and not args.refresh:
            z = np.load(cache, allow_pickle=True)
            feats = z["feats"]
            if list(z["paths"]) != paths:
                print(f"[{name}] cache is stale, re-extracting")
                feats = None
        else:
            feats = None

        if feats is None:
            model = load_backbone(spec)
            print(f"[{name}] extracting {len(paths)} features ...", flush=True)
            feats = extract_features(model, paths, batch_size=args.batch_size,
                                     num_workers=args.num_workers,
                                     progress_every=1000)
            np.savez(cache, feats=feats, paths=np.array(paths))
            del model
            import torch; torch.cuda.empty_cache()

        idx = {r["image_id"]: i for i, r in enumerate(rows)}
        ri = [idx[r["image_id"]] for r in ref]
        qi = [idx[r["image_id"]] for r in qry]
        rf, rl = feats[ri], [r["species"] for r in ref]
        qf, ql = feats[qi], [r["species"] for r in qry]
        tags = {"daynight": np.array(
            ["night" if r["night_by_time"] == "1" else
             ("day" if r["night_by_time"] == "0" else "") for r in qry])}

        summary[name] = {}
        for k in args.k:
            res = repeated_oneshot(rf, rl, qf, ql, k=k, n_draws=args.draws,
                                   seed=args.seed, tags=tags)
            res.pop("_draws", None)
            summary[name][f"k{k}"] = res
            print()
            print(format_report(f"{name}  (spec={spec})", res))

        json.dump(summary[name], open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=1)

    # ---- comparison table ---------------------------------------------------
    print("\n" + "=" * 74)
    print(f"{'model':24s}" + "".join(f"{'k=%d'%k:>12s}" for k in args.k)
          + f"{'seen':>9s}{'unseen':>9s}")
    for name, d in summary.items():
        line = f"{name:24s}"
        for k in args.k:
            t = d[f"k{k}"]["top1"]
            line += f"{t['mean']*100:7.1f}+-{t['std']*100:<4.1f}"
        g = d[f"k{args.k[0]}"]["per_group"]
        line += f"{g.get('seen',{}).get('mean',float('nan'))*100:9.1f}"
        line += f"{g.get('unseen',{}).get('mean',float('nan'))*100:9.1f}"
        print(line)
    print("=" * 74)
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
    print(f"wrote {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
