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


def load_col(path, col):
    """image_id -> value of one column, from a *_flags.csv. {} if absent."""
    if not path or not os.path.exists(path):
        return {}
    return {r["image_id"]: r[col]
            for r in csv.DictReader(open(path, encoding="utf-8")) if r[col]}


def load_ir(path):
    """image_id -> 'ir' / 'colour', from scripts/tag_ir.py. {} if not built."""
    if not path or not os.path.exists(path):
        return {}
    return {r["image_id"]: ("ir" if r["ir"] == "1" else "colour")
            for r in csv.DictReader(open(path, encoding="utf-8"))}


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
    ap.add_argument("--ir-flags", default="outputs/testset/ir_flags.csv",
                    help="from scripts/tag_ir.py. Used for the day/night axis "
                         "in place of the manifest's night_by_time, which is "
                         "wrong for 49.7%% of the reference pool (measured "
                         "8 Dec 2026). Pass '' to force the timestamp column.")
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
    ap.add_argument("--ref-modality", choices=["any", "colour", "ir"],
                    default="any",
                    help="Which images may be drawn as the single reference. "
                         "One-shot puts no condition on the reference, so an "
                         "infrared reference is a legitimate reference and the "
                         "reference pool being 49.7%% infrared is a FACTOR TO "
                         "STUDY, not a defect. Crossing this with the "
                         "colour/ir split of the queries gives the 2x2 that "
                         "separates a real modality shift (colour reference, "
                         "IR query) from a matched pair (IR reference, IR "
                         "query), which is what section 3 was trying to get at "
                         "by restricting references to daytime. 'any' is the "
                         "main result. Run 'colour' and 'ir' to fill the 2x2.")
    ap.add_argument("--size-flags", default="outputs/testset/size_flags.csv",
                    help="from scripts/tag_size.py: near / far from the LILA "
                         "bounding boxes. This is the axis on which model C's "
                         "fine-tuning data differs most from the test images "
                         "-- MammalNet has the animal close and filling the "
                         "frame -- so it is where C has the best mechanical "
                         "reason to beat A.")
    ap.add_argument("--min-camera-queries", type=int, default=20,
                    help="cameras with at least this many queries get a "
                         "per-camera accuracy. The spread across them measures "
                         "robustness to the deployment site, which is what a "
                         "camera-trap user actually buys: 45 of the 110 query "
                         "cameras clear 20, covering 2,849 of 3,300 queries.")
    ap.add_argument("--classes", nargs="*", default=None,
                    help="Restrict to these species. Needed to make the 2x2 "
                         "comparable: --ref-modality colour has no reference "
                         "for opossum or skunk (30/30 and 26/26 infrared) and "
                         "--ref-modality ir has none for squirrel (0/30), so "
                         "the cells cover different classes unless pinned. "
                         "The 8 classes with both are bobcat cat coyote deer "
                         "dog fox rabbit raccoon.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.feature_dir, exist_ok=True)

    rows = load_manifest(args.manifest, args.image_root)
    ir_flag = load_ir(args.ir_flags)
    if ir_flag:
        n = sum(1 for r in rows if r["image_id"] in ir_flag)
        print(f"day/night from measured infrared: {len(ir_flag)} tagged, "
              f"{n}/{len(rows)} of the images in use")
    else:
        print("!! no ir_flags.csv -- day/night falls back to the timestamp "
              "column, which is wrong for 49.7% of the reference pool. "
              "Run scripts/tag_ir.py first.")
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    print("available images: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_split.items())))

    ref = by_split["reference_candidate"]
    qry = by_split["query"]
    if not ref or not qry:
        sys.exit("missing reference or query images -- run download_cct_images.py first")

    size_flag = load_col(args.size_flags, "size")
    if size_flag:
        n = sum(1 for r in qry if size_flag.get(r["image_id"]) in ("near", "far"))
        print(f"near/far from LILA boxes: {n} queries tagged near or far")
    else:
        print("!! no size_flags.csv -- no near/far axis. "
              "Run scripts/tag_size.py (38 MB download).")

    cnt = defaultdict(int)
    for r in qry:
        cnt[r["location"]] += 1
    big_cams = {c for c, n in cnt.items() if n >= args.min_camera_queries}
    print(f"per-camera: {len(big_cams)}/{len(cnt)} query cameras have "
          f">={args.min_camera_queries} queries, covering "
          f"{sum(cnt[c] for c in big_cams)}/{len(qry)} queries")

    if args.classes:
        want = set(args.classes)
        bad = want - {r["species"] for r in rows}
        if bad:
            sys.exit(f"--classes: not in the test set: {sorted(bad)}")
        ref = [r for r in ref if r["species"] in want]
        qry = [r for r in qry if r["species"] in want]
        print(f"--classes: {len(want)} species, {len(ref)} references, "
              f"{len(qry)} queries")

    if args.ref_modality != "any":
        if not ir_flag:
            sys.exit("--ref-modality needs ir_flags.csv: run scripts/tag_ir.py")
        kept = [r for r in ref
                if ir_flag.get(r["image_id"]) == args.ref_modality]
        lost = sorted({r["species"] for r in ref} - {r["species"] for r in kept})
        print(f"--ref-modality {args.ref_modality}: "
              f"{len(kept)}/{len(ref)} references kept")
        if lost:
            # Not an error: it is the measurement. Some classes simply have no
            # reference of one modality, and that is reportable in itself.
            print(f"   NO {args.ref_modality} reference for: " + ", ".join(lost)
                  + "  -> dropped, with their queries")
            qry = [r for r in qry if r["species"] not in lost]
            print(f"   now {len(qry)} queries over "
                  f"{len({r['species'] for r in qry})} classes")
        ref = kept
        if not ref:
            sys.exit(f"no {args.ref_modality} references at all")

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
        # Day/night comes from the PIXELS when tag_ir.py has been run. The
        # manifest's night_by_time is a timestamp and it is wrong: all 326
        # reference candidates are flagged daytime while 49.7% are infrared,
        # and some cameras store 12:38 AM as hour 12. Reporting a day/night
        # breakdown off that column would be reporting the wrong axis.
        if ir_flag:
            tags = {"daynight": np.array([ir_flag.get(r["image_id"], "")
                                          for r in qry])}
        else:
            tags = {"daynight": np.array(
                ["night" if r["night_by_time"] == "1" else
                 ("day" if r["night_by_time"] == "0" else "") for r in qry])}
        if size_flag:
            tags["size"] = np.array([size_flag.get(r["image_id"], "")
                                     for r in qry])
        if big_cams:
            tags["camera"] = np.array([r["location"] if r["location"] in big_cams
                                       else "" for r in qry])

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
    GROUPS = ["seen", "relative", "unseen"]
    DN = ["colour", "ir"] if ir_flag else ["day", "night"]
    COLS = GROUPS + DN + (["near", "far"] if size_flag else [])
    def tag(res, name, key):
        return res.get("per_tag", {}).get(name, {}).get(key, {}).get("mean",
                                                                float("nan"))
    print(f"{'model':24s}" + "".join(f"{'k=%d'%k:>12s}" for k in args.k)
          + "".join(f"{g:>9s}" for g in COLS)
          + (f"{'cam sd':>9s}{'cam min':>9s}" if big_cams else ""))
    for name, d in summary.items():
        line = f"{name:24s}"
        for k in args.k:
            t = d[f"k{k}"]["top1"]
            line += f"{t['mean']*100:7.1f}+-{t['std']*100:<4.1f}"
        res = d[f"k{args.k[0]}"]
        for key in GROUPS:
            line += f"{res.get('per_group',{}).get(key,{}).get('mean',float('nan'))*100:9.1f}"
        for key in DN:
            line += f"{tag(res,'daynight',key)*100:9.1f}"
        if size_flag:
            for key in ("near", "far"):
                line += f"{tag(res,'size',key)*100:9.1f}"
        if big_cams:
            # Spread across deployment sites, not across reference draws: a
            # model with the same mean but a smaller spread is the better one
            # to deploy at a camera nobody has tested.
            v = [m["mean"] for m in
                 res.get("per_tag", {}).get("camera", {}).values()]
            if v:
                line += f"{np.std(v)*100:9.1f}{min(v)*100:9.1f}"
        print(line)
    print("=" * 74)
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
    print(f"wrote {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
