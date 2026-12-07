#!/usr/bin/env python
"""k-NN sanity check for choosing a fine-tuning checkpoint (Task 1, role A).

CLAUDE.md section 6 gives role A a "k-NN sanity check per checkpoint (on
validation split only)". This is that script. It answers one question: of the
checkpoints a fine-tuning run produced, which one has the best features?

Why k-NN and not the one-shot classifier:
  * one-shot top-1 has a std of 3-4 points because everything depends on which
    single reference photo is drawn, so it cannot rank two checkpoints that sit
    a point apart. k-NN uses every bank image, so it is far steadier.
  * it is the protocol DINO and DoRA report, so the numbers are comparable to
    the papers (DoRA 33.8 vs DINO 29.9 k-NN on their benchmark).

Four rules this script enforces rather than trusts. Each of the last three was
added after the naive version produced a number that looked plausible and was
meaningless:

  1. **Validation split only.** CLAUDE.md: "Never tune on the test set."
     Picking a checkpoint by test-set accuracy *is* tuning on the test set. The
     validation cameras are disjoint from the reference and query cameras, so
     using it costs nothing and keeps the headline number honest.

  2. **Camera-disjoint bank and query.** Person 4's REPORT.md finding 1: ~90% of
     nearest neighbours share the query's camera, so these features encode
     background more than animal. If bank and query shared cameras this check
     would mostly measure camera memorisation, and would happily promote a
     checkpoint that merely got better at recognising backgrounds.

  3. **Balance images, not cameras.** Splitting each species' cameras in half
     does NOT split its images in half: cameras contribute wildly unequal
     counts. Doing that here gave cat 150 bank / 0 query images and deer 149/1,
     so two classes were untested while coyote (22 bank / 128 query) scored
     0.8%. The resulting 13.0% measured the split, not the features. Cameras are
     now assigned largest-first to whichever side holds fewer images.

  4. **Macro accuracy is the headline.** Micro (plain) accuracy is dominated by
     whichever class got the most query images, so it rewards a checkpoint for
     doing well on one big class. Macro averages the per-class accuracies and
     cannot be gamed that way. The bank is also subsampled to an equal number of
     images per class, so no class dominates the neighbour pool.

  python scripts/knn_sanity.py --models A_dino_imagenet --names A
  python scripts/knn_sanity.py --models checkpoints/C_run1/checkpoint.pth \
      checkpoints/C_run1/epoch10.pth --names C_ep15 C_ep10
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvdora.features import load_backbone, extract_features


def load_manifest(path, image_root, split):
    """Manifest rows of one split whose image is actually on disk."""
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["split"] != split:
            continue
        p = os.path.join(image_root, r["split"], r["species"],
                         r["file_name"].replace("/", "_"))
        if os.path.exists(p):
            r["path"] = p
            rows.append(r)
    return rows


def camera_split(rows, min_per_side):
    """Split each species' cameras into a bank side and a query side.

    Camera-disjoint (rule 2) and balanced by image count (rule 3): within a
    species, cameras go largest-first to whichever side currently holds fewer
    images. A species is dropped only if a side still ends up under
    min_per_side, and dropped species are named in the report.

    Returns (bank_rows, query_rows, dropped) where dropped maps species -> why.
    """
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        counts[r["species"]][r["location"]] += 1

    bank_cams, dropped = set(), {}
    for species in sorted(counts):
        cams = sorted(counts[species].items(), key=lambda kv: (-kv[1], kv[0]))
        if len(cams) < 2:
            dropped[species] = f"only {len(cams)} camera, cannot split"
            continue
        n_bank = n_query = 0
        chosen = set()
        for cam, n in cams:
            if n_bank <= n_query:
                chosen.add(cam)
                n_bank += n
            else:
                n_query += n
        if min(n_bank, n_query) < min_per_side:
            dropped[species] = (f"{n_bank} bank / {n_query} query images, "
                                f"under --min-per-side {min_per_side}")
            continue
        bank_cams.update(chosen)

    bank = [r for r in rows
            if r["species"] not in dropped and r["location"] in bank_cams]
    query = [r for r in rows
             if r["species"] not in dropped and r["location"] not in bank_cams]
    return bank, query, dropped


def subsample_bank(bank, per_class, seed):
    """Cut the bank to an equal number of images per class (rule 4).

    per_class=0 means use the smallest class's bank size, so every class is
    represented equally without throwing away more than necessary.
    """
    by_species = defaultdict(list)
    for i, r in enumerate(bank):
        by_species[r["species"]].append(i)
    if per_class <= 0:
        per_class = min(len(v) for v in by_species.values())

    rng = np.random.default_rng(seed)
    keep = []
    for species in sorted(by_species):
        idx = by_species[species]
        if len(idx) > per_class:
            idx = [idx[i] for i in rng.permutation(len(idx))[:per_class]]
        keep.extend(idx)
    return [bank[i] for i in sorted(keep)], per_class


def knn_predict(bank_feats, bank_labels, query_feats, k, temp):
    """Weighted k-NN, the DINO protocol.

    extract_features already L2-normalises, so a dot product is the cosine
    similarity. Each of the k nearest bank images votes for its class with
    weight exp(sim / temp): a close neighbour counts for far more than a
    distant one.
    """
    classes = sorted(set(bank_labels))
    cls_index = {c: i for i, c in enumerate(classes)}
    bank_idx = np.array([cls_index[c] for c in bank_labels])
    k = min(k, len(bank_labels))

    preds = []
    for start in range(0, len(query_feats), 256):
        sim = query_feats[start:start + 256] @ bank_feats.T
        top = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(sim.shape[0])[:, None]
        w = np.exp(sim[rows, top] / temp)
        votes = np.zeros((sim.shape[0], len(classes)))
        np.add.at(votes, (rows.repeat(k, axis=1), bank_idx[top]), w)
        preds.extend(classes[i] for i in votes.argmax(1))
    return preds


def scores(preds, labels, mask=None):
    """Micro and macro accuracy, plus per-class, over an optional subset."""
    p, l = np.asarray(preds), np.asarray(labels)
    if mask is not None:
        p, l = p[mask], l[mask]
    if len(l) == 0:
        return {"micro": float("nan"), "macro": float("nan"), "n": 0,
                "per_class": {}}
    per_class = {}
    for species in sorted(set(labels)):
        m = l == species
        per_class[species] = {
            "acc": float((p[m] == l[m]).mean()) if m.any() else float("nan"),
            "n": int(m.sum())}
    accs = [v["acc"] for v in per_class.values() if v["n"] > 0]
    return {"micro": float((p == l).mean()),
            "macro": float(np.mean(accs)) if accs else float("nan"),
            "n": int(len(l)), "per_class": per_class}


def features_for(spec, name, paths, feature_dir, batch_size, num_workers, refresh):
    """Reuse run_eval.py's cache when it covers these paths, else cache our own."""
    shared = os.path.join(feature_dir, f"{name}.npz")
    if os.path.exists(shared) and not refresh:
        z = np.load(shared, allow_pickle=True)
        have = {p: i for i, p in enumerate(list(z["paths"]))}
        if all(p in have for p in paths):
            print(f"[{name}] reusing cached features from {shared}")
            return z["feats"][[have[p] for p in paths]]

    own = os.path.join(feature_dir, f"{name}_val.npz")
    if os.path.exists(own) and not refresh:
        z = np.load(own, allow_pickle=True)
        if list(z["paths"]) == paths:
            print(f"[{name}] reusing cached features from {own}")
            return z["feats"]

    model = load_backbone(spec)
    print(f"[{name}] extracting {len(paths)} validation features ...", flush=True)
    feats = extract_features(model, paths, batch_size=batch_size,
                             num_workers=num_workers, progress_every=500)
    # np.savez will not create the directory, and outputs/features is
    # gitignored, so a fresh clone has none. On Colab that turned 20 minutes
    # of feature extraction into FileNotFoundError at the moment of writing.
    os.makedirs(feature_dir, exist_ok=True)
    np.savez(own, feats=feats, paths=np.array(paths))
    del model
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--image-root", default="data/cct_images")
    ap.add_argument("--models", nargs="+", required=True,
                    help="registry keys or paths to .pth checkpoints")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--allow-other-split", action="store_true",
                    help="override the validation-only guard. Never use this "
                         "for checkpoint selection: see CLAUDE.md section 5.")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--temp", type=float, default=0.07, help="DINO default")
    ap.add_argument("--min-per-side", type=int, default=10,
                    help="drop a species with fewer bank or query images")
    ap.add_argument("--bank-per-class", type=int, default=0,
                    help="images per class in the bank; 0 = the smallest class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feature-dir", default="outputs/features")
    ap.add_argument("--out", default="outputs/results/knn_sanity.json")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=min(8, (os.cpu_count() or 2)))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    if args.split != "validation" and not args.allow_other_split:
        sys.exit(f"refusing to run on split={args.split!r}. Checkpoint selection "
                 "must use the validation split, or it is tuning on the test "
                 "set (CLAUDE.md section 5). Pass --allow-other-split to override.")

    rows = load_manifest(args.manifest, args.image_root, args.split)
    if not rows:
        sys.exit(f"no {args.split} images found under {args.image_root} -- "
                 "run scripts/download_cct_images.py first")

    bank, query, dropped = camera_split(rows, args.min_per_side)
    if not bank or not query:
        sys.exit("camera split left nothing to score")
    bank, per_class = subsample_bank(bank, args.bank_per_class, args.seed)

    bank_cams = {r["location"] for r in bank}
    query_cams = {r["location"] for r in query}
    assert not (bank_cams & query_cams), "bank and query share a camera"

    bank_labels = [r["species"] for r in bank]
    query_labels = [r["species"] for r in query]
    n_classes = len(set(bank_labels))
    chance = 1.0 / n_classes

    print(f"split={args.split}: {len(rows)} images, "
          f"{len({r['location'] for r in rows})} cameras")
    print(f"  bank  {len(bank):5d} images, {len(bank_cams):3d} cameras "
          f"({per_class} per class)")
    print(f"  query {len(query):5d} images, {len(query_cams):3d} cameras")
    for species, why in dropped.items():
        print(f"  DROPPED {species}: {why}")
    print(f"  {n_classes} classes, chance = {chance * 100:.1f}%")
    thin = sorted((s, sum(1 for r in query if r["species"] == s))
                  for s in set(query_labels))
    print("  query images per class: "
          + ", ".join(f"{s}={n}" for s, n in thin))

    is_night = np.array([r["night_by_time"] == "1" for r in query])
    is_day = np.array([r["night_by_time"] == "0" for r in query])

    names = args.names or [os.path.splitext(os.path.basename(m))[0]
                           for m in args.models]
    paths = [r["path"] for r in bank] + [r["path"] for r in query]

    out = {"split": args.split, "seed": args.seed, "n_classes": n_classes,
           "chance": chance, "bank": len(bank), "query": len(query),
           "bank_per_class": per_class,
           "bank_cameras": len(bank_cams), "query_cameras": len(query_cams),
           "dropped_species": dropped,
           "query_per_class": dict(thin), "models": {}}

    for spec, name in zip(args.models, names):
        feats = features_for(spec, name, paths, args.feature_dir,
                             args.batch_size, args.num_workers, args.refresh)
        bf, qf = feats[:len(bank)], feats[len(bank):]

        out["models"][name] = {"spec": spec, "k": {}}
        for k in args.k:
            preds = knn_predict(bf, bank_labels, qf, k, args.temp)
            s = scores(preds, query_labels)
            s["day"] = scores(preds, query_labels, is_day)
            s["night"] = scores(preds, query_labels, is_night)
            for cell in ("day", "night"):
                s[cell].pop("per_class", None)
            out["models"][name]["k"][str(k)] = s
            print(f"[{name}] k={k:3d}  macro {s['macro'] * 100:5.1f}%  "
                  f"micro {s['micro'] * 100:5.1f}%  "
                  f"day {s['day']['macro'] * 100:5.1f}% (n={s['day']['n']})  "
                  f"night {s['night']['macro'] * 100:5.1f}% (n={s['night']['n']})")

    print()
    print("=" * 66)
    print(f"{'checkpoint':22s}" + "".join(
        f"{'k=%d macro' % k:>14s}" for k in args.k))
    print("-" * 66)
    best = None
    for name, d in out["models"].items():
        line = f"{name:22s}"
        for k in args.k:
            line += f"{d['k'][str(k)]['macro'] * 100:13.1f}%"
        print(line)
        m = d["k"][str(args.k[0])]["macro"]
        if best is None or m > best[1]:
            best = (name, m)
    print("=" * 66)
    print(f"chance = {chance * 100:.1f}%, {n_classes} classes. Macro top-1 is "
          "the number to compare.")
    if best and len(out["models"]) > 1:
        print(f"best at k={args.k[0]}: {best[0]} ({best[1] * 100:.1f}%)")
    print("Day/night is confounded with species (CLAUDE.md section 5), so read "
          "those two columns as a hint, not a result.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
