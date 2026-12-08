#!/usr/bin/env python
"""Search every slice of the test set for conditions where one model beats another.

The research question has a negative overall answer, so the useful result is
narrower and more interesting: **is there an environment in which our model is
more accurate than the baseline?** It does not have to work everywhere. This
script answers that by measurement rather than by hypothesis -- it slices the
query set every way the manifest and the flag files allow, and ranks the
slices by how much the challenger beats the baseline.

Two design points make the answer trustworthy:

1. **The draws are paired.** Both models are scored on the SAME 200 random
   reference draws, so the reference-choice noise -- which is +/- 3.1 pp on the
   overall number, large enough to hide any effect we are looking for --
   cancels in the difference. The reported +/- is the standard deviation of the
   per-draw DIFFERENCE, typically several times smaller, and `wins` counts the
   draws in which the challenger came out ahead. A difference whose paired std
   is small and whose win rate is near 100% is real even when each model's own
   error bars overlap completely.

2. **Searching many slices finds differences by chance.** With tens of slices
   examined, the largest difference is biased upward. So the output marks a
   slice as worth quoting only when the paired signal is strong (|mean| at
   least twice the paired std and at least 80% of draws agreeing) and the
   slice holds at least --min-n queries; and the header prints how many slices
   were searched, which is the number a reader needs to judge the rest.

  python scripts/find_edge.py --baseline A --challenger C_ep0
  python scripts/find_edge.py --baseline A --challenger C_ep0 --k 5 --pairs
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvdora.oneshot import SPECIES_GROUP, _unit


def load_flags(path, col):
    if not path or not os.path.exists(path):
        return {}
    return {r["image_id"]: r[col]
            for r in csv.DictReader(open(path, encoding="utf-8")) if r.get(col)}


def load_cache(feature_dir, name):
    p = os.path.join(feature_dir, name + ".npz")
    if not os.path.exists(p):
        sys.exit("no cached features at %s -- run scripts/run_eval.py with "
                 "--names %s first" % (p, name))
    z = np.load(p, allow_pickle=True)
    return z["feats"], [str(x) for x in z["paths"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="A")
    ap.add_argument("--challenger", required=True)
    ap.add_argument("--profile", action="store_true",
                    help="Profile ONE model against ITSELF instead of against "
                         "the baseline: for every slice, how far above or "
                         "below its own overall accuracy does it score? That "
                         "answers 'in which environment is our model unusually "
                         "accurate', which is a different question from 'where "
                         "does it beat A' and is worth asking even when it "
                         "never beats A. Only --challenger is used.")
    ap.add_argument("--feature-dir", default="outputs/features")
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--image-root", default="data/cct_images")
    ap.add_argument("--ir-flags", default="outputs/testset/ir_flags.csv")
    ap.add_argument("--size-flags", default="outputs/testset/size_flags.csv")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0,
                    help="must match the run that built the caches for the "
                         "numbers to line up with the main table")
    ap.add_argument("--classes", nargs="*", default=None,
                    help="Restrict to these species, which is what makes an "
                         "ENVIRONMENT claim clean. The colour/infrared axis is "
                         "confounded with species -- squirrel is 1.3% infrared "
                         "and raccoon 99.7% -- so 'C is better on colour "
                         "images' partly restates 'C is better on squirrel'. "
                         "Restricting to the species that have both modalities "
                         "in quantity (bobcat cat coyote deer rabbit, the five "
                         "CLAUDE.md section 5 names for exactly this reason) "
                         "removes the confound and leaves the environment.")
    ap.add_argument("--min-n", type=int, default=100,
                    help="skip slices with fewer queries than this")
    ap.add_argument("--pairs", action="store_true",
                    help="also search 2-way combinations of the axes")
    ap.add_argument("--out", default="outputs/results/edge.csv")
    a = ap.parse_args()

    # ---- rows, in the same order the caches were written --------------------
    rows = []
    for r in csv.DictReader(open(a.manifest, encoding="utf-8")):
        p = os.path.join(a.image_root, r["split"], r["species"],
                         r["file_name"].replace("/", "_"))
        if os.path.exists(p):
            rows.append(r)
    idx = {r["image_id"]: i for i, r in enumerate(rows)}
    ref = [r for r in rows if r["split"] == "reference_candidate"]
    qry = [r for r in rows if r["split"] == "query"]
    if a.classes:
        want = set(a.classes)
        bad = want - set(r["species"] for r in rows)
        if bad:
            sys.exit("--classes: not in the test set: %s" % sorted(bad))
        ref = [r for r in ref if r["species"] in want]
        qry = [r for r in qry if r["species"] in want]
        print("--classes: %d species" % len(want))
    print("%d references, %d queries" % (len(ref), len(qry)))

    ir = load_flags(a.ir_flags, "ir")
    size = load_flags(a.size_flags, "size")

    feats = {}
    for name in ([a.challenger] if a.profile else [a.baseline, a.challenger]):
        f, paths = load_cache(a.feature_dir, name)
        if len(f) != len(rows):
            sys.exit("cache %s has %d rows, manifest matches %d -- the caches "
                     "were built from a different image set"
                     % (name, len(f), len(rows)))
        feats[name] = _unit(f.astype(np.float32))
    print("features: %s, %d dims"
          % (" and ".join(sorted(feats)), feats[a.challenger].shape[1]))

    ri = np.array([idx[r["image_id"]] for r in ref])
    qi = np.array([idx[r["image_id"]] for r in qry])
    ql = np.array([r["species"] for r in qry])
    rl = np.array([r["species"] for r in ref])

    pool = defaultdict(list)
    for i, lab in enumerate(rl):
        pool[lab].append(i)
    classes = sorted(pool)
    short = {c: len(v) for c, v in pool.items() if len(v) < a.k}
    if short:
        sys.exit("fewer than k=%d references for: %s" % (a.k, short))

    # ---- the slices --------------------------------------------------------
    axes = {
        "class": np.array([r["species"] for r in qry]),
        "group": np.array([SPECIES_GROUP.get(r["species"], "") for r in qry]),
        "camera": np.array([r["location"] for r in qry]),
    }
    if ir:
        axes["modality"] = np.array([ir.get(r["image_id"], "") for r in qry])
        axes["modality"] = np.where(axes["modality"] == "1", "ir",
                           np.where(axes["modality"] == "0", "colour", ""))
    if size:
        axes["size"] = np.array([size.get(r["image_id"], "") for r in qry])

    slices = [("ALL", np.ones(len(qry), bool))]
    for name, vals in axes.items():
        for v in sorted(set(vals) - {""}):
            m = vals == v
            if m.sum() >= a.min_n:
                slices.append(("%s=%s" % (name, v), m))
    if a.pairs:
        keys = [k for k in ("modality", "size", "group", "class") if k in axes]
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1:]:
                for v1 in sorted(set(axes[k1]) - {""}):
                    for v2 in sorted(set(axes[k2]) - {""}):
                        m = (axes[k1] == v1) & (axes[k2] == v2)
                        if m.sum() >= a.min_n:
                            slices.append(("%s=%s & %s=%s" % (k1, v1, k2, v2), m))
    print("searching %d slices (min %d queries each), k=%d, %d paired draws"
          % (len(slices), a.min_n, a.k, a.draws))

    # ---- the paired draws --------------------------------------------------
    rng = np.random.default_rng(a.seed)
    # correct[name] is (draws, queries) of booleans
    correct = {n: np.zeros((a.draws, len(qry)), bool) for n in feats}
    for d in range(a.draws):
        picks = {c: rng.choice(pool[c], size=a.k, replace=False) for c in classes}
        for name, F in feats.items():
            protos = np.stack([_unit(F[ri[picks[c]]].mean(axis=0))
                               for c in classes])
            pred = np.asarray(classes)[(F[qi] @ protos.T).argmax(1)]
            correct[name][d] = pred == ql

    out = []
    all_mask = slices[0][1]
    for label, m in slices:
        n = int(m.sum())
        # In --profile the reference is the model's OWN overall accuracy on the
        # same draw, so the difference says "this environment is easier or
        # harder than average FOR THIS MODEL" with the draw-to-draw noise
        # already removed.
        b = (correct[a.challenger][:, all_mask].mean(1) if a.profile
             else correct[a.baseline][:, m].mean(1))
        c = correct[a.challenger][:, m].mean(1)
        diff = c - b
        sd = float(diff.std())
        wins = float((diff > 0).mean())
        strong = (abs(diff.mean()) >= 2 * sd and max(wins, 1 - wins) >= 0.8
                  and n >= a.min_n)
        out.append(dict(slice=label, n=n,
                        baseline=round(100 * b.mean(), 2),
                        challenger=round(100 * c.mean(), 2),
                        diff=round(100 * diff.mean(), 2),
                        paired_sd=round(100 * sd, 2),
                        win_rate=round(wins, 3),
                        own_sd_baseline=round(100 * b.std(), 2),
                        own_sd_challenger=round(100 * c.std(), 2),
                        strong=int(strong)))

    out.sort(key=lambda r: -r["diff"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    ref_name = "own avg" if a.profile else a.baseline[:8]
    hdr = ("%-34s %6s %8s %8s %9s %8s %6s" %
           ("slice", "n", ref_name, a.challenger[:8], "diff",
            "pair sd", "win%"))
    print()
    if a.profile:
        print("%s  PROFILE of %s: each slice minus its OWN overall accuracy, "
              "same %d draws" % ("=" * 20, a.challenger, a.draws))
    else:
        print("%s  (%s - %s, both on the same %d draws)"
              % ("=" * 20, a.challenger, a.baseline, a.draws))
    print(hdr)
    print("-" * len(hdr))
    for r in out:
        print("%-34s %6d %8.1f %8.1f %+9.2f %8.2f %6.0f%s"
              % (r["slice"], r["n"], r["baseline"], r["challenger"],
                 r["diff"], r["paired_sd"], 100 * r["win_rate"],
                 "  <<<" if r["strong"] and r["diff"] > 0 else ""))
    print("-" * len(hdr))

    won = [r for r in out if r["diff"] > 0 and r["strong"]]
    lost = [r for r in out if r["diff"] < 0 and r["strong"]]
    print()
    if a.profile:
        base = out[[r["slice"] for r in out].index("ALL")]["challenger"]
        print("%s scores %.1f%% overall. It is at its BEST in:"
              % (a.challenger, base))
        for r in won[:8]:
            print("   %-32s %.1f%%  (%+.2f pp, n=%d, %.0f%% of draws)"
                  % (r["slice"], r["challenger"], r["diff"], r["n"],
                     100 * r["win_rate"]))
        if not won:
            print("   nothing strongly above its own average; the largest is "
                  "%s at %+.2f pp (paired sd %.2f)"
                  % (out[0]["slice"], out[0]["diff"], out[0]["paired_sd"]))
        print()
        print("and at its WORST in:")
        for r in lost[-8:][::-1]:
            print("   %-32s %.1f%%  (%+.2f pp, n=%d, %.0f%% of draws)"
                  % (r["slice"], r["challenger"], r["diff"], r["n"],
                     100 * (1 - r["win_rate"])))
        if not lost:
            print("   nothing strongly below it either")
        print()
        print("wrote " + a.out)
        print("Reminder: %d slices were searched, so the extreme ones are "
              "biased away from zero. A slice that is easy for EVERY model is "
              "not a strength of this one -- run without --profile to see "
              "whether the advantage is specific to it." % len(out))
        return
    if won:
        print("%s BEATS %s, strongly, in %d of %d slices:"
              % (a.challenger, a.baseline, len(won), len(out)))
        for r in won:
            print("   %-32s %+.2f pp  (n=%d, %.0f%% of draws)"
                  % (r["slice"], r["diff"], r["n"], 100 * r["win_rate"]))
    else:
        print("no slice where %s strongly beats %s. Largest positive "
              "difference: %s %+0.2f pp, paired sd %.2f, %.0f%% of draws -- "
              "not strong enough to quote."
              % (a.challenger, a.baseline, out[0]["slice"], out[0]["diff"],
                 out[0]["paired_sd"], 100 * out[0]["win_rate"]))
    print("%d slices where it strongly loses." % len(lost))
    print()
    print("wrote " + a.out)
    print("Reminder: %d slices were searched, so the extreme ones are biased "
          "away from zero. Quote the mechanism, not just the maximum."
          % len(out))


if __name__ == "__main__":
    main()
