#!/usr/bin/env python3
"""How degenerate are a checkpoint's features? Reads knn_sanity.py's cache.

A self-supervised run can drive its loss down by finding a shortcut -- mapping
every input to a few directions that satisfy the objective and carry no
content. That is representation collapse, and it is invisible in the loss
curve, which only looks better as it happens. These three numbers see it:

  effective rank   participation ratio of the covariance spectrum. The number
                   of dimensions the features actually use. A 384-dim encoder
                   that uses 300 is healthy; one that uses 5 has collapsed.
  mean cos         average cosine similarity between random pairs of DIFFERENT
                   images. Near 0 means they point in unrelated directions;
                   near 1 means every image looks the same to the model.
  dim std          spread of per-dimension standard deviations, as a ratio to
                   the mean. A few dimensions carrying everything shows here.

It needs no checkpoint and no GPU: knn_sanity.py already wrote the features.
"""
import argparse
import glob
import os
import sys

import numpy as np


def effective_rank(x):
    """Participation ratio: (sum l)^2 / sum l^2 over covariance eigenvalues.

    Equals d for a perfect sphere and 1 when a single direction holds
    everything, so it reads directly as "dimensions actually in use".
    """
    xc = x - x.mean(0, keepdims=True)
    # eigenvalues of the covariance, via the Gram matrix when that is smaller
    cov = (xc.T @ xc) / max(1, len(xc) - 1)
    lam = np.linalg.eigvalsh(cov)
    lam = np.clip(lam, 0, None)
    s = lam.sum()
    return float(s * s / (lam @ lam)) if s > 0 else 0.0


def mean_pair_cos(x, n_pairs, rng):
    xn = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    i = rng.integers(0, len(xn), n_pairs)
    j = rng.integers(0, len(xn), n_pairs)
    keep = i != j
    return float((xn[i[keep]] * xn[j[keep]]).sum(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-dir", default="outputs/features")
    ap.add_argument("--pairs", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.feature_dir, "*_val.npz")))
    if not files:
        sys.exit(f"no *_val.npz in {args.feature_dir}\n"
                 f"run scripts/knn_sanity.py first -- it writes them")

    def order(path):
        n = os.path.basename(path)[:-len("_val.npz")]
        if n == "A":
            return (0, -1)
        if n.endswith("last"):
            return (1, 10 ** 6)
        digits = "".join(c for c in n if c.isdigit())
        return (1, int(digits) if digits else 0)

    rng = np.random.default_rng(args.seed)
    print(f"{'model':10s}{'n':>7s}{'dim':>6s}{'eff.rank':>10s}"
          f"{'mean cos':>10s}{'dim std/mean':>14s}")
    print("-" * 57)
    ordered = sorted(files, key=order)
    base_name = os.path.basename(ordered[0])[:-len("_val.npz")]
    base = None
    for path in ordered:
        name = os.path.basename(path)[:-len("_val.npz")]
        x = np.load(path, allow_pickle=True)["feats"].astype(np.float64)
        er = effective_rank(x)
        mc = mean_pair_cos(x, args.pairs, rng)
        sd = x.std(0)
        ratio = float(sd.std() / sd.mean()) if sd.mean() > 0 else float("nan")
        if base is None:
            base = er
        rel = (f"  {er / base * 100:3.0f}% of {base_name}"
               if base and name != base_name else "")
        print(f"{name:10s}{len(x):7d}{x.shape[1]:6d}{er:10.1f}"
              f"{mc:10.3f}{ratio:14.2f}{rel}")

    print()
    print("effective rank: how many of the dimensions carry information.")
    print("mean cos near 0 = images point in unrelated directions; near 1 =")
    print("  the encoder maps everything to roughly the same place.")
    print("A big drop against A is collapse, and the loss curve cannot show it.")


if __name__ == "__main__":
    main()
