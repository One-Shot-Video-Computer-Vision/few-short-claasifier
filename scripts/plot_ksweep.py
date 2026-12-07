#!/usr/bin/env python3
"""Plot k-NN macro accuracy against k for every checkpoint in a results JSON.

Reads what `scripts/knn_sanity.py --out <file>` wrote and draws one line per
model. The point of the figure is robustness, not accuracy: if model A sits
above every C line at every k, then "fine-tuning did not help" is not an
artefact of having picked k=10 and k=20.

The nine series are not nine categories. A is the reference the others are
measured against, so it gets a text ink and a heavier line, while C@0..C@last
are ordered by training epoch and so take one hue stepped light to dark -- a
sequential encoding, which is what an ordered quantity needs. Hues are never
cycled and no series is a generated colour.

Usage:
    python scripts/plot_ksweep.py                         # defaults below
    python scripts/plot_ksweep.py --metric micro --dark
"""
import argparse
import json
import os
import re
import sys

# Light surface, from the project's palette reference. The blue ordinal ramp is
# clipped to the steps that clear 2:1 against the surface they sit on: on light
# nothing lighter than step 250, on dark nothing darker than step 600.
LIGHT = dict(
    surface="#ffffff", text="#191919", muted="#666666", grid="#e8e8e8",
    ramp=["#84b9f3", "#6aabf1", "#519ced", "#338ced",
          "#257de0", "#2370cd", "#1b64be", "#1757ac"])
DARK = dict(
    surface="#191919", text="#efefef", muted="#9c9c9c", grid="#383838",
    # reversed: on a dark surface a later epoch has to get LIGHTER to stay legible
    ramp=["#1757ac", "#1b64be", "#2370cd", "#257de0",
          "#338ced", "#6aabf1", "#9dc8f7", "#b6d5f8"])


def epoch_of(name):
    """Sort key: A first, then C by epoch, with C@last at the end."""
    if name == "A":
        return (0, -1)
    if name.endswith("last"):
        return (1, 10 ** 6)
    m = re.search(r"(\d+)", name)
    return (1, int(m.group(1)) if m else 0)


def load(path, metric):
    with open(path) as fh:
        d = json.load(fh)
    models = d.get("models") or {}
    if not models:
        sys.exit(f"{path} has no models: was it written by knn_sanity.py --out?")
    series = {}
    for name, body in models.items():
        ks = body.get("k") or {}
        pts = sorted((int(k), v[metric] * 100) for k, v in ks.items()
                     if metric in v)
        if len(pts) < 2:
            print(f"  skipping {name}: only {len(pts)} k value(s) -- a sweep "
                  f"needs at least two", file=sys.stderr)
            continue
        series[name] = pts
    if not series:
        sys.exit(f"no model in {path} has two or more k values to plot")
    return d, series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results/knn_ksweep.json")
    ap.add_argument("--out", default="outputs/figures/knn_ksweep.png")
    ap.add_argument("--metric", default="macro", choices=["macro", "micro"])
    ap.add_argument("--dark", action="store_true", help="dark-surface version")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.results):
        sys.exit(f"no such file: {args.results}\n"
                 f"produce it with:  python scripts/knn_sanity.py "
                 f"--models ... --k 1 2 3 ... --out {args.results}")

    meta, series = load(args.results, args.metric)
    names = sorted(series, key=epoch_of)
    pal = DARK if args.dark else LIGHT

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 5.0), facecolor=pal["surface"])
    ax.set_facecolor(pal["surface"])

    # chance, recessive: a reference level, not a series
    chance = meta.get("chance")
    if chance:
        ax.axhline(chance * 100, color=pal["muted"], lw=1,
                   ls=(0, (4, 3)), zorder=1)
        ax.annotate(f"chance {chance * 100:.1f}%", xy=(0.995, chance * 100),
                    xycoords=("axes fraction", "data"), ha="right", va="bottom",
                    fontsize=8, color=pal["muted"])

    cs = [n for n in names if n != "A"]
    ramp = pal["ramp"]
    # The legend carries identity for the ramp; one direct label on the
    # reference line is enough, and nine would collide with each other.
    label_these = {"A"} if "A" in series else {names[-1]}

    handles = []
    for i, name in enumerate(names):
        pts = series[name]
        xs = [k for k, _ in pts]
        ys = [v for _, v in pts]
        if name == "A":
            colour, lw, z = pal["text"], 2.6, 5
        else:
            # step through the ramp by position, so epoch order is readable
            idx = round(i - 1 if len(cs) == 1 else
                        (i - 1) * (len(ramp) - 1) / max(1, len(cs) - 1))
            colour, lw, z = ramp[min(idx, len(ramp) - 1)], 2.0, 3
        line, = ax.plot(xs, ys, color=colour, lw=lw, zorder=z,
                        solid_capstyle="round", label=name)
        handles.append(line)
        if name in label_these:
            ax.annotate(name, xy=(xs[-1], ys[-1]), xycoords="data",
                        xytext=(-4, 8), textcoords="offset points",
                        ha="right", va="bottom", fontsize=10, color=colour,
                        fontweight="bold", zorder=6)

    ax.set_xlabel("k (nearest neighbours)", fontsize=9.5, color=pal["text"])
    ax.set_ylabel(f"top-1 {args.metric} accuracy  (%)", fontsize=9.5,
                  color=pal["text"])
    title = args.title or (
        f"k-NN {args.metric} accuracy vs k, {meta.get('split', '?')} cameras")
    ax.set_title(title, fontsize=11.5, color=pal["text"], loc="left", pad=26)

    sub = (f"{meta.get('bank', '?')} bank / {meta.get('query', '?')} query "
           f"images, {meta.get('n_classes', '?')} classes, "
           f"{meta.get('bank_per_class', '?')} per class in the bank")
    ax.annotate(sub, xy=(0, 1.015), xycoords="axes fraction", fontsize=8.5,
                color=pal["muted"], ha="left", va="bottom")

    ax.grid(True, color=pal["grid"], lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(pal["grid"])
    ax.tick_params(colors=pal["muted"], labelsize=8.5)

    # identity is never colour-alone: a legend is always present for >=2 series
    if len(names) > 1:
        leg = ax.legend(handles=handles, labels=names, loc="upper left",
                        bbox_to_anchor=(1.015, 1.0), frameon=False,
                        fontsize=9, labelcolor=pal["text"], handlelength=1.8,
                        borderaxespad=0, labelspacing=0.55)
        leg.set_zorder(7)

    fig.subplots_adjust(right=0.86)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor=pal["surface"],
                bbox_inches="tight")
    print(f"wrote {args.out}  ({len(names)} series, "
          f"k={min(k for k, _ in series[names[0]])}"
          f"..{max(k for k, _ in series[names[0]])})")

    # the table view, so the figure is never the only way to read the numbers
    ks = [k for k, _ in series[names[0]]]
    show = [k for k in ks if k in (1, 5, 10, 20, 30, 40, 50) or k == ks[-1]]
    print()
    print(f"{'model':10s}" + "".join(f"{'k=%d' % k:>8s}" for k in show)
          + f"{'best k':>9s}")
    for name in names:
        d = dict(series[name])
        bk, bv = max(series[name], key=lambda t: t[1])
        print(f"{name:10s}" + "".join(
            f"{d[k]:7.1f}%" if k in d else f"{'-':>8s}" for k in show)
            + f"{bk:6d} ({bv:.1f}%)".rjust(9))


if __name__ == "__main__":
    main()
