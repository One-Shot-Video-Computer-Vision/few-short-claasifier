"""Step 7: t-SNE of candidate test-set features, one panel per extractor.

Two figures: coloured by species, and coloured by day/night (infrared). Stars are
the class prototypes built from all support images. Every panel uses PCA to 50
dimensions, then t-SNE with the same perplexity and seed.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from common import CLASSES, available_extractors, ext_name, load_feats, load_index, run_dir
from protonet import build_prototypes

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
          "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#000080"]


def embed(F, test_mask, support_mask, labels, seed, perplexity):
    P = build_prototypes(F[support_mask], labels[support_mask], CLASSES)
    X = np.concatenate([F[test_mask], P])
    X = PCA(n_components=min(50, *X.shape), random_state=seed).fit_transform(X)
    Y = TSNE(perplexity=perplexity, init="pca", random_state=seed).fit_transform(X)
    return Y[:-len(CLASSES)], Y[-len(CLASSES):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--perplexity", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ext", nargs="+", help="extractor IDs to plot (default: all with features)")
    args = ap.parse_args()

    index = load_index(args.run)
    exts = args.ext or available_extractors(args.run)
    test, sup = index.test_candidate.to_numpy(), index.support.to_numpy()
    labels, night = index.label.to_numpy(), index.night.to_numpy()

    emb = {e: embed(load_feats(args.run, e, index), test, sup, labels, args.seed, args.perplexity) for e in exts}

    cols = min(4, len(exts))  # with crops, each row holds two whole/crop pairs
    rows = int(np.ceil(len(exts) / cols))
    for mode in ("species", "daynight"):
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows), squeeze=False)
        for ax, e in zip(axes.flat, exts):
            Y, P = emb[e]
            if mode == "species":
                for c, col in zip(CLASSES, COLORS):
                    m = labels[test] == c
                    ax.scatter(Y[m, 0], Y[m, 1], s=7, color=col, alpha=0.7, label=c)
            else:
                for is_night, col, name in ((False, "#e0a030", "day"), (True, "#3d4d74", "night")):
                    m = night[test] == is_night
                    ax.scatter(Y[m, 0], Y[m, 1], s=7, color=col, alpha=0.6, label=name)
            ax.scatter(P[:, 0], P[:, 1], marker="*", s=260, c=COLORS, edgecolors="black", linewidths=0.8,
                       label="prototype")
            ax.set_title(f"{e}: {ext_name(e)}", fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
        for ax in axes.flat[len(exts):]:
            ax.axis("off")
        handles, names = axes.flat[0].get_legend_handles_labels()
        leg = fig.legend(handles, names, loc="lower center", ncol=min(len(names), 12), fontsize=9)
        for h in leg.legend_handles:
            h.set_sizes([40])
        fig.suptitle(f"t-SNE of candidate test-set features, coloured by {'species' if mode == 'species' else 'day/night'}")
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
        path = run_dir(args.run) / "results" / f"tsne_{mode}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
