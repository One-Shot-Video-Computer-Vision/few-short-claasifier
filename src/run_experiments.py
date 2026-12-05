"""Step 6: run E1-E4 for every extractor that has features.

E1/E2  one-shot and few-shot (k = 1, 5, 10) on the candidate test set
E3     day/night 2x2: support from day or night, query from day or night
E4     near/far 2x2: same with box size

Support picks are drawn once (fixed seed) and saved to episodes.json, so every
extractor, including C and D added later, is scored on exactly the same draws.
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import CLASSES, EXTRACTORS, available_extractors, l2n, load_feats, load_index, run_dir
from protonet import build_prototypes, predict, save_bank

KS = [1, 5, 10]
COND_KS = [1, 5]
CONDITIONS = {"E3": ("night", {False: "day", True: "night"}, "e3_query"),
              "E4": ("near", {True: "near", False: "far"}, "e4_query")}


def make_episodes(index, n_episodes, query_per_cell, seed):
    rng = np.random.default_rng(seed)

    def draw(pool, classes, k):
        by_class = {c: sorted(pool[pool.label == c].image_id) for c in classes}
        return [[rng.choice(by_class[c], k, replace=False).tolist() for c in classes]
                for _ in range(n_episodes)]

    sup = index[index.support]
    ep = {"seed": seed, "n_episodes": n_episodes,
          "E12": {"classes": CLASSES,
                  "query": index[index.test_candidate].image_id.tolist(),
                  "support": {str(k): draw(sup, CLASSES, k) for k in KS}}}

    for name, (col, names, role) in CONDITIONS.items():
        q = index[index[role]]
        # Keep classes with enough query images and support images in both cells.
        classes = [c for c in CLASSES if all(
            ((q.label == c) & (q[col] == v)).sum() >= query_per_cell
            and ((sup.label == c) & (sup[col] == v)).sum() >= max(COND_KS)
            for v in names)]
        dropped = [c for c in CLASSES if c not in classes]
        cells = {}
        for v, cond in names.items():
            query = []
            for c in classes:
                ids = sorted(q[(q.label == c) & (q[col] == v)].image_id)
                query += rng.permutation(ids)[:query_per_cell].tolist()
            cells[cond] = {"query": query,
                           "support": {str(k): draw(sup[sup[col] == v], classes, k) for k in COND_KS}}
        ep[name] = {"classes": classes, "dropped": dropped, "cells": cells}
    return ep


def score(F, row, labels, classes, episodes, query_ids, center=None):
    """Accuracy per episode and per class; also returns episode 0's prototypes."""
    Q = F[[row[i] for i in query_ids]]
    y = np.array([classes.index(labels[i]) for i in query_ids])
    accs, per_class, first = [], [], None
    for ep in episodes:
        ids = [i for cls_ids in ep for i in cls_ids]
        S, S_lab = F[[row[i] for i in ids]], [labels[i] for i in ids]
        P = build_prototypes(S, S_lab, classes, center)
        pred = predict(Q, P, classes, topk=1, center=center)[0][:, 0]
        pred = np.array([classes.index(p) for p in pred])
        accs.append((pred == y).mean())
        per_class.append([(pred[y == j] == j).mean() for j in range(len(classes))])
        first = P if first is None else first
    return np.array(accs), np.array(per_class), first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--query-per-cell", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-episodes", action="store_true", help="redraw episodes.json")
    args = ap.parse_args()

    d = run_dir(args.run)
    out = d / "results"
    (out / "banks").mkdir(parents=True, exist_ok=True)
    index = load_index(args.run)
    if "night" not in index:
        raise SystemExit("run check_night.py first")
    row = {i: r for r, i in enumerate(index.image_id)}
    labels = dict(zip(index.image_id, index.label))

    ep_path = d / "episodes.json"
    if args.new_episodes or not ep_path.exists():
        json.dump(make_episodes(index, args.episodes, args.query_per_cell, args.seed), open(ep_path, "w"))
    ep = json.load(open(ep_path))
    for name in CONDITIONS:
        if ep[name]["dropped"]:
            print(f"{name}: dropped {ep[name]['dropped']} (fewer than {args.query_per_cell} queries "
                  f"or {max(COND_KS)} support images in a cell)")

    summary, per_class_rows, pred_rows = [], [], []
    test = index.set_index("image_id").loc[ep["E12"]["query"]]
    for ext in available_extractors(args.run):
        F = load_feats(args.run, ext, index)
        center = F[index.support.to_numpy()].mean(0)

        for norm, c in (("L2N", None), ("CL2N", center)):
            for k in KS:
                accs, pc, P0 = score(F, row, labels, CLASSES, ep["E12"]["support"][str(k)],
                                     ep["E12"]["query"], c)
                summary.append(dict(extractor=ext, experiment="E1" if k == 1 else "E2", k=k, norm=norm,
                                    support="any", query="any", n_classes=len(CLASSES),
                                    n_query=len(ep["E12"]["query"]), acc_mean=accs.mean(), acc_std=accs.std()))
                if norm != "L2N":
                    continue
                for cls, a in zip(CLASSES, pc.mean(0)):
                    per_class_rows.append(dict(extractor=ext, k=k, label=cls, acc_mean=a))
                save_bank(out / "banks" / f"{ext}_k{k}_ep0.npz", P0, CLASSES)
                names, scores = predict(F[[row[i] for i in test.index]], P0, CLASSES, topk=5)
                for i, (img, t) in enumerate(test.iterrows()):
                    pred_rows.append(dict(extractor=ext, k=k, episode=0, image_id=img, file_name=t.file_name,
                                          label=t.label, night=t.night, near=t.near, correct=names[i, 0] == t.label,
                                          **{f"top{j + 1}": names[i, j] for j in range(5)},
                                          **{f"score{j + 1}": round(float(scores[i, j]), 4) for j in range(5)}))
        sup = index[index.support]
        save_bank(out / "banks" / f"{ext}_all_support.npz",
                  build_prototypes(F[sup.index], sup.label, CLASSES), CLASSES)

        for name, (col, names, role) in CONDITIONS.items():
            cfg = ep[name]
            for s_cond, s_cell in cfg["cells"].items():
                for q_cond, q_cell in cfg["cells"].items():
                    for k in COND_KS:
                        accs, _, _ = score(F, row, labels, cfg["classes"], s_cell["support"][str(k)], q_cell["query"])
                        summary.append(dict(extractor=ext, experiment=name, k=k, norm="L2N", support=s_cond,
                                            query=q_cond, n_classes=len(cfg["classes"]), n_query=len(q_cell["query"]),
                                            acc_mean=accs.mean(), acc_std=accs.std()))

    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out / "predictions_test.csv", index=False)
    print_tables(summary)
    print(f"\nresults -> {out}")


def fmt(r):
    return f"{100 * r.acc_mean:5.1f} ± {100 * r.acc_std:4.1f}"


def print_tables(s):
    order = [e for e in EXTRACTORS if e in set(s.extractor)]
    e12 = s[s.experiment.isin(["E1", "E2"])]
    for norm in ("L2N", "CL2N"):
        t = e12[e12.norm == norm].assign(v=lambda d: d.apply(fmt, axis=1))
        t = t.pivot(index="extractor", columns="k", values="v").reindex(order)
        t.columns = [f"k={k}" for k in t.columns]
        print(f"\nE1/E2 accuracy % ({norm}), {e12.n_classes.iloc[0]} classes, {e12.n_query.iloc[0]} test images")
        print(t.to_string())
    for name in CONDITIONS:
        t = s[(s.experiment == name)].assign(v=lambda d: d.apply(fmt, axis=1),
                                             cell=lambda d: d["support"] + "→" + d["query"])
        for k in COND_KS:
            p = t[t.k == k].pivot(index="extractor", columns="cell", values="v").reindex(order)
            print(f"\n{name} accuracy % (support→query, k={k}), {t.n_classes.iloc[0]} classes")
            print(p.to_string())


if __name__ == "__main__":
    main()
