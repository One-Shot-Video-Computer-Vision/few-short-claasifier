"""One-shot / few-shot prototype classifier (Task 3).

No classifier is trained. A species is registered from k reference images by
averaging their L2-normalised features; a query is assigned to the nearest
prototype by cosine similarity.

Because one-shot accuracy depends heavily on WHICH reference was drawn, the
headline number must come from repeated_oneshot(), which resamples the
references many times and reports mean +/- std.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

# Overlap between the camera-trap test classes and the MammalNet fine-tuning
# video, read off the clip bundle actually trained on (segments.csv), not the
# plan in CLAUDE.md section 4 that predated it.
#
# coyote belongs in "relative", not "unseen": the bundle carries 84 clips of
# coyote_proxy, which is wolf. It is in fact the largest genus stand-in of the
# three -- rabbit has 14 (hare) and cat 3 (wild cats) -- and counting it as
# unseen put the biggest proxy class in the wrong group. Corrected 10 Dec 2026.
SPECIES_GROUP = {
    "dog": "seen", "deer": "seen", "squirrel": "seen",
    "fox": "seen", "raccoon": "seen", "bobcat": "seen",
    "rabbit": "relative", "cat": "relative", "coyote": "relative",
    "opossum": "unseen", "skunk": "unseen",
}


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


def prototypes_from(feats: np.ndarray, labels: Sequence[str],
                    picks: Mapping[str, Sequence[int]]) -> tuple[np.ndarray, list[str]]:
    """Build one prototype per species from the chosen reference row indices.

    Averaging k unit vectors then re-normalising is the standard few-shot
    prototype; for k=1 it is just the reference feature.
    """
    classes = sorted(picks)
    protos = np.stack([_unit(feats[list(picks[c])].mean(axis=0)) for c in classes])
    return protos.astype(np.float32), classes


def predict(query_feats: np.ndarray, protos: np.ndarray,
            classes: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-prototype prediction. Returns (predicted labels, similarities)."""
    sims = _unit(query_feats) @ protos.T          # cosine, both sides unit-norm
    best = sims.argmax(axis=1)
    return np.asarray([classes[i] for i in best]), sims


def _accuracy(pred: np.ndarray, true: np.ndarray, mask=None) -> float:
    if mask is not None:
        pred, true = pred[mask], true[mask]
    return float("nan") if len(true) == 0 else float((pred == true).mean())


def evaluate_oneshot(query_feats, query_labels, protos, classes,
                     tags: Mapping[str, np.ndarray] | None = None) -> dict:
    """Accuracy overall, per class, per species-group, and per supplied tag."""
    true = np.asarray(query_labels)
    pred, sims = predict(query_feats, protos, classes)

    res = {"top1": _accuracy(pred, true), "n": int(len(true)),
           "per_class": {c: _accuracy(pred, true, true == c) for c in classes},
           "per_group": {}}

    groups = np.asarray([SPECIES_GROUP.get(c, "unknown") for c in true])
    for g in sorted(set(groups)):
        res["per_group"][g] = _accuracy(pred, true, groups == g)

    if tags:
        res["per_tag"] = {}
        for name, values in tags.items():
            values = np.asarray(values)
            res["per_tag"][name] = {
                str(v): _accuracy(pred, true, values == v)
                for v in sorted({x for x in values.tolist() if x not in ("", None)},
                                key=str)}
    res["_pred"], res["_sims"] = pred, sims
    return res


def repeated_oneshot(ref_feats: np.ndarray, ref_labels: Sequence[str],
                     query_feats: np.ndarray, query_labels: Sequence[str],
                     k: int = 1, n_draws: int = 100, seed: int = 0,
                     tags: Mapping[str, np.ndarray] | None = None,
                     ref_eligible: np.ndarray | None = None) -> dict:
    """Resample the k references per species `n_draws` times.

    `ref_eligible` is an optional boolean mask restricting which reference rows
    may be drawn -- use it to enforce "daytime references only", which the main
    result requires, otherwise the day/night shift disappears.
    """
    ref_labels = np.asarray(ref_labels)
    pool = defaultdict(list)
    for i, lab in enumerate(ref_labels):
        if ref_eligible is None or ref_eligible[i]:
            pool[lab].append(i)

    short = {c: len(v) for c, v in pool.items() if len(v) < k}
    if short:
        raise ValueError(f"fewer than k={k} eligible references for: {short}")
    classes = sorted(pool)

    rng = np.random.default_rng(seed)
    runs, per_class, per_group, per_tag = [], defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    for _ in range(n_draws):
        picks = {c: rng.choice(pool[c], size=k, replace=False).tolist() for c in classes}
        protos, cls = prototypes_from(ref_feats, ref_labels, picks)
        r = evaluate_oneshot(query_feats, query_labels, protos, cls, tags=tags)
        runs.append(r["top1"])
        for c, v in r["per_class"].items():
            per_class[c].append(v)
        for g, v in r["per_group"].items():
            per_group[g].append(v)
        for name, d in r.get("per_tag", {}).items():
            for v, acc in d.items():
                per_tag[name][v].append(acc)

    def ms(vals):
        a = np.asarray(vals, dtype=float)
        return {"mean": float(np.nanmean(a)), "std": float(np.nanstd(a))}

    return {
        "k": k, "n_draws": n_draws, "seed": seed,
        "n_queries": int(len(query_labels)), "classes": classes,
        "top1": ms(runs),
        "per_class": {c: ms(v) for c, v in per_class.items()},
        "per_group": {g: ms(v) for g, v in per_group.items()},
        "per_tag": {n: {v: ms(a) for v, a in d.items()} for n, d in per_tag.items()},
        "_draws": runs,
    }


def format_report(name: str, res: dict) -> str:
    """One-line-per-row text summary, for pasting into the report."""
    L = [f"=== {name}  (k={res['k']}, {res['n_draws']} draws, "
         f"{res['n_queries']} queries) ===",
         f"top-1  {res['top1']['mean']*100:5.1f} +/- {res['top1']['std']*100:.1f}", ""]
    L.append("by species group:")
    for g in ("seen", "relative", "unseen"):
        if g in res["per_group"]:
            s = res["per_group"][g]
            L.append(f"  {g:10s} {s['mean']*100:5.1f} +/- {s['std']*100:.1f}")
    for tag, d in res.get("per_tag", {}).items():
        L.append(f"by {tag}:")
        for v, s in d.items():
            L.append(f"  {v:10s} {s['mean']*100:5.1f} +/- {s['std']*100:.1f}")
    L.append("per class:")
    for c in res["classes"]:
        s = res["per_class"][c]
        L.append(f"  {c:10s} {s['mean']*100:5.1f} +/- {s['std']*100:.1f}"
                 f"   [{SPECIES_GROUP.get(c,'?')}]")
    return "\n".join(L)
